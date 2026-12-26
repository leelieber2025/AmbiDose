"""Type-aware rank-1 subtraction along chi plus extra-clear."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from anndata import AnnData

from ._budget import (
    CEILING_CROSS_TYPE_GATE,
    NATIVE_PROTECTION_DEFAULT,
    _cap_take_to_remaining,
    _expand_take_to_cells,
    _expected_share_nonu_subtract,
    _integerize_corrected,
    _revoke_u_with_expressing_subset,
    _selected_data_positions,
)
from ._dose import (
    _empty_cloud_knee_umi,
    _empty_consistent_rank1_budget,
    _native_everywhere_mask,
    _soup_just_above_empty,
    _soup_per_cell_fits_empty,
    _soup_u_mask,
    _u_mass_fits_empty_droplets,
    _unexpressed_mask,
)
from ._ownership import (
    _ceiling_cross_type_gate,
    _cross_type_anchor_mask,
    _dominant_owner_masks,
    _mt_gene_mask,
    _p_set_is_soup_like,
    _restrict_high_chi_to_single_winner,
    _revoke_u_if_rt_winner,
    _strip_ambient_level_owners,
    _type_masks,
    _type_means,
)
from ._shared import (
    DOSE_KEY,
    EMPTY_TYPE,
    EMPTY_TYPES,
    LAYER_OUT,
    MIN_TYPE_CELLS,
    _as_csr,
    _chi_for_obs,
    _chi_vector,
    _feature_keys,
    _need,
    _reject_view,
    _require_raw_integer_counts,
    _resolve_cell_mask,
    _resolve_empty_mask,
    _sample_names,
    _sample_storage_id,
    _validate_output_layer,
    _validated_sample_values,
    _validated_type_values,
    get_logger,
    indices_excluding_high_doublet,
)
from ._typing import _default_type_key


def _stored_empty_stats(adata: AnnData, sample) -> tuple[float, float]:
    """Mean empty UMI and empty-cloud knee for this sample only.

    Both are zero when this sample has no stored ``empty_umi`` record.
    Callers treat a non-positive value as "gate off". Another sample's
    record is never substituted.
    """
    recs = adata.uns.get("ambidose", {}).get("empty_umi", {})
    if not isinstance(recs, dict):
        recs = {}
    sample_id = _sample_storage_id(None if sample is None else str(sample))
    rec = recs.get(sample_id) or {}
    if not isinstance(rec, dict):
        rec = {}
    lam = rec.get("lam_e")
    if lam is None:
        label = "this library" if sample is None else str(sample)
        get_logger().warning(
            "ambidose: %s has no empty droplets and no stored empty_umi; "
            "empty-consistent rank-1 cap and the knee gate are off",
            label,
        )
        return 0.0, 0.0
    lam_e = float(lam)
    knee = rec.get("knee_umi")
    knee_e = float(knee) if knee is not None else lam_e
    return lam_e, knee_e


def subtract(
    adata: AnnData,
    *,
    dose: str | np.ndarray = DOSE_KEY,
    layer: str | None = None,
    layer_out: str = LAYER_OUT,
    sample_key: str | None = None,
    droplet_key: str | None = None,
    cell_label: str = "cell",
    type_key: str | None = None,
    clip_negative: bool = True,
    max_type_mean: float | None = None,
    min_chi: float = 1e-6,
    top_n: int | None = None,
    empirical_margin: bool = True,
    cross_type_anchor: bool = True,
    relax_hk_when_soup_like: bool = False,
    cap_high_u_to_remaining: bool = True,
    high_u_remaining_multiplier: float = 1.0,
    native_protection: float = NATIVE_PROTECTION_DEFAULT,
    n_jobs: int | None = None,
    doublet_exclude_q: float | None = None,
) -> AnnData:
    """Subtract a rank-1 take along χ, plus extra-clear of unexpressed unowned genes.

    ``d_c = ρ_c n_c`` is the per-cell budget. Unused rank-1 after clipping
    on protected genes is reallocated along χ. Unowned takes are blended
    toward ``take × max(Pearson(y/n, ρ), 0)``. Extra-clear is limited to
    remaining ``d_c``. When unexpressed-unowned UMIs match empty droplets,
    or estimated soup per cell is not above the empty mean, extra-clear
    and leftover realloc are skipped and rank-1 is capped at empty U-gene
    soup. ``clip_negative=False`` is continuous residual mode.
    """
    _validate_output_layer(layer=layer, layer_out=layer_out)
    if high_u_remaining_multiplier < 0 or not np.isfinite(high_u_remaining_multiplier):
        raise ValueError("high_u_remaining_multiplier must be finite and nonnegative")
    if not np.isfinite(native_protection) or not 0.0 <= float(native_protection) <= 1.0:
        raise ValueError("native_protection must be finite and between 0 and 1")
    _reject_view(adata, "subtract")
    if clip_negative:
        _require_raw_integer_counts(adata, layer=layer, fname="subtract")
    src = _as_csr(adata.layers[layer] if layer is not None else adata.X)
    x = src.astype(np.float64, copy=True)
    x.sum_duplicates()
    x.sort_indices()
    raw_x = x.copy()
    obs_keys = adata.obs_names.astype(str)
    if not obs_keys.is_unique:
        raise ValueError("subtract requires unique obs_names for stable integer allocation")
    gene_keys = np.asarray(_feature_keys(adata, where="subtract"), dtype=str)
    raw_gene_totals = np.asarray(x.sum(axis=0)).ravel()
    if isinstance(dose, str):
        if dose not in adata.obs:
            raise KeyError(f"{dose!r} missing; run estimate_dose first")
        d_v = np.asarray(adata.obs[dose], dtype=np.float64)
    else:
        d_v = np.asarray(dose, dtype=np.float64)
        if d_v.shape != (adata.n_obs,):
            raise ValueError("dose array must have length n_obs")
    if not np.isfinite(d_v).all():
        raise ValueError("dose contains non-finite values")
    if (d_v < 0).any():
        raise ValueError(
            "dose contains negative values -- d_c must be >= 0 (a negative "
            "dose would ADD counts above raw during subtraction, breaking "
            "the n_inflated=0 guarantee)"
        )
    n_v = np.asarray(x.sum(axis=1)).ravel().astype(np.float64)
    over_n = d_v > n_v
    if over_n.any():
        raise ValueError("dose exceeds n_umi; stored and executed dose must be identical")

    # Inherit droplet labels stored with the dose when droplet_key is None.
    if isinstance(dose, str) and dose == DOSE_KEY and droplet_key is None:
        stored_run = adata.uns.get("ambidose", {})
        stored_provenance = stored_run.get("dose_provenance")
        if isinstance(stored_provenance, dict):
            droplet_key = stored_provenance.get("droplet_key")
        elif isinstance(stored_run.get("droplet_key"), str):
            droplet_key = stored_run["droplet_key"]
    samples = _sample_names(adata, sample_key)
    is_cell = _resolve_cell_mask(adata, droplet_key, cell_label)
    is_empty = _resolve_empty_mask(adata, droplet_key)
    if (d_v[~is_cell] > 0).any():
        raise ValueError("positive dose found on non-cell droplets")
    use_sample = samples is not None
    type_key_explicit = type_key is not None
    if type_key is None:
        type_key = _default_type_key(adata)
    if type_key is not None and type_key not in adata.obs.columns:
        # Invalid type_key must not fall through to untyped subtraction.
        cols = sorted(adata.obs.columns.astype(str))
        shown = cols[:20]
        more = f", and {len(cols) - 20} more" if len(cols) > 20 else ""
        raise KeyError(f"type_key={type_key!r} not in adata.obs (available: {shown}{more})")
    if type_key_explicit and not clip_negative:
        warnings.warn(
            "type_key is ignored when clip_negative=False; subtraction uses the "
            "continuous untyped χ-direction path and does not write native_genes_by_type",
            UserWarning,
            stacklevel=2,
        )
    if isinstance(dose, str) and dose == DOSE_KEY:
        run = adata.uns.get("ambidose", {})
        provenance = run.get("dose_provenance")
        has_estimator_state = "dose_type_key" in run or "dose_sample_key" in run
        if has_estimator_state and provenance is None:
            raise ValueError("stored dose lacks provenance; recompute estimate_dose")
        if provenance is not None:
            requested = {
                "type_key": type_key,
                "sample_key": sample_key,
                "layer": layer,
                "droplet_key": droplet_key,
                "cell_label": cell_label,
            }
            if provenance != requested:
                raise ValueError(
                    _need(
                        "subtract() arguments do not match how dose was estimated "
                        f"(stored={provenance}, requested={requested}).",
                        "Re-run estimate_dose with these arguments, or call denoise() "
                        "instead of subtract() alone.",
                    )
                )

    use_mask = type_key is not None and type_key in adata.obs.columns and clip_negative

    if not use_mask:
        # Use CSR structure, not nonzero(): stored zeros would misalign x.data.
        x.sort_indices()
        rows = np.repeat(np.arange(x.shape[0]), np.diff(x.indptr))
        cols = x.indices
        if use_sample:
            sample_names = _validated_sample_values(adata, sample_key).to_numpy()
            unique_samples = pd.unique(sample_names)
            sample_codes = pd.Categorical(sample_names, categories=unique_samples).codes
            row_codes = sample_codes[rows]
            for code, name in enumerate(unique_samples):
                chi = _chi_for_obs(adata, sample_key=sample_key, sample_name=name)
                row_mask = row_codes == code
                x.data[row_mask] -= d_v[rows[row_mask]] * chi[cols[row_mask]]
        else:
            chi = _chi_vector(adata)
            x.data -= d_v[rows] * chi[cols]
    else:
        x.sort_indices()
        data_positions = _selected_data_positions(x, np.flatnonzero(is_cell))
        n = np.asarray(x.sum(axis=1)).ravel().astype(np.float64)
        types = _validated_type_values(adata, type_key).to_numpy()
        types = np.where(is_cell, types, EMPTY_TYPE)
        n_tiny_protected = 0
        n_empty_skip = 0
        n_meta_groups = 0
        mt_mask = _mt_gene_mask(adata.var_names)
        samples = _sample_names(adata, sample_key)
        if samples is None:
            groups = [None]
            sample_of = np.array([None] * adata.n_obs, dtype=object)
        else:
            groups = list(pd.unique(samples))
            sample_of = samples

        def process_sample(s):
            sample_native: dict[str, list[int]] = {}
            sample_tiny = 0
            sample_empty_skip = 0
            sample_layer2 = 0
            sample_background_matched: list[dict] = []
            chi = _chi_for_obs(
                adata,
                sample_key=sample_key if s is not None else None,
                sample_name=s,
            )

            in_s = sample_of == s
            empty_idx_s = np.flatnonzero(in_s & is_empty)
            if empty_idx_s.size:
                lam_e = float(n[empty_idx_s].mean())
                knee_e = _empty_cloud_knee_umi(n, empty_idx_s)
            else:
                lam_e, knee_e = _stored_empty_stats(adata, s)
            types_s_all = np.where(in_s, types, EMPTY_TYPE)
            type_names_s = sorted(pd.unique(types[in_s]), key=str)
            order_s = np.argsort(obs_keys.to_numpy(), kind="stable")
            order_s = order_s[in_s[order_s]]
            type_indices_s = {t: order_s[types[order_s] == t] for t in type_names_s}
            doublet_scores = None
            if doublet_exclude_q is not None and "ambidose_doublet_score" in adata.obs.columns:
                doublet_scores = adata.obs["ambidose_doublet_score"].to_numpy(dtype=np.float64)
            mean_types = types_s_all.copy()
            mean_indices_s = dict(type_indices_s)
            if doublet_scores is not None and doublet_exclude_q is not None:
                for t, idx_t in type_indices_s.items():
                    if t in EMPTY_TYPES or idx_t.size == 0:
                        continue
                    kept = indices_excluding_high_doublet(idx_t, doublet_scores, doublet_exclude_q)
                    mean_indices_s[t] = kept
                    if kept.size == idx_t.size:
                        continue
                    dropped = np.setdiff1d(idx_t, kept, assume_unique=False)
                    mean_types[dropped] = EMPTY_TYPE
            type_means_s = _type_means(x, mean_types)
            type_means = {
                t: type_means_s[t]
                for t, idx_t in mean_indices_s.items()
                if t in type_means_s and idx_t.size >= MIN_TYPE_CELLS
            }
            if max_type_mean is None:
                sizes = [int(v.size) for v in mean_indices_s.values() if v.size >= MIN_TYPE_CELLS]
                type_mean_floor = 1.0 / float(np.median(sizes)) if sizes else 0.0
            else:
                type_mean_floor = float(max_type_mean)
            dominant_masks, dominant_masks_sw, n_meta_s = _dominant_owner_masks(
                x,
                n,
                mean_types,
                type_means,
                type_indices=mean_indices_s,
                cell_keys=obs_keys,
                max_type_mean=type_mean_floor,
                also_single_winner=True,
            )
            dominant_masks = _restrict_high_chi_to_single_winner(
                dominant_masks, dominant_masks_sw, chi
            )
            n_bar_s = {
                t: float(n[mean_indices_s[t]].mean())
                for t in type_means
                if mean_indices_s.get(t) is not None and mean_indices_s[t].size
            }
            type_profs_s = {
                t: type_means[t] / max(float(type_means[t].sum()), 1e-12) for t in type_means
            }
            dominant_masks = _strip_ambient_level_owners(dominant_masks, type_means, n_bar_s, chi)
            sample_n_meta = int(n_meta_s)
            ceiling_gate_s: dict[str, np.ndarray] | None = None
            if CEILING_CROSS_TYPE_GATE:
                ceiling_gate_s = _ceiling_cross_type_gate(n, chi, type_means_s, mean_indices_s)
            native_everywhere = _native_everywhere_mask(
                x,
                n,
                chi,
                types_s_all,
                in_s,
                max_type_mean=max_type_mean,
                doublet_scores=doublet_scores,
                doublet_exclude_q=doublet_exclude_q,
            )
            extra_protect_s: dict[str, np.ndarray] = {}
            if cross_type_anchor:
                u_masks_s: dict[str, np.ndarray] = {}
                for t, mean_t in type_means_s.items():
                    idx_t = mean_indices_s[t]
                    expected_t = float(n[idx_t].mean()) * chi
                    u_masks_s[t] = _unexpressed_mask(
                        mean_t, expected_t, idx_t.size, max_type_mean=max_type_mean
                    )
                extra_protect_s = _cross_type_anchor_mask(
                    x,
                    n,
                    chi,
                    mean_types,
                    type_means_s,
                    u_masks_s,
                    type_indices=mean_indices_s,
                    max_type_mean=type_mean_floor,
                    min_chi=min_chi,
                    n_jobs=n_jobs,
                )
            for t in type_names_s:
                idx = type_indices_s[t]
                if idx.size == 0:
                    continue
                d_sum = float(d_v[idx].sum())
                if d_sum <= 0:
                    continue
                n_idx = n[idx]
                n_sum = float(n_idx.sum())
                rho_t = float(d_sum / n_sum) if n_sum > 0 else 0.0
                y_cl = np.asarray(x[idx].sum(axis=0)).ravel().astype(np.float64)
                rank1_budget = d_sum
                fits_empty = False
                n_bar_t = float(n_idx.mean()) if idx.size else 0.0
                exclusive_owned_conf = np.zeros(adata.n_vars, dtype=np.float64)
                if t in EMPTY_TYPES:
                    is_u = np.zeros(adata.n_vars, dtype=bool)
                    is_p = np.zeros(adata.n_vars, dtype=bool)
                    native_confidence = np.zeros(adata.n_vars)
                    r_t = np.ones(adata.n_vars)
                elif idx.size < MIN_TYPE_CELLS:
                    # Too few cells: rank-1 only, no extra-clear; protect conservatively.
                    is_u = np.zeros(adata.n_vars, dtype=bool)
                    is_p = np.ones(adata.n_vars, dtype=bool)
                    native_confidence = np.ones(adata.n_vars)
                    exclusive_owned_conf = np.ones(adata.n_vars, dtype=np.float64)
                    r_t = np.ones(adata.n_vars)
                    sample_tiny += int(idx.size)
                else:
                    extra_mask = extra_protect_s.get(t, np.zeros(adata.n_vars, dtype=bool))
                    exclude = (
                        dominant_masks.get(t, np.zeros(adata.n_vars, dtype=bool))
                        | mt_mask
                        | extra_mask
                        | native_everywhere
                    )
                    mask_kw = {
                        "max_type_mean": max_type_mean,
                        "min_chi": min_chi,
                        "top_n": top_n,
                        "exclude": exclude,
                        "empirical_margin": empirical_margin,
                        "rho_t": rho_t,
                    }
                    if ceiling_gate_s is not None:
                        mask_kw["ceiling_gate"] = ceiling_gate_s.get(
                            t, np.ones(adata.n_vars, dtype=bool)
                        )
                    is_u, is_p, native_confidence, r_t = _type_masks(x, n, chi, idx, **mask_kw)
                    if relax_hk_when_soup_like and _p_set_is_soup_like(x, n, chi, idx, is_p):
                        is_u, is_p, native_confidence, r_t = _type_masks(
                            x, n, chi, idx, **mask_kw, collision_exception=False
                        )
                    mean_t = y_cl / float(idx.size)
                    is_u = is_u & _soup_u_mask(
                        mean_t,
                        chi,
                        idx.size,
                        n_bar_t,
                        max_type_mean=max_type_mean,
                        min_chi=min_chi,
                        native_everywhere=native_everywhere,
                        apply_rt_and_collision=True,
                        rho_t=rho_t,
                    )
                    # Strong other-type exclusive marker rescue:
                    # 1) Normalized profile >=12x higher in another type while
                    #    this type sits below the rho=1 ambient ceiling
                    #    (rt_ceil <= 0.85); OR
                    # 2) Extreme cell-size asymmetry (e.g. 80k-UMI neurons vs
                    #    2k-UMI glia): additive ambient UMI inflates the small
                    #    cell's normalized fraction, so rescue when another type
                    #    is >=4x higher in normalized profile AND >=20x higher
                    #    in raw mean UMI/cell while rt_ceil <= 0.50.
                    if t in type_profs_s and len(type_profs_s) >= 2 and n_bar_t > 0.0:
                        other_profs = [type_profs_s[u] for u in type_profs_s if u != t]
                        other_max_p = np.max(other_profs, axis=0)
                        other_med_p = np.median(other_profs, axis=0)
                        other_max_mean = np.max(
                            [type_means[u] for u in type_means if u != t], axis=0
                        )
                        exp_ceil = n_bar_t * chi
                        rt_ceil = np.divide(
                            mean_t, exp_ceil, out=np.zeros_like(mean_t), where=exp_ceil > 0.0
                        )
                        prof_t_safe = np.maximum(type_profs_s[t], 1e-12)
                        mean_t_safe = np.maximum(mean_t, 1e-12)
                        strong_other = (
                            (~exclude)
                            & (~native_everywhere)
                            & (chi >= min_chi)
                            & (
                                ((other_max_p >= 12.0 * prof_t_safe) & (rt_ceil <= 0.85))
                                | (
                                    (other_max_p >= 4.0 * prof_t_safe)
                                    & (other_max_mean >= 20.0 * mean_t_safe)
                                    & (rt_ceil <= 0.50)
                                )
                            )
                            & ~((mean_t > 0.005 * n_bar_t) & (rt_ceil > 0.5))
                        )
                        is_u = is_u | strong_other
                        # Protect lineage-enriched owned markers (dominant owner or
                        # multi-subtype co-owner within ~3x of max and >=2.5x above
                        # median other type, non-ubiquitous) at 85% while keeping
                        # ubiquitous/shared genes on 5% protection.
                        dom_t = np.asarray(
                            dominant_masks.get(t, np.zeros(adata.n_vars, dtype=bool)), dtype=bool
                        )
                        max_p_all = np.maximum(type_profs_s[t], other_max_p)
                        co_owner = (
                            is_p
                            & (type_profs_s[t] >= 0.35 * max_p_all)
                            & (type_profs_s[t] >= 2.5 * np.maximum(other_med_p, 1e-12))
                        )
                        excl_own = (dom_t | co_owner) & (~native_everywhere)
                        exclusive_owned_conf = np.where(excl_own, native_confidence, 0.0)
                    is_u = _revoke_u_with_expressing_subset(x, idx, n, chi, is_u, d_idx=d_v[idx])
                    is_u = _revoke_u_if_rt_winner(is_u, t, type_means, n_bar_s, chi)
                    other_u = np.zeros(adata.n_vars, dtype=bool)
                    for t2, mask_t2 in dominant_masks.items():
                        if t2 != t:
                            other_u |= is_u & np.asarray(mask_t2, dtype=bool)
                    # Other-type-owned U is real cross-type soup when it exceeds
                    # empty droplets. If it matches empty, estimated dose is χ
                    # overlapping native (clean cells, no extra soup).
                    cross_fits_empty = other_u.any() and _u_mass_fits_empty_droplets(
                        x, idx, empty_idx_s, other_u, lam_e=lam_e, chi=chi
                    )
                    fits_empty = (
                        _u_mass_fits_empty_droplets(x, idx, empty_idx_s, is_u, lam_e=lam_e, chi=chi)
                        or _soup_per_cell_fits_empty(rho_t, n_bar_t, lam_e)
                        or cross_fits_empty
                    )
                    if fits_empty:
                        rank1_budget = _empty_consistent_rank1_budget(
                            d_sum,
                            idx.size,
                            empty_idx_s,
                            x,
                            is_u,
                            lam_e=lam_e,
                            chi=chi,
                        )
                        if is_u.any():
                            u_idx_all = np.flatnonzero(is_u)
                            u_mean_all = y_cl[u_idx_all] / max(idx.size, 1)
                            keep = u_mean_all > 0
                            if keep.any():
                                u_idx = u_idx_all[keep]
                                u_mean = u_mean_all[keep]
                                order = np.argsort(-u_mean)[:10]
                                top_idx = u_idx[order]
                                top_mean = u_mean[order]
                                detected = np.asarray((x[idx][:, top_idx] > 0).sum(axis=0)).ravel()
                                detection_fraction = detected / max(idx.size, 1)
                                sample_background_matched.append(
                                    {
                                        "sample": "" if s is None else str(s),
                                        "type": str(t),
                                        "n_cells": int(idx.size),
                                        "gene": [str(gene_keys[i]) for i in top_idx],
                                        "mean_umi_per_cell": [float(v) for v in top_mean],
                                        "detection_fraction": [
                                            float(v) for v in detection_fraction
                                        ],
                                    }
                                )
                        is_u = np.zeros(adata.n_vars, dtype=bool)
                        sample_empty_skip += int(idx.size)
                d_idx = d_v[idx]
                # U-first conservative hybrid subtraction:
                # 1) Extra-clear unexpressed unowned genes (is_u) first, bounded
                #    by per-cell dose (when cap_high_u_to_remaining is True).
                # 2) Subtract non-U genes from remaining budget by expected share
                #    with unbiased within-type heterogeneity protection, conservative
                #    native protection, and a strict per-(type, gene) D_t*chi_g cap.
                is_tiny = (t not in EMPTY_TYPES) and (idx.size < MIN_TYPE_CELLS)
                protect_scale = (
                    0.0
                    if (not fits_empty)
                    and (not is_tiny)
                    and _soup_just_above_empty(rho_t, n_bar_t, knee_e)
                    else 1.0
                )
                if protect_scale == 0.0 and not fits_empty:
                    sample_layer2 += int(idx.size)
                row_before = np.asarray(x[idx].sum(axis=1)).ravel()
                if is_u.any():
                    take_u = np.where(is_u, y_cl, 0.0)
                    if cap_high_u_to_remaining:
                        u_cap = np.clip(d_idx, 0.0, None) * float(high_u_remaining_multiplier)
                        take_u = _cap_take_to_remaining(take_u, u_cap, chi=chi)
                    else:
                        u_cap = d_idx
                    _expand_take_to_cells(
                        x,
                        idx,
                        take_u,
                        u_cap,
                        data_positions=data_positions,
                        cell_keys=obs_keys[idx],
                    )
                u_lost = row_before - np.asarray(x[idx].sum(axis=1)).ravel()
                rem_d = np.clip(d_idx - u_lost, 0.0, None)
                eff_protect = float(native_protection) * protect_scale
                _expected_share_nonu_subtract(
                    x,
                    idx,
                    d_idx,
                    rem_d,
                    n_idx,
                    chi,
                    is_u,
                    data_positions=data_positions,
                    cell_keys=obs_keys[idx],
                    protect_strength=eff_protect,
                    native_confidence=exclusive_owned_conf,
                    owned_protect_scale=protect_scale,
                    rank1_budget=rank1_budget if fits_empty else None,
                )
                group_key = json.dumps(
                    [None if s is None else str(s), str(t)],
                    separators=(",", ":"),
                )
                sample_native[group_key] = np.flatnonzero(is_p).tolist()
            return (
                sample_native,
                sample_n_meta,
                sample_tiny,
                sample_empty_skip,
                sample_layer2,
                knee_e,
                sample_background_matched,
            )

        sample_results = list(map(process_sample, groups))
        native_internal: dict[str, list[int]] = {}
        meta_groups_by_sample: dict[str, dict] = {}
        total_meta_groups = 0
        n_layer2 = 0
        background_matched_genes: list[dict] = []
        empty_umi = dict(adata.uns.get("ambidose", {}).get("empty_umi", {}))
        for sample, (
            sample_native,
            sample_n_meta,
            sample_tiny,
            sample_empty_skip,
            sample_layer2,
            knee_e,
            sample_background_matched,
        ) in zip(groups, sample_results, strict=True):
            native_internal.update(sample_native)
            background_matched_genes.extend(sample_background_matched)
            sample_id = _sample_storage_id(None if sample is None else str(sample))
            meta_groups_by_sample[sample_id] = {
                "sample": "" if sample is None else str(sample),
                "sample_is_global": sample is None,
                "n_meta_groups": int(sample_n_meta),
            }
            n_meta_groups = max(n_meta_groups, sample_n_meta)
            total_meta_groups += sample_n_meta
            n_tiny_protected += sample_tiny
            n_empty_skip += sample_empty_skip
            n_layer2 += sample_layer2
            if np.isfinite(knee_e) and knee_e > 0:
                rec = dict(empty_umi.get(sample_id, {}))
                rec.setdefault("sample", "" if sample is None else str(sample))
                rec["knee_umi"] = float(knee_e)
                empty_umi[sample_id] = rec
        native_idx_by_type: dict[str, list[int]] = {}
        native_group_identity: dict[str, dict] = {}
        for i, identity_key in enumerate(sorted(native_internal)):
            sample_name, type_name = json.loads(identity_key)
            group_id = f"group_{i:06d}"
            native_idx_by_type[group_id] = native_internal[identity_key]
            native_group_identity[group_id] = {
                "sample": "" if sample_name is None else str(sample_name),
                "sample_is_global": sample_name is None,
                "type": str(type_name),
            }

        uns = dict(adata.uns.get("ambidose", {}))
        uns["native_genes_by_type"] = native_idx_by_type
        uns["native_group_identity"] = native_group_identity
        uns["meta_groups_by_sample"] = meta_groups_by_sample
        uns["total_meta_groups"] = int(total_meta_groups)
        uns["max_meta_groups_per_sample"] = int(n_meta_groups)
        uns["n_tiny_protected_cells"] = int(n_tiny_protected)
        uns["n_empty_consistent_skip_cells"] = int(n_empty_skip)
        uns["n_low_soup_full_chi_cells"] = int(n_layer2)
        uns["empty_umi"] = empty_umi
        if background_matched_genes:
            bg_identity: dict[str, dict] = {}
            bg_genes: dict[str, dict] = {}
            for i, entry in enumerate(background_matched_genes):
                group_id = f"bgmatch_{i:06d}"
                bg_identity[group_id] = {
                    "sample": entry["sample"],
                    "type": entry["type"],
                    "n_cells": entry["n_cells"],
                }
                bg_genes[group_id] = {
                    "gene": entry["gene"],
                    "mean_umi_per_cell": entry["mean_umi_per_cell"],
                    "detection_fraction": entry["detection_fraction"],
                }
            uns["background_matched_group_identity"] = bg_identity
            uns["background_matched_genes"] = bg_genes
            uns["background_matched_genes_note"] = (
                "For these (sample, type) groups, unowned-gene UMI mass matched "
                "the empty-droplet background, so extra-clear was skipped; the "
                "listed genes are the top unowned genes by mean UMI/cell that "
                "were left uncorrected in that group. If post-clustering marker "
                "inspection shows a listed gene where it should not be "
                "biologically present, treat that as independent evidence of "
                "residual ambient contamination beyond what AmbiDose modeled as "
                "background. This is a diagnosis."
            )
        adata.uns["ambidose"] = uns
        if n_tiny_protected:
            get_logger().info(
                "ambidose: %s cells in groups <%s cells; extra-clear skipped "
                "(rank-1 protected take only)",
                n_tiny_protected,
                MIN_TYPE_CELLS,
            )

    if clip_negative:
        np.maximum(x.data, 0.0, out=x.data)
        # soupOnly extra-clear is capped at remaining d_c after rank-1 for
        # low-χ U and at the configured soft allowance for high-χ U.
        # Do not scale the whole row back to d_c: that put soup UMIs back
        # after they were cleared. Rank-1 take is already bounded by d_c.
        if not cap_high_u_to_remaining:
            int_dose = None
        elif float(high_u_remaining_multiplier) > 1.0:
            int_dose = d_v * float(high_u_remaining_multiplier)
        else:
            int_dose = d_v
        x = _integerize_corrected(raw_x, x, gene_keys=gene_keys, dose=int_dose)
        from .io import cast_int32_counts

        x.data = cast_int32_counts(x.data)
    adata.var["ambidose_removed_umi"] = raw_gene_totals - np.asarray(x.sum(axis=0)).ravel()
    actual_removed = np.asarray(raw_x.sum(axis=1) - x.sum(axis=1)).ravel()
    adata.obs["ambidose_removed_umi"] = actual_removed
    execution_ratio = np.full(actual_removed.shape, np.nan, dtype=float)
    positive_dose = d_v > 0
    execution_ratio[positive_dose] = actual_removed[positive_dose] / d_v[positive_dose]
    finite_ratio = execution_ratio[np.isfinite(execution_ratio)]
    uns = dict(adata.uns.get("ambidose", {}))
    uns["removal"] = {
        "n_zero_dose_removed": int(((d_v == 0) & (actual_removed > 0)).sum()),
        "execution_ratio_percentiles": (
            dict(
                zip(
                    ("p1", "p5", "median", "p95", "p99"),
                    np.percentile(finite_ratio, [1, 5, 50, 95, 99]).tolist(),
                    strict=True,
                )
            )
            if finite_ratio.size
            else {}
        ),
    }
    adata.uns["ambidose"] = uns
    adata.layers[layer_out] = x
    return adata
