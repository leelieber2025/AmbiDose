"""Product denoise entry and analysis-ready reduction."""

from __future__ import annotations

import copy
import functools
import re
from pathlib import Path

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from ._budget import NATIVE_PROTECTION_DEFAULT
from ._chi import estimate_chi
from ._dose import _native_everywhere_mask, estimate_dose_adaptive
from ._droplets import (
    _normalized_barcode_map,
    call_cells,
    classify_droplets,
)
from ._level import cross_type_level_check
from ._shared import (
    CHI_KEY,
    DOSE_KEY,
    DROPLET_KEY,
    EMPTY_TYPE,
    EMPTY_TYPES,
    LAYER_OUT,
    MIN_GENES,
    MIN_TYPE_CELLS,
    OVER_EXECUTION_RATIO,
    OVER_REMOVAL_FRACTION,
    RHO_KEY,
    RHO_TRUST_KEY,
    SAMPLE_KEY_DEFAULT,
    TRUST_CEILING,
    TRUST_CHI_LOW_EVIDENCE,
    TRUST_LEVEL,
    TRUST_LEVEL_CAPPED,
    TRUST_LOW_EVIDENCE,
    TRUST_NOT_CELL,
    TRUST_OK,
    TRUST_OVER_REMOVAL,
    TRUST_TYPE,
    TRUST_UNDER_EXECUTION,
    UNDER_EXECUTION_RATIO,
    _as_csr,
    _build_chi_frame,
    _check_raw_integer_counts,
    _chi_empty_umi_threshold,
    _chi_frame_to_sample_by_gene,
    _configure_scanpy_n_jobs,
    _feature_keys,
    _need,
    _reject_view,
    _require_raw_integer_counts,
    _same_matrix,
    _sample_storage_id,
    _StageProgress,
    _validate_chi_frame,
    _validate_output_layer,
    _validated_sample_values,
    _validated_type_values,
    get_logger,
    raw_count_matrix,
    require_run_keys,
)
from ._subtract import subtract
from ._typing import _default_type_key, resolve_type_key
from ._version import __version__

_GEM_LIBRARY_OBS_COLS = frozenset(
    {
        "batch",
        "library",
        "library_id",
        "gem_group",
        "lane",
    }
)
_BARCODE_SUFFIX_RE = re.compile(r"-(\d+)$")
_VERDICT_WARN_CELL_FRACTION = 0.05
_VERDICT_WARN_UNDER_EXECUTION_FRACTION = 0.20


def _warn_if_possible_multi_library(adata: AnnData, *, sample_key: str | None) -> list[str]:
    """Warn when sample_key=None on an object that looks like merged GEM libraries."""
    if sample_key is not None:
        return []
    warnings_found: list[str] = []
    # Check barcode numeric suffixes (e.g. -1, -2 from cellranger aggr / concat)
    names = adata.obs_names.astype(str)
    sample_names_to_scan = names if len(names) <= 50_000 else names[:: max(len(names) // 50_000, 1)]
    suffixes: set[str] = set()
    for bc in sample_names_to_scan:
        m = _BARCODE_SUFFIX_RE.search(bc)
        if m:
            suffixes.add(m.group(1))
            if len(suffixes) >= 2:
                break
    if len(suffixes) >= 2:
        msg = (
            "multiple numeric barcode suffixes detected (e.g. "
            + ", ".join(f"-{s}" for s in sorted(suffixes)[:4])
            + ") with sample_key=None; if these come from separate GEM wells/libraries, "
            "pass sample_key=... (multiplexed samples in one GEM share one χ)"
        )
        get_logger().warning("ambidose: WARNING: %s", msg)
        warnings_found.append(msg)
    # Check obs columns that typically identify separate GEM libraries/batches
    # (exclude donor/sample which frequently label multiplexed donors in a single GEM).
    candidate_cols: list[str] = []
    for col in adata.obs.columns:
        if str(col).strip().lower() in _GEM_LIBRARY_OBS_COLS:
            try:
                if int(adata.obs[col].nunique(dropna=True)) > 1:
                    candidate_cols.append(str(col))
            except TypeError:
                pass
    if candidate_cols:
        msg = (
            f"obs contains multi-valued library/batch column(s) {candidate_cols!r} "
            "with sample_key=None; if these represent separate GEM wells/libraries, "
            "pass sample_key= to estimate χ and dose per library "
            "(if multiplexed in a single GEM well, keep sample_key=None)"
        )
        get_logger().warning("ambidose: WARNING: %s", msg)
        warnings_found.append(msg)
    return warnings_found


def _write_rho_trust(
    adata: AnnData,
    *,
    droplet_key: str,
    cell_label: str,
    layer_out: str = LAYER_OUT,
    type_key: str | None = None,
    sample_key: str | None = None,
    layer: str | None = None,
) -> dict:
    """Flag cells where rho needs cautious quantitative interpretation.

    With ``type_key`` the type-level ambient estimate is also compared with
    an independent cross-type reading (``level_risk``); this never changes
    the dose.
    """
    n = adata.n_obs
    labels = np.full(n, TRUST_NOT_CELL, dtype=object)
    is_cell = np.ones(n, dtype=bool)
    if droplet_key in adata.obs:
        is_cell = adata.obs[droplet_key].astype(str).to_numpy() == cell_label
    rho = np.asarray(adata.obs[RHO_KEY], dtype=np.float64) if RHO_KEY in adata.obs else np.zeros(n)
    fallback = (
        adata.obs["ambidose_dose_fallback"].to_numpy(dtype=bool)
        if "ambidose_dose_fallback" in adata.obs
        else np.zeros(n, dtype=bool)
    )
    has_fixed_genes = "ambidose_n_dose_genes" in adata.obs
    has_mixture_genes = "ambidose_mixture_n_genes" in adata.obs
    n_genes = (
        np.asarray(adata.obs["ambidose_n_dose_genes"], dtype=np.int64)
        if has_fixed_genes
        else np.zeros(n, dtype=np.int64)
    )
    if has_mixture_genes:
        # A cell's active dose can come from either estimator (adaptive
        # selection, ambidose_dose_selected) -- reading only the fixed
        # count for a mixture-selected cell is a phantom zero, not real
        # "no evidence" (estimate_dose_mixture() never wrote n_dose_genes
        # at all, so it defaulted to 0 for every mixture-derived cell
        # before ambidose_mixture_n_genes existed).
        mixture_genes = np.asarray(adata.obs["ambidose_mixture_n_genes"], dtype=np.int64)
        if "ambidose_dose_rule" in adata.obs:
            # Blend is not the mixture estimate. Only mixture_high cells
            # inherit mixture gene counts and the mixture fallback flag.
            used_mixture = adata.obs["ambidose_dose_rule"].astype(str).to_numpy() == "mixture"
        elif not has_fixed_genes:
            # A standalone estimate_dose_mixture() run with no fixed pass
            # at all: every is_cell row's dose is the mixture one.
            used_mixture = np.ones(n, dtype=bool)
        else:
            used_mixture = np.zeros(n, dtype=bool)
        n_genes = np.where(used_mixture, mixture_genes, n_genes)
        if "ambidose_mixture_status" in adata.obs:
            mixture_fallback = (
                adata.obs["ambidose_mixture_status"].astype(str).to_numpy() == "quantile_fallback"
            )
            fallback = np.where(used_mixture, mixture_fallback, fallback)
    one_type = (
        adata.obs["ambidose_one_type"].to_numpy(dtype=bool)
        if "ambidose_one_type" in adata.obs
        else np.zeros(n, dtype=bool)
    )
    tiny_type = np.zeros(n, dtype=bool)
    type_col = type_key or _default_type_key(adata)
    if type_col is not None and type_col in adata.obs.columns:
        types = _validated_type_values(adata, type_col).to_numpy()
        if sample_key is not None and sample_key in adata.obs.columns:
            sample_vals = _validated_sample_values(adata, sample_key).to_numpy()
            sample_groups = [sample_vals == s for s in pd.unique(sample_vals[is_cell])]
        else:
            sample_groups = [np.ones(n, dtype=bool)]
        for in_s in sample_groups:
            in_s_cell = is_cell & in_s
            for t in pd.unique(types[in_s_cell]):
                if t in EMPTY_TYPES:
                    continue
                mask = in_s_cell & (types == t)
                if int(mask.sum()) < MIN_TYPE_CELLS:
                    tiny_type[mask] = True
    structure = one_type | tiny_type
    chi_low_evidence = np.zeros(n, dtype=bool)
    stored_empty = dict(adata.uns.get("ambidose", {})).get("empty_umi", {})
    chi_umi_min = _chi_empty_umi_threshold(adata.n_vars)
    if sample_key is not None and sample_key in adata.obs.columns:
        sample_vals_chi = _validated_sample_values(adata, sample_key).to_numpy()
        for s in pd.unique(sample_vals_chi[is_cell]):
            rec = stored_empty.get(_sample_storage_id(str(s)))
            if isinstance(rec, dict):
                tot = rec.get("total_umi")
                if tot is None and rec.get("lam_e") is not None and rec.get("n_empty") is not None:
                    tot = float(rec["lam_e"]) * float(rec["n_empty"])
                if tot is not None and float(tot) < chi_umi_min:
                    chi_low_evidence[is_cell & (sample_vals_chi == s)] = True
    else:
        rec = stored_empty.get(_sample_storage_id(None))
        if isinstance(rec, dict):
            tot = rec.get("total_umi")
            if tot is None and rec.get("lam_e") is not None and rec.get("n_empty") is not None:
                tot = float(rec["lam_e"]) * float(rec["n_empty"])
            if tot is not None and float(tot) < chi_umi_min:
                chi_low_evidence[is_cell] = True
    level_risk = np.zeros(n, dtype=bool)
    level_capped = np.zeros(n, dtype=bool)
    level_table: list[dict] = []
    stored_amb0 = adata.uns.get("ambidose", {})
    guardrail_meta0 = (
        stored_amb0.get("dose", {}).get("level_risk_guardrail", {})
        if isinstance(stored_amb0.get("dose"), dict)
        else {}
    )
    if type_key is not None:
        from ._level import LEVEL_RISK_RATIO

        check_ratio = float(guardrail_meta0.get("cap_multiplier", LEVEL_RISK_RATIO))
        level_risk, level_table = cross_type_level_check(
            adata,
            type_key=type_key,
            droplet_key=droplet_key,
            cell_label=cell_label,
            layer=layer,
            sample_key=sample_key,
            ratio=check_ratio,
        )
        clamped_dict = guardrail_meta0.get("clamped_groups", {})
        if isinstance(clamped_dict, dict) and clamped_dict and type_key in adata.obs.columns:
            types_str = _validated_type_values(adata, type_key).astype(str).to_numpy()
            sample_str = (
                _validated_sample_values(adata, sample_key).astype(str).to_numpy()
                if sample_key is not None and sample_key in adata.obs.columns
                else None
            )
            for rec in clamped_dict.values():
                rec_type = str(rec.get("type", ""))
                rec_sample = str(rec.get("sample", ""))
                if sample_str is None:
                    mask_c = is_cell & (types_str == rec_type)
                else:
                    mask_c = is_cell & (sample_str == rec_sample) & (types_str == rec_type)
                level_capped[mask_c] = True
    low = fallback | (n_genes < MIN_GENES)
    ceiling = rho >= 0.95
    under_execution = np.zeros(n, dtype=bool)
    over_removal = np.zeros(n, dtype=bool)
    execution_ratio = np.full(n, np.nan, dtype=np.float64)
    removed_fraction = np.zeros(n, dtype=np.float64)
    pred_total = 0.0
    removed_total = 0.0
    sample_unspent = False
    ubiquitous_over_removal_groups: list[dict] = []
    if layer_out in adata.layers and DOSE_KEY in adata.obs:
        raw = raw_count_matrix(adata)
        den = _as_csr(adata.layers[layer_out])
        n_raw = np.asarray(raw.sum(axis=1)).ravel().astype(np.float64)
        n_den = np.asarray(den.sum(axis=1)).ravel().astype(np.float64)
        removed = np.maximum(n_raw - n_den, 0.0)
        pred = np.asarray(adata.obs[DOSE_KEY], dtype=np.float64)
        positive_dose = pred > 0
        execution_ratio[positive_dose] = removed[positive_dose] / pred[positive_dose]
        positive_raw = n_raw > 0
        removed_fraction[positive_raw] = removed[positive_raw] / n_raw[positive_raw]
        params_meta = stored_amb0.get("params", {}) if isinstance(stored_amb0, dict) else {}
        nat_prot = float(params_meta.get("native_protection", 0.0) or 0.0)
        eff_under_ratio = UNDER_EXECUTION_RATIO * max(1.0 - float(np.clip(nat_prot, 0.0, 0.9)), 0.1)
        under_execution = is_cell & positive_dose & (execution_ratio < eff_under_ratio)
        over_removal = is_cell & (
            (positive_dose & (execution_ratio > OVER_EXECUTION_RATIO))
            | (removed_fraction > OVER_REMOVAL_FRACTION)
        )
        pred_total = float(pred[is_cell].sum())
        removed_total = float(removed[is_cell].sum())
        # Intentional empty-consistent skipping on clean/zero-ambient libraries
        # caps removal to empty-droplet background; do not mislabel that as
        # under_execution / sample_dose_unspent FAIL.
        n_empty_skip = int(stored_amb0.get("n_empty_consistent_skip_cells", 0) or 0)
        n_cells_tot = int(is_cell.sum())
        mostly_empty_skip = n_cells_tot > 0 and (n_empty_skip >= 0.5 * n_cells_tot)
        if mostly_empty_skip:
            under_execution[:] = False
            sample_unspent = False
        else:
            sample_unspent = pred_total > 0 and removed_total < eff_under_ratio * pred_total
        # Independent QC (does not rely on pred_dose): check whether ubiquitous/shared
        # genes expressed across all types were removed beyond the independent
        # cross-type ambient expectation D_t_xtype * chi_g.
        if level_table and type_key is not None and type_key in adata.obs.columns:
            from ._shared import _chi_for_obs, _sample_names

            types_qc = _validated_type_values(adata, type_key).astype(str).to_numpy()
            samples_qc = _sample_names(adata, sample_key)
            sample_of_qc = np.array([None] * n, dtype=object) if samples_qc is None else samples_qc
            groups_qc = [None] if samples_qc is None else list(pd.unique(samples_qc))
            level_lookup = {
                (str(r.get("sample", "")), str(r.get("type", ""))): float(
                    r.get("cross_type_reading", float("nan"))
                )
                for r in level_table
            }
            for s_qc in groups_qc:
                s_str = "" if s_qc is None else str(s_qc)
                try:
                    chi_qc = np.asarray(
                        _chi_for_obs(
                            adata,
                            sample_key=sample_key if s_qc is not None else None,
                            sample_name=s_qc,
                        ),
                        dtype=np.float64,
                    )
                except (KeyError, ValueError):
                    continue
                in_s_qc = is_cell & (sample_of_qc == s_qc)
                if not in_s_qc.any():
                    continue
                ubiq = _native_everywhere_mask(
                    raw, n_raw, chi_qc, types_qc, in_s_qc, max_type_mean=None
                )
                if not ubiq.any():
                    continue
                chi_ubiq = float(chi_qc[ubiq].sum())
                if chi_ubiq <= 0.0:
                    continue
                for t_qc in pd.unique(types_qc[in_s_qc]):
                    r_xt = level_lookup.get((s_str, str(t_qc)), float("nan"))
                    if not (np.isfinite(r_xt) and r_xt > 0.0):
                        continue
                    idx_t = np.flatnonzero(in_s_qc & (types_qc == t_qc))
                    if idx_t.size == 0:
                        continue
                    rem_ubiq = float(raw[idx_t][:, ubiq].sum() - den[idx_t][:, ubiq].sum())
                    exp_ubiq = r_xt * float(n_raw[idx_t].sum()) * chi_ubiq
                    if exp_ubiq > 0.0 and rem_ubiq > max(1.5 * exp_ubiq, exp_ubiq + 50.0):
                        ubiquitous_over_removal_groups.append(
                            {
                                "sample": s_str,
                                "type": str(t_qc),
                                "removed_umi": rem_ubiq,
                                "expected_ambient_umi": exp_ubiq,
                                "ratio": rem_ubiq / exp_ubiq,
                            }
                        )
    adata.obs["ambidose_dose_execution_ratio"] = execution_ratio
    adata.obs["ambidose_removed_fraction"] = removed_fraction
    adata.obs["ambidose_trust_under_execution"] = under_execution
    adata.obs["ambidose_trust_over_removal"] = over_removal
    adata.obs["ambidose_trust_ceiling"] = is_cell & ceiling
    adata.obs["ambidose_trust_low_evidence"] = is_cell & low
    adata.obs["ambidose_trust_chi_low_evidence"] = is_cell & chi_low_evidence
    adata.obs["ambidose_trust_type_structure"] = is_cell & structure
    adata.obs["ambidose_trust_level_risk"] = is_cell & level_risk
    adata.obs["ambidose_trust_level_capped"] = is_cell & level_capped
    labels[is_cell] = TRUST_OK
    labels[is_cell & level_capped] = TRUST_LEVEL_CAPPED
    labels[is_cell & chi_low_evidence] = TRUST_CHI_LOW_EVIDENCE
    labels[is_cell & level_risk] = TRUST_LEVEL
    labels[is_cell & structure] = TRUST_TYPE
    labels[is_cell & low] = TRUST_LOW_EVIDENCE
    labels[is_cell & ceiling] = TRUST_CEILING
    labels[under_execution] = TRUST_UNDER_EXECUTION
    labels[over_removal] = TRUST_OVER_REMOVAL
    adata.obs[RHO_TRUST_KEY] = pd.Categorical(
        labels,
        categories=[
            TRUST_OK,
            TRUST_LEVEL_CAPPED,
            TRUST_CHI_LOW_EVIDENCE,
            TRUST_LOW_EVIDENCE,
            TRUST_CEILING,
            TRUST_TYPE,
            TRUST_LEVEL,
            TRUST_UNDER_EXECUTION,
            TRUST_OVER_REMOVAL,
            TRUST_NOT_CELL,
        ],
    )
    cell_labels = labels[is_cell]
    counts = {
        TRUST_OK: int((cell_labels == TRUST_OK).sum()),
        TRUST_LEVEL_CAPPED: int((cell_labels == TRUST_LEVEL_CAPPED).sum()),
        TRUST_CHI_LOW_EVIDENCE: int((cell_labels == TRUST_CHI_LOW_EVIDENCE).sum()),
        TRUST_LOW_EVIDENCE: int((cell_labels == TRUST_LOW_EVIDENCE).sum()),
        TRUST_CEILING: int((cell_labels == TRUST_CEILING).sum()),
        TRUST_TYPE: int((cell_labels == TRUST_TYPE).sum()),
        TRUST_LEVEL: int((cell_labels == TRUST_LEVEL).sum()),
        TRUST_UNDER_EXECUTION: int((cell_labels == TRUST_UNDER_EXECUTION).sum()),
        TRUST_OVER_REMOVAL: int((cell_labels == TRUST_OVER_REMOVAL).sum()),
    }
    n_cells_int = int(is_cell.sum())
    stored_amb = adata.uns.get("ambidose", {})
    input_warnings = list(stored_amb.get("input_warnings", []))
    guardrail_meta = (
        stored_amb.get("dose", {}).get("level_risk_guardrail", {})
        if isinstance(stored_amb.get("dose"), dict)
        else {}
    )
    verdict, verdict_reasons, verdict_next_steps = _compute_verdict(
        counts,
        n_cell=n_cells_int,
        sample_unspent=sample_unspent,
        input_warnings=input_warnings,
        guardrail_meta=guardrail_meta,
        ubiquitous_over_removal_groups=ubiquitous_over_removal_groups,
    )
    uns = dict(adata.uns.get("ambidose", {}))
    uns["droplet_key"] = droplet_key
    uns["layer_out"] = layer_out
    uns["trust"] = {
        "n_cells": n_cells_int,
        "counts": counts,
        "predicted_removed_umi": pred_total,
        "actual_removed_umi": removed_total,
        "sample_dose_unspent": sample_unspent,
        "ubiquitous_over_removal": {
            f"ubiq_{i:06d}": row for i, row in enumerate(ubiquitous_over_removal_groups)
        },
        "verdict": verdict,
        "verdict_reasons": verdict_reasons,
        "verdict_next_steps": verdict_next_steps,
        "level_check": {f"level_{i:06d}": row for i, row in enumerate(level_table)},
        "note": (
            "QC flags apply to quantitative interpretation of ambidose_rho, "
            "not to cell filtering. d_c caps rank-1 removal and soupOnly "
            "extra-clear together. under_execution means less than half of "
            "that budget was removed; over_removal means total removal "
            "exceeded d_c by more than 5% or exceeded half of the cell total."
        ),
    }
    adata.uns["ambidose"] = uns
    return counts


def _compute_verdict(
    counts: dict,
    *,
    n_cell: int,
    sample_unspent: bool,
    input_warnings: list[str],
    guardrail_meta: dict | None = None,
    ubiquitous_over_removal_groups: list[dict] | None = None,
) -> tuple[str, list[str], list[str]]:
    """Return ``(verdict, reasons, next_steps)`` where verdict is PASS, WARN, or FAIL."""
    reasons: list[str] = []
    next_steps: list[str] = []
    guardrail_meta = guardrail_meta or {}
    if n_cell == 0:
        return (
            "FAIL",
            ["no cells were called or denoised"],
            ["verify cell_barcodes / cell_calling settings and raw input matrix"],
        )
    n_ok = counts.get(TRUST_OK, 0)
    n_level_capped = counts.get(TRUST_LEVEL_CAPPED, 0)
    n_chi_low = counts.get(TRUST_CHI_LOW_EVIDENCE, 0)
    n_level = counts.get(TRUST_LEVEL, 0)
    n_over = counts.get(TRUST_OVER_REMOVAL, 0)
    n_ceil = counts.get(TRUST_CEILING, 0)
    n_under = counts.get(TRUST_UNDER_EXECUTION, 0)
    n_low = counts.get(TRUST_LOW_EVIDENCE, 0)
    n_type = counts.get(TRUST_TYPE, 0)
    n_flagged = n_cell - n_ok

    # Library-level / structural warnings always enter the verdict
    if n_chi_low:
        reasons.append(
            f"{n_chi_low:,}/{n_cell:,} cells flagged chi_low_evidence (empty-droplet pool had too few total UMIs)"
        )
        next_steps.append(
            "pass the full raw Cell Ranger matrix (raw_feature_bc_matrix) with more empty droplets"
        )
    n_clamped = int(guardrail_meta.get("n_clamped_groups", 0))
    if n_clamped > 0:
        from ._level import LEVEL_RISK_RATIO

        clamped_dict = guardrail_meta.get("clamped_groups", {})
        clamped_cells = sum(int(r.get("n_cells", 0)) for r in clamped_dict.values())
        cap_mult = guardrail_meta.get("cap_multiplier", 1.1)
        # Distinguish routine minor calibration (e.g. 1.2-1.4x -> 1.1x) from
        # material pre-cap overestimation (>2x cross-type reading, or >1.5x on
        # >20% of cells). Routine clamping is recorded in uns/obs without WARN.
        severe_clamped = any(
            float(r.get("original_rho", 0.0))
            > LEVEL_RISK_RATIO * max(float(r.get("cross_type_reading", 0.0)), 1e-12)
            for r in clamped_dict.values()
        )
        moderate_clamped_cells = sum(
            int(r.get("n_cells", 0))
            for r in clamped_dict.values()
            if float(r.get("original_rho", 0.0))
            > 1.5 * max(float(r.get("cross_type_reading", 0.0)), 1e-12)
        )
        if severe_clamped or (moderate_clamped_cells / n_cell > 0.20):
            reasons.append(
                f"level_risk guardrail capped {n_clamped} type(s) ({clamped_cells:,} cells) "
                f"at {float(cap_mult):.2g}x the cross-type reading"
            )
            next_steps.append(
                "inspect uns['ambidose']['dose']['level_risk_guardrail'] and compare fixed vs mixture ρ"
            )
    if guardrail_meta.get("unverified"):
        unv_samples = guardrail_meta.get("unverified_samples", {})
        unv_small = guardrail_meta.get("unverified_small_types", {})
        if unv_samples or unv_small:
            for rec in unv_samples.values():
                if rec.get("reason"):
                    reasons.append(str(rec["reason"]))
            if unv_small:
                small_cells = sum(int(rec.get("n_cells", 0)) for rec in unv_small.values())
                if small_cells / n_cell > _VERDICT_WARN_CELL_FRACTION:
                    n_small = len(unv_small)
                    small_samples = sorted(
                        {
                            str(rec.get("sample", ""))
                            for rec in unv_small.values()
                            if rec.get("sample")
                        }
                    )
                    sample_note = f" across {len(small_samples)} sample(s)" if small_samples else ""
                    reasons.append(
                        f"{n_small} small/rare type(s) (<60 cells){sample_note} with elevated ρ "
                        "could not be verified by cross-type check; see "
                        "uns['ambidose']['dose']['level_risk_guardrail']['unverified_small_types']"
                    )
                    next_steps.append(
                        "inspect fixed vs mixture ρ in uns['ambidose']['dose']['selection'] and check marker retention"
                    )
            if unv_samples:
                next_steps.append(
                    "inspect fixed vs mixture ρ in uns['ambidose']['dose']['selection'] and check marker retention"
                )
        else:
            unv_reason = str(
                guardrail_meta.get("unverified_reason")
                or "unable to verify ρ via cross-type check while fixed and mixture estimates disagree"
            )
            reasons.append(unv_reason)
            next_steps.append(
                "inspect fixed vs mixture ρ in uns['ambidose']['dose']['selection'] and check marker retention"
            )
    if sample_unspent:
        reasons.append(
            "sample_dose_unspent: less than half of predicted library-wide ambient UMIs were removed"
        )
        next_steps.append(
            "verify that empty-droplet χ matches the library and that merged GEM libraries pass sample_key"
        )
    if ubiquitous_over_removal_groups:
        max_ratio = max(float(r.get("ratio", 0.0)) for r in ubiquitous_over_removal_groups)
        reasons.append(
            f"ubiquitous_over_removal: shared genes exceeded independent cross-type ambient "
            f"expectation in {len(ubiquitous_over_removal_groups)} type(s) (up to {max_ratio:.2f}x)"
        )
        next_steps.append(
            "inspect uns['ambidose']['trust']['ubiquitous_over_removal'] and consider lowering level_risk_cap"
        )
    for w in input_warnings:
        reasons.append(w)
        if "sample_key" in w:
            next_steps.append(
                "if cells come from separate GEM wells/libraries, re-run with sample_key= set to the library column"
            )
        if "raw=" in w:
            next_steps.append("verify that raw= points to the exact same library as adata")

    # Cell-level trust flags trigger WARN only when a meaningful fraction of
    # cells is affected (>5% for severe/model flags; >20% for under_execution,
    # which commonly sits at 5-14% on normal libraries). level_capped is already
    # reported above via n_clamped > 0.
    non_under_flagged = n_flagged - n_under - n_level_capped
    if non_under_flagged / n_cell > _VERDICT_WARN_CELL_FRACTION:
        if n_level:
            reasons.append(
                f"{n_level:,}/{n_cell:,} cells flagged level_risk (type-level ρ well above cross-type reading)"
            )
            next_steps.append(
                "inspect uns['ambidose']['trust']['level_check'] and compare fixed vs mixture ρ"
            )
        if n_over:
            reasons.append(
                f"{n_over:,}/{n_cell:,} cells flagged over_removal (removed >105% of dose or >50% of cell UMIs)"
            )
            next_steps.append(
                "compare corrected counts with layers['raw_counts'] for affected cell types"
            )
        if n_ceil:
            reasons.append(f"{n_ceil:,}/{n_cell:,} cells flagged ceiling_risk (ρ >= 0.95)")
            next_steps.append(
                "check whether low-UMI debris/empty droplets were included in cell_barcodes"
            )
        if n_low:
            reasons.append(
                f"{n_low:,}/{n_cell:,} cells flagged low_evidence (too few informative genes)"
            )
        if n_type:
            reasons.append(
                f"{n_type:,}/{n_cell:,} cells flagged type_structure_risk (cell group too small or single-type)"
            )
    if (
        n_under
        and not sample_unspent
        and (n_under / n_cell) > _VERDICT_WARN_UNDER_EXECUTION_FRACTION
    ):
        reasons.append(
            f"{n_under:,}/{n_cell:,} cells flagged under_execution (less than half of estimated dose removed)"
        )

    severe_count = n_chi_low + n_level + n_over + n_ceil
    ok_frac = n_ok / n_cell
    if (ok_frac < 0.5 and (severe_count >= 0.5 * n_cell or sample_unspent)) or (
        n_ok == 0 and severe_count > 0
    ):
        verdict = "FAIL"
    elif reasons:
        verdict = "WARN"
    else:
        verdict = "PASS"
    # Deduplicate next steps while preserving order
    next_steps = list(dict.fromkeys(next_steps))
    return verdict, reasons, next_steps


_INTERNAL_DENOISE_OBS = (
    "ambidose_d_raw",
    "ambidose_rho_raw",
    "ambidose_n_dose_genes",
    "ambidose_dose_fallback",
    "ambidose_one_type",
    "ambidose_shrink_w",
    "ambidose_dose_mixture",
    "ambidose_rho_mixture",
    "ambidose_dose_mixture_cell",
    "ambidose_rho_mixture_cell",
    "ambidose_dose_mixture_empty",
    "ambidose_rho_mixture_empty",
    "ambidose_mixture_profile",
    "ambidose_mixture_status",
    "ambidose_mixture_n_genes",
    "ambidose_mixture_iterations",
    "ambidose_mixture_converged",
    "ambidose_mixture_profile_tv",
    "ambidose_mixture_split",
    "ambidose_mixture_empty_tv",
    "ambidose_dose_log2_ratio",
    "ambidose_dose_rho_gap",
    "ambidose_dose_disagreement",
    "ambidose_dose_diagnosis",
    "ambidose_dose_rule",
    "ambidose_dose_selected",
    "ambidose_zero_dose_removed",
    "ambidose_trust_under_execution",
    "ambidose_trust_over_removal",
    "ambidose_trust_ceiling",
    "ambidose_trust_low_evidence",
    "ambidose_trust_chi_low_evidence",
    "ambidose_trust_type_structure",
    "ambidose_trust_level_risk",
    "ambidose_trust_level_capped",
)


def _clear_internal_denoise_obs(adata: AnnData) -> None:
    for column in _INTERNAL_DENOISE_OBS:
        if column in adata.obs:
            del adata.obs[column]


def _print_denoise_summary(
    counts: dict,
    *,
    n_cell: int,
    n_empty: int,
    median_dose: float,
    median_rho: float,
    median_execution_ratio: float | None,
    layer_out: str,
    trust_meta: dict | None = None,
) -> None:
    """Print the result and explain rho-specific QC flags."""
    n_ok = counts.get(TRUST_OK, 0)
    n_flagged = n_cell - n_ok
    ok_pct = 100.0 * n_ok / n_cell if n_cell else 0.0
    flagged_pct = 100.0 * n_flagged / n_cell if n_cell else 0.0
    trust_meta = trust_meta or {}
    verdict = trust_meta.get("verdict")
    verdict_reasons = trust_meta.get("verdict_reasons") or []
    verdict_next_steps = trust_meta.get("verdict_next_steps") or []
    sample_unspent = bool(trust_meta.get("sample_dose_unspent", False))

    log = get_logger()
    emit_verdict = log.warning if verdict in ("WARN", "FAIL") else log.info
    log.info("ambidose: denoise completed")
    log.info("  cells corrected:             %s", f"{n_cell:,}")
    log.info("  reference empty droplets:    %s", f"{n_empty:,}")
    log.info("  median estimated ambient:    %.1f%%", 100.0 * median_rho)
    log.info("  median ambient UMI per cell: %.1f", median_dose)
    if median_execution_ratio is not None:
        log.info(
            "  median dose actually removed: %.1f%%",
            100.0 * median_execution_ratio,
        )
    log.info("  corrected counts:            layers[%r]", layer_out)
    log.info("ambidose: QC for estimated ambient fractions")
    log.info(
        "  suitable for interpretation: %s cells (%.1f%%)",
        f"{n_ok:,}",
        ok_pct,
    )
    log.info(
        "  interpret with caution:      %s cells (%.1f%%)",
        f"{n_flagged:,}",
        flagged_pct,
    )
    reasons = (
        (TRUST_LEVEL_CAPPED, "dose capped by level_risk guardrail"),
        (TRUST_CHI_LOW_EVIDENCE, "empty-droplet pool had too few UMIs for reliable χ"),
        (TRUST_LOW_EVIDENCE, "too few informative genes"),
        (TRUST_CEILING, "estimate near the upper limit"),
        (TRUST_TYPE, "cell group too small or insufficiently resolved"),
        (TRUST_LEVEL, "type-level ambient estimate well above cross-type evidence"),
        (TRUST_UNDER_EXECUTION, "less than half of estimated dose removed"),
        (TRUST_OVER_REMOVAL, "removal exceeded dose or half of cell UMIs"),
    )
    for key, explanation in reasons:
        count = counts.get(key, 0)
        if count:
            log.info("    %s: %s", f"{count:,}", explanation)
    if sample_unspent:
        pred_u = trust_meta.get("predicted_removed_umi", 0.0)
        act_u = trust_meta.get("actual_removed_umi", 0.0)
        log.warning(
            "ambidose: WARNING: sample_dose_unspent — only %.0f of %.0f predicted ambient UMIs "
            "were removed (<50%%); empty-droplet χ may not match cell counts well",
            act_u,
            pred_u,
        )
    if n_flagged:
        log.info(
            "ambidose: QC flags concern interpretation of obs['ambidose_rho']; "
            "they are not a recommendation to remove those cells. See the QC "
            "report or obs['ambidose_rho_trust'] for cell-level details."
        )
    if verdict:
        emit_verdict("ambidose: overall verdict: %s", verdict)
        for reason in verdict_reasons:
            emit_verdict("  reason: %s", reason)
        for step in verdict_next_steps:
            emit_verdict("  next step: %s", step)


def _load_raw_pool(raw: str | Path | AnnData) -> AnnData:
    """Load ``raw`` (a path or an already-loaded AnnData) into one raw
    droplet-pool AnnData for :func:`_denoise_onto_filtered`.

    Feature identity is validated before a working copy is deduplicated.
    """
    if isinstance(raw, AnnData):
        raw_adata = raw.copy()
    else:
        from .io import read_10x_h5, read_10x_mtx, sniff_input

        resolved = sniff_input(raw)
        if resolved.kind == "root":
            raise ValueError(
                f"{raw!r} resolves to a multi-library root directory; pass one "
                "library's own raw path (or an already-loaded raw AnnData)"
            )
        if resolved.kind == "h5ad":
            import scanpy as sc

            raw_adata = sc.read_h5ad(resolved.raw)
        elif resolved.kind == "mtx":
            raw_adata = read_10x_mtx(resolved.raw)
        else:
            raw_adata = read_10x_h5(resolved.raw)
    _feature_keys(raw_adata, where="raw pool")
    raw_adata.var_names_make_unique()
    return raw_adata


def _denoise_onto_filtered(adata: AnnData, raw: str | Path | AnnData, **kwargs) -> AnnData:
    """Implements ``denoise(adata, raw=..., ...)``; see :func:`denoise`.

    Runs the ordinary raw-pool ``denoise()`` path with ``adata``'s own
    barcodes as the whitelist, then copies the results back onto a
    barcode/gene-aligned copy of the ORIGINAL ``adata`` (not the bigger
    raw+empty-droplet object) so a filtered, already-scanpy-loaded object
    is what the caller gets back -- with ``X`` set to the denoised counts
    and the original input preserved in ``layers["raw_counts"]``
    (``analysis_ready()``'s own convention), not left as the input counts.

    ``report=`` (forwarded via ``**kwargs``) is written from the raw pool
    BEFORE it is reduced to ``adata``'s own cells, so the report still gets
    the full empty-droplet panels. Calling ``write_report()``/``summarize()``
    yourself afterward on the object this function returns sees cells only
    (``n_empty``/``n_other`` read 0, droplet-class/barcode-rank panels show
    cells only) since the empty droplets are not carried into the returned
    copy.
    """
    if kwargs.get("cell_barcodes") is not None:
        raise ValueError(
            "pass only one of `raw` (adata's own obs_names become the whitelist) or cell_barcodes"
        )
    _reject_view(adata, "denoise")

    raw_adata = _load_raw_pool(raw)
    sample_key = kwargs.get("sample_key")
    if sample_key is not None and sample_key not in raw_adata.obs.columns:
        raise KeyError(f"sample_key={sample_key!r} not in raw adata.obs")
    whitelist = list(adata.obs_names.astype(str))
    filtered_barcodes = _normalized_barcode_map(whitelist, where="filtered adata")
    raw_barcodes = _normalized_barcode_map(raw_adata.obs_names, where="raw pool")
    missing_barcodes = [key for key in filtered_barcodes if key not in raw_barcodes]
    if missing_barcodes:
        raise ValueError(
            f"raw= requires every filtered barcode to map to the raw pool; "
            f"{len(missing_barcodes)}/{len(whitelist)} are missing"
        )
    filtered_features = _feature_keys(adata, where="filtered adata")
    raw_features = _feature_keys(raw_adata, where="raw pool")
    feature_to_raw_pos = {key: i for i, key in enumerate(raw_features)}
    missing_features = [key for key in filtered_features if key not in feature_to_raw_pos]
    if missing_features:
        adt_hint = ""
        if "feature_types" in adata.var.columns:
            ft_by_key = dict(
                zip(filtered_features, adata.var["feature_types"].astype(str), strict=True)
            )
            missing_non_gex = {
                ft_by_key[k] for k in missing_features if ft_by_key.get(k) != "Gene Expression"
            }
            if missing_non_gex:
                adt_hint = (
                    f" (missing features include non-'Gene Expression' types: "
                    f"{sorted(missing_non_gex)}; subset adata to Gene Expression features "
                    "first, e.g. adata = adata[:, adata.var['feature_types'] == 'Gene Expression'].copy())"
                )
        raise ValueError(
            f"raw= requires every filtered feature to map to the raw pool; "
            f"{len(missing_features)}/{adata.n_vars} are missing{adt_hint}"
        )
    # Spot-check count agreement between filtered adata (X or raw counts layer)
    # and raw_adata.X so passing a raw matrix from a different library with
    # overlapping barcodes fails fast instead of silently corrupting counts.
    raw_mode_warnings: list[str] = _warn_if_possible_multi_library(adata, sample_key=sample_key)
    if adata.n_obs > 0 and adata.n_vars > 0:
        raw_obs_pos = {name: i for i, name in enumerate(raw_adata.obs_names.astype(str))}
        n_check = min(200, adata.n_obs)
        check_idx = np.linspace(0, adata.n_obs - 1, n_check, dtype=np.int64)
        filt_keys_list = list(filtered_barcodes.keys())
        raw_row_idx = np.array(
            [raw_obs_pos[raw_barcodes[filt_keys_list[i]]] for i in check_idx], dtype=np.int64
        )
        raw_col_idx = np.array(
            [feature_to_raw_pos[key] for key in filtered_features], dtype=np.int64
        )
        check_matrix = None
        check_source = None
        non_int_reason = None
        if adata.X is not None:
            sub_x = _as_csr(adata.X)[check_idx]
            x_is_int, x_reason = _check_raw_integer_counts(sub_x)
            if x_is_int:
                check_matrix = sub_x
                check_source = "adata.X"
            else:
                non_int_reason = x_reason
        if check_matrix is None:
            for lname in ("counts", "raw_counts", "raw"):
                if lname in adata.layers and adata.layers[lname] is not None:
                    sub_l = _as_csr(adata.layers[lname])[check_idx]
                    l_is_int, _ = _check_raw_integer_counts(sub_l)
                    if l_is_int:
                        check_matrix = sub_l
                        check_source = f"adata.layers[{lname!r}]"
                        break
        if check_matrix is not None:
            sub_raw = _as_csr(raw_adata.X)[raw_row_idx][:, raw_col_idx]
            diff = (check_matrix.astype(np.float64) - sub_raw.astype(np.float64)).tocsr()
            if diff.data.size and bool(np.any(np.abs(diff.data) > 1e-6)):
                raise ValueError(
                    f"raw= count mismatch: {check_source} contains integer counts that do not "
                    "match the raw pool for matched barcodes; verify that raw= points "
                    "to the same library as adata"
                )
        else:
            why = (
                "adata.X is None and no integer counts layer was found"
                if adata.X is None
                else f"adata.X does not contain raw integer counts ({non_int_reason}) and no integer counts layer was found"
            )
            msg = (
                f"{why}, so count consistency with raw= could not be verified automatically; "
                "ensure raw= is from the same library"
            )
            get_logger().warning("ambidose: WARNING: %s", msg)
            raw_mode_warnings.append(msg)
    if raw_mode_warnings:
        raw_uns = dict(raw_adata.uns.get("ambidose", {}))
        raw_uns["_extra_input_warnings"] = raw_mode_warnings
        raw_adata.uns["ambidose"] = raw_uns
    if sample_key is not None:
        raw_samples = _validated_sample_values(raw_adata, sample_key)
        matched_raw_samples = np.asarray(
            [raw_samples.loc[raw_barcodes[key]] for key in filtered_barcodes],
            dtype=str,
        )
        if sample_key in adata.obs.columns:
            filtered_samples = _validated_sample_values(adata, sample_key).to_numpy()
            disagree = filtered_samples != matched_raw_samples
            if bool(disagree.any()):
                raise ValueError(
                    "filtered and raw sample assignments disagree for "
                    f"{int(disagree.sum())} matched barcodes"
                )

    requested_calling = kwargs.get("cell_calling")
    if requested_calling is not None and str(requested_calling).strip().lower() not in (
        "off",
        "none",
        "external",
    ):
        raise ValueError(
            "raw= treats adata.obs_names as the complete filtered-cell set; "
            "cell_calling must be 'off' (or omitted) so cells are not dropped"
        )
    type_key = kwargs.get("type_key")
    if type_key is not None:
        if type_key not in adata.obs.columns:
            raise KeyError(f"{type_key!r} missing on filtered adata.obs")
        raw_adata.obs[type_key] = pd.Series(
            [EMPTY_TYPE] * raw_adata.n_obs, index=raw_adata.obs_names, dtype=object
        )
        raw_names = [raw_barcodes[key] for key in filtered_barcodes]
        filtered_names = list(filtered_barcodes.values())
        raw_adata.obs.loc[raw_names, type_key] = adata.obs.loc[filtered_names, type_key].to_numpy()

    kwargs["cell_calling"] = "off"
    kwargs["cell_barcodes"] = whitelist
    denoise(raw_adata, **kwargs)
    cells = analysis_ready(raw_adata)

    cells_barcodes = _normalized_barcode_map(cells.obs_names, where="denoised raw pool")
    cells_names = [cells_barcodes[key] for key in filtered_barcodes]

    filtered_features = _feature_keys(adata, where="filtered adata")
    cells_features = _feature_keys(cells, where="denoised raw pool")
    feature_to_cells_name = dict(zip(cells_features, cells.var_names.astype(str), strict=True))
    missing_features = [key for key in filtered_features if key not in feature_to_cells_name]
    if missing_features:
        raise ValueError(
            f"raw= requires every filtered feature to map to the raw pool; "
            f"{len(missing_features)}/{adata.n_vars} are missing"
        )
    cells_var_names = [feature_to_cells_name[key] for key in filtered_features]

    matched = cells[cells_names, cells_var_names]
    layer_out = kwargs["layer_out"]
    droplet_key = kwargs["droplet_key"]
    out = adata.copy()
    for col in list(out.obs.columns):
        if col.startswith("ambidose"):
            del out.obs[col]
    for col in list(out.var.columns):
        if col == CHI_KEY or col.startswith("ambidose"):
            del out.var[col]
    for name in list(out.layers):
        if str(name).startswith("ambidose"):
            del out.layers[name]
    for key in list(out.uns):
        if str(key).startswith("ambidose"):
            del out.uns[key]
    out.layers[layer_out] = matched.layers[layer_out].copy()
    out.layers["raw_counts"] = matched.layers["raw_counts"].copy()
    for col in matched.obs.columns:
        if col == droplet_key or col.startswith("ambidose"):
            out.obs[col] = matched.obs[col].to_numpy()
    for col in matched.var.columns:
        if col == CHI_KEY or col.startswith("ambidose"):
            out.var[col] = matched.var[col].to_numpy()
    if sample_key is not None:
        out.obs[sample_key] = matched.obs[sample_key].to_numpy()
    out.uns["ambidose"] = copy.deepcopy(matched.uns.get("ambidose", {}))
    out.uns["ambidose"]["input_layer"] = None
    if CHI_KEY in cells.uns:
        sbg = _chi_frame_to_sample_by_gene(cells, cells.uns[CHI_KEY])
        sub_sbg = sbg.loc[:, cells_var_names].copy()
        chi_by_sample = {str(s): sub_sbg.loc[s].to_numpy(dtype=np.float64) for s in sub_sbg.index}
        chi_frame, sample_key_map = _build_chi_frame(chi_by_sample, out.var_names)
        out.uns[CHI_KEY] = chi_frame
        if sample_key_map:
            out.uns["ambidose"]["chi_sample_keys"] = sample_key_map
        else:
            out.uns["ambidose"].pop("chi_sample_keys", None)
    has_var_chi = CHI_KEY in out.var.columns
    has_uns_chi = CHI_KEY in out.uns
    if has_var_chi == has_uns_chi:
        raise RuntimeError("completed raw= result must contain exactly one χ representation")
    out.X = out.layers[layer_out].copy()
    return out


def _rollback_unfinished_denoise(fn):
    """Restore AnnData metadata/columns added by denoise() if it fails mid-run."""

    @functools.wraps(fn)
    def wrapper(adata: AnnData, *args, **kwargs):
        if adata.is_view or getattr(adata, "isbacked", False):
            return fn(adata, *args, **kwargs)
        stored0 = adata.uns.get("ambidose", {})
        was_completed = isinstance(stored0, dict) and (
            stored0.get("core_completed") is True or stored0.get("completed") is True
        )
        obs_copy = adata.obs.copy()
        var_copy = adata.var.copy()
        layer_keys = set(adata.layers.keys())
        had_uns_ambidose = "ambidose" in adata.uns
        prev_uns_ambidose = copy.deepcopy(adata.uns["ambidose"]) if had_uns_ambidose else None
        had_uns_chi = CHI_KEY in adata.uns
        try:
            return fn(adata, *args, **kwargs)
        except BaseException:
            if not was_completed:
                stored1 = adata.uns.get("ambidose", {})
                committed = isinstance(stored1, dict) and (
                    stored1.get("core_completed") is True or stored1.get("completed") is True
                )
                if not committed:
                    adata.obs = obs_copy
                    adata.var = var_copy
                    for key in list(adata.layers.keys()):
                        if key not in layer_keys:
                            del adata.layers[key]
                    if not had_uns_chi and CHI_KEY in adata.uns:
                        del adata.uns[CHI_KEY]
                    if had_uns_ambidose:
                        adata.uns["ambidose"] = prev_uns_ambidose
                    elif "ambidose" in adata.uns:
                        del adata.uns["ambidose"]
            raise

    return wrapper


def _denoise_gex_subset(
    adata: AnnData,
    *,
    is_gex: np.ndarray,
    layer: str | None,
    layer_out: str,
    droplet_key: str,
    **kwargs,
) -> AnnData:
    """Run denoise() on Gene Expression features only, preserving non-GEX features untouched."""
    _reject_view(adata, "denoise")
    gex_idx = np.flatnonzero(is_gex)
    non_gex_idx = np.flatnonzero(~is_gex)
    gex = adata[:, gex_idx].copy()
    denoise(
        gex,
        layer=layer,
        layer_out=layer_out,
        droplet_key=droplet_key,
        gex_only=False,
        **kwargs,
    )
    # Build full-width layers: denoised GEX + untouched original non-GEX
    orig_in = _as_csr(adata.layers[layer] if layer is not None else adata.X)
    gex_den = _as_csr(gex.layers[layer_out])
    # Use sparse column stacking via csc for speed and exactness
    gex_csc = gex_den.tocsc()
    orig_csc = orig_in.tocsc()
    n_obs, n_vars = orig_in.shape
    # Fast column-wise reassembly in CSC format
    cols_data: list[np.ndarray] = []
    cols_indices: list[np.ndarray] = []
    indptr = np.zeros(n_vars + 1, dtype=np.int64)
    gex_pos = {int(v): i for i, v in enumerate(gex_idx)}
    for j in range(n_vars):
        if j in gex_pos:
            k = gex_pos[j]
            s, e = int(gex_csc.indptr[k]), int(gex_csc.indptr[k + 1])
            d = gex_csc.data[s:e]
            idx = gex_csc.indices[s:e]
        else:
            s, e = int(orig_csc.indptr[j]), int(orig_csc.indptr[j + 1])
            d = orig_csc.data[s:e].astype(gex_den.dtype, copy=False)
            idx = orig_csc.indices[s:e]
        cols_data.append(d)
        cols_indices.append(idx)
        indptr[j + 1] = indptr[j] + d.size
    data_cat = np.concatenate(cols_data) if cols_data else np.empty(0, dtype=gex_den.dtype)
    idx_cat = np.concatenate(cols_indices) if cols_indices else np.empty(0, dtype=np.int32)
    full_den = sparse.csc_matrix((data_cat, idx_cat, indptr), shape=(n_obs, n_vars)).tocsr()

    adata.layers["raw_counts"] = orig_in.copy()
    adata.layers[layer_out] = full_den
    if layer is None:
        adata.X = full_den.copy()
    for col in gex.obs.columns:
        if col == droplet_key or col == "n_umi" or col.startswith("ambidose"):
            adata.obs[col] = gex.obs[col].to_numpy()
    for col in gex.var.columns:
        if col == CHI_KEY or col.startswith("ambidose"):
            vals = gex.var[col].to_numpy()
            if np.issubdtype(vals.dtype, np.bool_):
                full_col = np.zeros(n_vars, dtype=bool)
            elif np.issubdtype(vals.dtype, np.integer):
                full_col = np.zeros(n_vars, dtype=vals.dtype)
            elif np.issubdtype(vals.dtype, np.floating):
                full_col = np.zeros(n_vars, dtype=vals.dtype)
            else:
                full_col = np.full(n_vars, "", dtype=object)
            full_col[gex_idx] = vals
            adata.var[col] = full_col
    if CHI_KEY in gex.uns:
        sbg = _chi_frame_to_sample_by_gene(gex, gex.uns[CHI_KEY])
        chi_by_sample = {}
        for s in sbg.index:
            vec = np.zeros(n_vars, dtype=np.float64)
            vec[gex_idx] = sbg.loc[s].to_numpy(dtype=np.float64)
            chi_by_sample[str(s)] = vec
        chi_frame, sample_key_map = _build_chi_frame(chi_by_sample, adata.var_names)
        adata.uns[CHI_KEY] = chi_frame
    else:
        sample_key_map = {}
    uns = copy.deepcopy(gex.uns.get("ambidose", {}))
    # Remap native_genes_by_type indices from GEX-subset columns back to full adata columns.
    native_map = uns.get("native_genes_by_type")
    if isinstance(native_map, dict):
        uns["native_genes_by_type"] = {
            k: np.asarray(gex_idx[np.asarray(v, dtype=np.int64)], dtype=np.int64)
            for k, v in native_map.items()
        }
    uns["gex_only_applied"] = True
    uns["n_non_gex_excluded"] = int(non_gex_idx.size)
    if isinstance(uns.get("params"), dict):
        uns["params"]["gex_only"] = True
    if sample_key_map:
        uns["chi_sample_keys"] = sample_key_map
    adata.uns["ambidose"] = uns
    return adata


@_rollback_unfinished_denoise
def denoise(
    adata: AnnData,
    *,
    raw: str | Path | AnnData | None = None,
    sample_key: str | None = SAMPLE_KEY_DEFAULT,
    type_key: str | None = None,
    empty_umi_max: int | None = None,
    cell_barcodes: str | Path | list[str] | set[str] | None = None,
    expect_cells: int | None = None,
    cell_calling: str | None = None,
    max_cells: int | None = None,
    droplet_key: str = DROPLET_KEY,
    layer: str | None = None,
    layer_out: str = LAYER_OUT,
    clip_negative: bool = True,
    evidence_mode: str = "exposure",
    cross_type_anchor: bool = True,
    relax_hk_when_soup_like: bool = False,
    cap_high_u_to_remaining: bool = True,
    high_u_remaining_multiplier: float = 1.0,
    native_protection: float = NATIVE_PROTECTION_DEFAULT,
    typing_fast: bool = True,
    n_jobs: int | None = None,
    report: bool | str | Path = False,
    doublet_exclude_q: float | None = None,
    gex_only: bool = True,
    clamp_level_risk: bool = True,
    level_risk_cap: float | None = None,
) -> AnnData:
    """Recommended entry: classify (if needed), estimate χ, dose, subtract.

    ``report``: write a QC HTML report (:func:`write_report`) once denoising
    finishes. ``True`` writes ``ambidose_report.html`` in the current
    working directory; a path writes there instead. The path actually used
    is printed to stderr. Default ``False`` (no report).

    ``raw``: pass the matching raw (unfiltered) droplet matrix -- a path
    to a 10x ``.h5``/mtx directory (auto-sniffed the same way the CLI's
    ``--input`` is) or an already-loaded raw ``AnnData`` -- to run
    AmbiDose the more common scanpy way: ``adata`` is your own already-
    filtered, cells-only object (e.g. from ``sc.read_10x_mtx``), its own
    ``obs_names`` become the cell whitelist, and a denoised copy of THIS
    ``adata`` (not the bigger raw+empty-droplet object) is returned --
    instead of loading the raw pool yourself and calling ``analysis_ready()``
    afterward. As with the traditional ``cell_barcodes=`` form below, the
    returned object already has ``X`` set to the denoised counts and the matched cells from the raw pool preserved in
    ``layers["raw_counts"]`` (same convention ``analysis_ready()`` uses) -- ready for ``sc.pp.normalize_total`` etc.
    with no extra step. Mutually exclusive with ``cell_barcodes`` (the whitelist is
    ``adata`` itself). ``layer=`` is not accepted: raw mode always reads
    counts from the raw pool's ``X``. Other keywords, including ``report=``,
    apply to the underlying run -- pass it here to get
    the full report (with empty-droplet panels), written from the raw pool
    before it is reduced to ``adata``'s own cells. Calling
    ``write_report()``/``summarize()`` yourself on the returned object
    still works, but sees cells only (no empty-droplet panels), since the
    returned object never carries empty droplets. See
    :func:`_denoise_onto_filtered`.

    Default groups are label-free coarse Leiden clusters. Pass ``type_key``
    for labels computed outside this package. Dose keeps the typed estimate
    when it agrees with the mixture estimate. ``typing_fast`` uses a cheaper
    graph on libraries with at least ``TYPING_FAST_N_CELLS`` cells.

    Cells come from the Cell Ranger filtered list when one is available
    (``cell_barcodes``, auto-detected ``filtered_*`` next to raw, or
    ``raw=`` filtered ``obs_names``). That list is used as-is. Pass
    ``cell_calling='chi'`` only if that list is known to be over-called.
    Without a filtered list, ``cell_calling='diem'`` / ``'emptydrops'`` /
    ``expect_cells`` build a cell list from the raw matrix.

    ``cell_barcodes`` is only read when droplet labels and χ are not already
    on the object. Passing a new whitelist after a previous ``denoise()``
    raises; drop the droplet column and stored χ, or copy the raw AnnData.

    ``n_jobs`` controls scanpy KNN/Leiden and structure-regression blocks
    (default: auto-detect from CPU affinity and available RAM). It also limits the Monte Carlo p-value step used by cell calling.
    """
    _reject_view(adata, "denoise")
    stored_run = adata.uns.get("ambidose", {})
    if isinstance(stored_run, dict) and (
        stored_run.get("core_completed") is True or stored_run.get("completed") is True
    ):
        required = ["raw_counts", str(stored_run.get("layer_out", LAYER_OUT))]
        missing = [name for name in required if name not in adata.layers]
        if missing:
            raise RuntimeError(
                "This AnnData records a completed AmbiDose run but required "
                f"layers are missing: {missing}"
            )
        raise ValueError(
            "denoise() has already completed on this AnnData; rerunning would "
            "subtract ambient counts a second time"
        )
    if raw is not None and layer is not None:
        raise ValueError(
            "denoise(raw=...) always reads counts from the raw pool X; "
            "layer= is not supported in raw mode"
        )
    _validate_output_layer(layer=layer, layer_out=layer_out)
    if expect_cells is not None and cell_calling is not None:
        calling_method = str(cell_calling).strip().lower()
        if calling_method not in ("ordmag", "force"):
            raise ValueError(f"expect_cells is not used by cell_calling={calling_method!r}")
    if max_cells is not None:
        if max_cells < 1:
            raise ValueError("max_cells must be at least 1")
        calling_method = None if cell_calling is None else str(cell_calling).strip().lower()
        if cell_barcodes is not None and (
            calling_method is None or calling_method in ("off", "none", "external")
        ):
            raise ValueError(
                _need(
                    "max_cells is not used when cell_barcodes is used directly.",
                    "Omit max_cells to keep the filtered barcode list as-is, "
                    "or pass cell_calling='chi' to trim it with max_cells.",
                )
            )
        if (
            cell_barcodes is None
            and expect_cells is None
            and calling_method not in ("diem", "emptydrops")
            and droplet_key not in adata.obs
            and empty_umi_max is not None
        ):
            raise ValueError(
                _need(
                    "max_cells is not used with empty_umi_max cutoff alone.",
                    "Pass cell_calling='diem', 'emptydrops', or expect_cells= to use max_cells.",
                )
            )
    if layer_out in adata.layers:
        raise ValueError(
            f"layer_out={layer_out!r} already exists in adata.layers; "
            "refusing to overwrite user data"
        )
    if raw is None:
        if sample_key is not None and sample_key not in adata.obs.columns:
            raise KeyError(f"sample_key={sample_key!r} not in adata.obs")
        if type_key is not None and type_key not in adata.obs.columns:
            raise KeyError(f"type_key={type_key!r} not in adata.obs")
    if raw is not None:
        return _denoise_onto_filtered(
            adata,
            raw,
            sample_key=sample_key,
            type_key=type_key,
            empty_umi_max=empty_umi_max,
            cell_barcodes=cell_barcodes,
            expect_cells=expect_cells,
            cell_calling=cell_calling,
            max_cells=max_cells,
            droplet_key=droplet_key,
            layer=layer,
            layer_out=layer_out,
            clip_negative=clip_negative,
            evidence_mode=evidence_mode,
            cross_type_anchor=cross_type_anchor,
            relax_hk_when_soup_like=relax_hk_when_soup_like,
            cap_high_u_to_remaining=cap_high_u_to_remaining,
            high_u_remaining_multiplier=high_u_remaining_multiplier,
            doublet_exclude_q=doublet_exclude_q,
            typing_fast=typing_fast,
            n_jobs=n_jobs,
            report=report,
            gex_only=gex_only,
            clamp_level_risk=clamp_level_risk,
            level_risk_cap=level_risk_cap,
        )
    if gex_only and "feature_types" in adata.var.columns:
        ft = adata.var["feature_types"].astype(str)
        is_gex = (ft == "Gene Expression").to_numpy()
        if not is_gex.all():
            if not is_gex.any():
                raise ValueError(
                    "var['feature_types'] contains no 'Gene Expression' features; "
                    "pass gex_only=False to include non-GEX features"
                )
            non_gex_counts = ft[~is_gex].value_counts().to_dict()
            get_logger().warning(
                "ambidose: WARNING: detected non-'Gene Expression' features (%s); "
                "restricting ambient estimation and subtraction to %d 'Gene Expression' "
                "features (non-GEX features are preserved unchanged in layers[%r]; "
                "pass gex_only=False to include all features)",
                non_gex_counts,
                int(is_gex.sum()),
                layer_out,
            )
            return _denoise_gex_subset(
                adata,
                is_gex=is_gex,
                sample_key=sample_key,
                type_key=type_key,
                empty_umi_max=empty_umi_max,
                cell_barcodes=cell_barcodes,
                expect_cells=expect_cells,
                cell_calling=cell_calling,
                max_cells=max_cells,
                droplet_key=droplet_key,
                layer=layer,
                layer_out=layer_out,
                clip_negative=clip_negative,
                evidence_mode=evidence_mode,
                cross_type_anchor=cross_type_anchor,
                relax_hk_when_soup_like=relax_hk_when_soup_like,
                cap_high_u_to_remaining=cap_high_u_to_remaining,
                high_u_remaining_multiplier=high_u_remaining_multiplier,
                typing_fast=typing_fast,
                n_jobs=n_jobs,
                report=report,
                doublet_exclude_q=doublet_exclude_q,
                clamp_level_risk=clamp_level_risk,
                level_risk_cap=level_risk_cap,
            )
    input_matrix = adata.layers[layer] if layer is not None else adata.X
    if "raw_counts" in adata.layers and not _same_matrix(adata.layers["raw_counts"], input_matrix):
        source = f"layers[{layer!r}]" if layer is not None else "X"
        raise ValueError(
            "layers['raw_counts'] already exists but differs from the requested "
            f"input {source}; rename or remove the conflicting layer before denoise()"
        )
    has_var_chi = CHI_KEY in adata.var.columns
    has_uns_chi = CHI_KEY in adata.uns
    if has_var_chi and has_uns_chi:
        raise ValueError("ambiguous χ state: both var and uns representations are present")
    chi_ready = has_var_chi or has_uns_chi
    if cell_barcodes is not None and expect_cells is not None:
        raise ValueError("pass only one of cell_barcodes or expect_cells")
    if cell_barcodes is not None and (droplet_key in adata.obs or chi_ready):
        stale = []
        if droplet_key in adata.obs:
            stale.append(f"obs[{droplet_key!r}]")
        if chi_ready:
            stale.append("stored χ")
        raise ValueError(
            "denoise(cell_barcodes=...) does not re-call cells or re-estimate "
            f"χ on an object that already has {' and '.join(stale)}"
        )
    resolved_n_jobs = _configure_scanpy_n_jobs(n_jobs)
    _reject_view(adata, "denoise")
    _require_raw_integer_counts(adata, layer=layer, fname="denoise")
    uns = dict(adata.uns.get("ambidose", {}))
    uns["droplet_key"] = droplet_key
    uns["layer_out"] = layer_out
    uns["input_layer"] = layer
    adata.uns["ambidose"] = uns
    if droplet_key not in adata.obs:
        # Cells-only object that already carries χ: do not invent empties
        # from a UMI cutoff. Low-UMI cells in a filtered matrix are still
        # cells; treating them as soup would both drop them from dose and
        # (if χ were missing) estimate soup from cells.
        if chi_ready and cell_barcodes is None:
            adata.obs[droplet_key] = pd.Categorical(["cell"] * adata.n_obs)
        elif cell_barcodes is not None:
            calling = None if cell_calling is None else str(cell_calling).strip().lower()
            trust = calling is None or calling in ("off", "none", "external")
            if trust:
                if isinstance(cell_barcodes, (str, Path)):
                    from .io import read_10x_barcodes

                    cell_barcodes = read_10x_barcodes(cell_barcodes)
                n_whitelist = len(cell_barcodes)
                classify_droplets(
                    adata,
                    empty_umi_max=empty_umi_max,
                    cell_barcodes=cell_barcodes,
                    layer=layer,
                    key_added=droplet_key,
                )
                n_called = int((adata.obs[droplet_key].astype(str) == "cell").sum())
                uns = dict(adata.uns.get("ambidose", {}))
                uns["cell_calling"] = {
                    "method": "off",
                    "n_whitelist": n_whitelist,
                    "n_called": n_called,
                    "n_dropped": n_whitelist - n_called,
                }
                adata.uns["ambidose"] = uns
            else:
                if calling != "chi":
                    raise ValueError(
                        _need(
                            f"cell_calling={cell_calling!r} does not use the filtered barcode list.",
                            "Omit cell_calling to use the 10x filtered barcodes as cells. "
                            "Pass cell_calling='chi' only to trim that list against soup.",
                        )
                    )
                if isinstance(cell_barcodes, (str, Path)):
                    from .io import read_10x_barcodes

                    cell_barcodes = read_10x_barcodes(cell_barcodes)
                n_whitelist = len(cell_barcodes)
                called = call_cells(
                    adata,
                    method="chi",
                    cell_barcodes=cell_barcodes,
                    max_cells=max_cells,
                    lower=empty_umi_max if empty_umi_max is not None else 100,
                    layer=layer,
                    n_jobs=resolved_n_jobs,
                )
                uns = dict(adata.uns.get("ambidose", {}))
                uns["cell_calling"] = {
                    "method": "chi",
                    "max_cells": None if max_cells is None else int(max_cells),
                    "n_whitelist": n_whitelist,
                    "n_called": len(called),
                    "n_dropped": n_whitelist - len(called),
                }
                adata.uns["ambidose"] = uns
                from .io import normalize_barcode

                called_ids = {normalize_barcode(x) for x in called}
                rejected = [x for x in cell_barcodes if normalize_barcode(x) not in called_ids]
                classify_droplets(
                    adata,
                    empty_umi_max=empty_umi_max,
                    cell_barcodes=called,
                    other_barcodes=rejected,
                    layer=layer,
                    key_added=droplet_key,
                )
        elif cell_calling is not None and str(cell_calling).strip().lower() in (
            "off",
            "none",
            "external",
        ):
            raise ValueError(
                _need(
                    "cell_calling='off' has no filtered barcode list to use.",
                    "Pass cell_barcodes= the Cell Ranger filtered barcodes, "
                    "or a Cell Ranger outs/ folder so they are found automatically.",
                )
            )
        elif (
            cell_calling is not None and str(cell_calling).strip().lower() in ("diem", "emptydrops")
        ) or expect_cells is not None:
            method = str(cell_calling).strip().lower() if cell_calling is not None else "ordmag"
            called = call_cells(
                adata,
                method=method,
                expect_cells=expect_cells,
                max_cells=max_cells,
                lower=empty_umi_max if empty_umi_max is not None else 100,
                layer=layer,
                n_jobs=resolved_n_jobs,
            )
            uns = dict(adata.uns.get("ambidose", {}))
            uns["cell_calling"] = {
                "method": method,
                "expect_cells": None if expect_cells is None else int(expect_cells),
                "max_cells": None if max_cells is None else int(max_cells),
                "n_called": len(called),
            }
            adata.uns["ambidose"] = uns
            classify_droplets(
                adata,
                empty_umi_max=empty_umi_max,
                cell_barcodes=called,
                layer=layer,
                key_added=droplet_key,
            )
        elif empty_umi_max is not None:
            get_logger().info("ambidose: empty_umi_max without cell_barcodes is smoke-only")
            classify_droplets(
                adata,
                empty_umi_max=empty_umi_max,
                layer=layer,
                key_added=droplet_key,
            )
        else:
            raise ValueError(
                _need(
                    "denoise() has no cell list.",
                    "Pass a Cell Ranger outs/ folder or cell_barcodes= the "
                    "filtered barcodes TSV. Only if that list is missing, use "
                    "cell_calling='diem' or 'emptydrops'.",
                )
            )
    if sample_key is not None and sample_key not in adata.obs.columns:
        raise KeyError(f"sample_key={sample_key!r} not in adata.obs")
    sk = sample_key
    if sk is not None:
        _validated_sample_values(adata, sk)
        if chi_ready:
            if CHI_KEY not in adata.uns:
                raise ValueError(
                    _need(
                        f"sample_key is set but uns[{CHI_KEY!r}] has no per-library χ.",
                        "Re-run estimate_chi with the same sample_key, or omit sample_key "
                        "for a single library.",
                    )
                )
            _validate_chi_frame(adata, sk)
    uns = dict(adata.uns.get("ambidose", {}))
    uns["version"] = __version__
    uns["params"] = {
        "sample_key": sk,
        "type_key": type_key,
        "empty_umi_max": empty_umi_max,
        "expect_cells": expect_cells,
        "cell_calling": cell_calling,
        "max_cells": max_cells,
        "droplet_key": droplet_key,
        "layer": layer,
        "layer_out": layer_out,
        "clip_negative": bool(clip_negative),
        "evidence_mode": evidence_mode,
        "cross_type_anchor": bool(cross_type_anchor),
        "relax_hk_when_soup_like": bool(relax_hk_when_soup_like),
        "cap_high_u_to_remaining": bool(cap_high_u_to_remaining),
        "high_u_remaining_multiplier": float(high_u_remaining_multiplier),
        "native_protection": float(native_protection),
        "typing_fast": bool(typing_fast),
        "n_jobs": resolved_n_jobs,
        "doublet_exclude_q": doublet_exclude_q,
        "gex_only": bool(gex_only),
        "clamp_level_risk": bool(clamp_level_risk),
        "level_risk_cap": level_risk_cap,
    }
    uns["sample_key"] = sk
    extra_warnings = list(uns.pop("_extra_input_warnings", []))
    input_warnings = list(
        dict.fromkeys(extra_warnings + _warn_if_possible_multi_library(adata, sample_key=sk))
    )
    if input_warnings:
        uns["input_warnings"] = input_warnings
    else:
        uns.pop("input_warnings", None)
    adata.uns["ambidose"] = uns
    if not chi_ready:
        get_logger().info("ambidose: estimating ambient profile (χ) from empty droplets...")
        estimate_chi(adata, droplet_key=droplet_key, sample_key=sk, layer=layer)
    if type_key is None:
        get_logger().info("ambidose: resolving coarse cell types (Leiden clustering)...")
    import scanpy as sc

    previous_scanpy_n_jobs = sc.settings.n_jobs
    sc.settings.n_jobs = resolved_n_jobs
    try:
        resolved = resolve_type_key(
            adata,
            type_key=type_key,
            droplet_key=droplet_key,
            layer=layer,
            sample_key=sk,
            typing_fast=typing_fast,
        )
    finally:
        sc.settings.n_jobs = previous_scanpy_n_jobs
    if doublet_exclude_q is not None:
        from ._droplets import mark_doublets

        get_logger().info("ambidose: scoring doublets before type means...")
        mark_doublets(
            adata,
            droplet_key=droplet_key,
            type_key=resolved,
            sample_key=sk,
            layer=layer,
        )
    with _StageProgress("estimating per-cell ambient dose"):
        estimate_dose_adaptive(
            adata,
            type_key=resolved,
            droplet_key=droplet_key,
            sample_key=sk,
            layer=layer,
            evidence_mode=evidence_mode,
            doublet_exclude_q=doublet_exclude_q,
            clamp_level_risk=clamp_level_risk,
            level_risk_cap=level_risk_cap,
        )
    with _StageProgress("subtracting ambient counts"):
        subtract(
            adata,
            sample_key=sk,
            droplet_key=droplet_key,
            type_key=resolved,
            layer=layer,
            layer_out=layer_out,
            clip_negative=clip_negative,
            cross_type_anchor=cross_type_anchor,
            relax_hk_when_soup_like=relax_hk_when_soup_like,
            cap_high_u_to_remaining=cap_high_u_to_remaining,
            high_u_remaining_multiplier=high_u_remaining_multiplier,
            native_protection=native_protection,
            n_jobs=resolved_n_jobs,
            doublet_exclude_q=doublet_exclude_q,
        )
    adata.layers["raw_counts"] = raw_count_matrix(adata).copy()
    # An explicit layer leaves caller-owned normalized/log-transformed X intact.
    if layer is None:
        adata.X = adata.layers[layer_out].copy()
    uns = dict(adata.uns.get("ambidose", {}))
    uns["subtraction_completed"] = True
    uns["core_completed"] = True
    uns["completed"] = True
    uns["postprocess_completed"] = False
    uns["report_completed"] = not bool(report)
    adata.uns["ambidose"] = uns
    if droplet_key in adata.obs:
        is_cell_diag = adata.obs[droplet_key].astype(str).to_numpy() == "cell"
    else:
        is_cell_diag = np.ones(adata.n_obs, dtype=bool)
    n_empty = (
        int((adata.obs[droplet_key].astype(str) == "empty").sum())
        if droplet_key in adata.obs
        else 0
    )
    n_cell = int(is_cell_diag.sum())
    # Dose and rho are zero on non-cell droplets; summarize cells only.
    d = np.asarray(adata.obs[DOSE_KEY], dtype=np.float64)[is_cell_diag]
    rho = np.asarray(adata.obs[RHO_KEY], dtype=np.float64)[is_cell_diag]
    trust_counts = _write_rho_trust(
        adata,
        droplet_key=droplet_key,
        cell_label="cell",
        layer_out=layer_out,
        type_key=resolved,
        sample_key=sk,
        layer="raw_counts",
    )
    removal = adata.uns.get("ambidose", {}).get("removal", {})
    execution_percentiles = removal.get("execution_ratio_percentiles", {})
    median_execution_ratio = execution_percentiles.get("median")
    _print_denoise_summary(
        trust_counts,
        n_cell=n_cell,
        n_empty=n_empty,
        median_dose=float(np.median(d)) if n_cell else 0.0,
        median_rho=float(np.median(rho)) if n_cell else 0.0,
        median_execution_ratio=median_execution_ratio,
        layer_out=layer_out,
        trust_meta=adata.uns.get("ambidose", {}).get("trust"),
    )
    _clear_internal_denoise_obs(adata)
    uns = dict(adata.uns.get("ambidose", {}))
    uns["postprocess_completed"] = True
    adata.uns["ambidose"] = uns
    if report:
        from .reporting import write_report

        report_path = Path("ambidose_report.html") if report is True else Path(report)
        try:
            write_report(adata, report_path)
            get_logger().info("ambidose: wrote QC report to %s", report_path.resolve())
            uns = dict(adata.uns.get("ambidose", {}))
            uns["report_completed"] = True
            adata.uns["ambidose"] = uns
        except Exception as exc:
            get_logger().warning(
                "ambidose: WARNING: denoising completed, but writing QC report to %s failed: %s",
                report_path,
                exc,
            )
            uns = dict(adata.uns.get("ambidose", {}))
            uns["report_completed"] = False
            uns["report_error"] = str(exc)
            adata.uns["ambidose"] = uns
    return adata


def analysis_ready(
    adata: AnnData,
    *,
    droplet_key: str | None = None,
    cell_label: str = "cell",
    denoised_layer: str | None = None,
    raw_layer: str = "raw_counts",
) -> AnnData:
    """Return cell-only AnnData with corrected X and preserved raw counts.

    Droplet column and denoised layer default to the keys ``denoise()`` stored
    in ``uns['ambidose']``.
    """
    stored_key, stored_layer = require_run_keys(adata)
    if droplet_key is None:
        droplet_key = stored_key
    if denoised_layer is None:
        denoised_layer = stored_layer
    if raw_layer == denoised_layer:
        raise ValueError("raw_layer must differ from denoised_layer")
    if raw_layer != "raw_counts" and raw_layer in adata.layers:
        raise ValueError(
            f"raw_layer={raw_layer!r} already exists in adata.layers; "
            "refusing to overwrite user data"
        )
    if droplet_key not in adata.obs:
        raise KeyError(f"{droplet_key!r} missing; run denoise first")
    if denoised_layer not in adata.layers:
        raise KeyError(f"{denoised_layer!r} missing; run denoise first")
    keep = adata.obs[droplet_key].astype(str).to_numpy() == cell_label
    out = adata[keep].copy()
    # Raw counts may live in a non-X layer (denoise(layer=...)), not X itself;
    # reuse the same resolution order raw_count_matrix()/summarize() use
    # (layers['raw_counts'] -> uns input_layer -> X) instead of assuming X.
    out.layers[raw_layer] = raw_count_matrix(out).copy()
    out.X = out.layers[denoised_layer].copy()
    return out
