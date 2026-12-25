"""Ambient profile chi from empty droplets."""

from __future__ import annotations

import numpy as np
from anndata import AnnData

from ._dose import _empty_cloud_knee_umi
from ._shared import (
    CHI_KEY,
    DROPLET_KEY,
    SAMPLE_KEY_DEFAULT,
    _as_csr,
    _build_chi_frame,
    _chi_empty_umi_threshold,
    _nb2_phi_from_empty,
    _need,
    _profile,
    _reject_view,
    _require_raw_integer_counts,
    _sample_storage_id,
    _validated_sample_values,
    get_logger,
)


def estimate_chi(
    adata: AnnData,
    *,
    droplet_key: str = DROPLET_KEY,
    empty_label: str = "empty",
    sample_key: str | None = SAMPLE_KEY_DEFAULT,
    layer: str | None = None,
    min_empty: int = 10,
) -> np.ndarray:
    """Estimate a simplex ambient profile from empty droplets.

    ``sample_key=None`` stores one library profile in ``adata.var[CHI_KEY]``.
    An explicit ``sample_key`` requires that obs column and stores a
    gene-by-sample DataFrame in ``adata.uns[CHI_KEY]``, including when the
    column contains only one sample label.
    """
    _reject_view(adata, "estimate_chi")
    if min_empty < 1:
        raise ValueError("min_empty must be at least 1")
    _require_raw_integer_counts(adata, layer=layer, fname="estimate_chi")
    x = adata.layers[layer] if layer is not None else adata.X
    x = _as_csr(x)

    if droplet_key not in adata.obs:
        raise KeyError(f"{droplet_key!r} missing; run classify_droplets first")

    empty = adata.obs[droplet_key].astype(str).to_numpy() == empty_label
    if int(empty.sum()) < min_empty:
        raise ValueError(
            _need(
                f"Need at least {min_empty} empty droplets, got {int(empty.sum())}.",
                "Pass the Cell Ranger raw matrix (raw_feature_bc_matrix), not the "
                "filtered matrix. Empty droplets are barcodes that are not on the "
                "filtered list.",
            )
        )

    if sample_key is not None and sample_key not in adata.obs.columns:
        raise KeyError(f"sample_key={sample_key!r} not in adata.obs")
    use_sample = sample_key is not None
    if not use_sample:
        x_empty = x[empty]
        chi = _profile(x_empty)
        adata.uns.pop(CHI_KEY, None)
        adata.var[CHI_KEY] = chi
        run = dict(adata.uns.get("ambidose", {}))
        n = np.asarray(x.sum(axis=1)).ravel().astype(np.float64)
        run["chi_provenance"] = {
            "sample_key": sample_key,
            "layer": layer,
            "droplet_key": droplet_key,
            "empty_label": empty_label,
        }
        empty_idx = np.flatnonzero(empty)
        total_empty_umi = float(n[empty].sum())
        chi_umi_min = _chi_empty_umi_threshold(adata.n_vars)
        if total_empty_umi < chi_umi_min:
            get_logger().warning(
                "ambidose: WARNING: empty-droplet pool has only %.0f total UMIs "
                "(%d empty droplets, recommended >= %.0f UMIs); χ may be noisy "
                "and ρ estimates will be flagged chi_low_evidence",
                total_empty_umi,
                int(empty.sum()),
                chi_umi_min,
            )
        run.pop("chi_sample_keys", None)
        run["empty_umi"] = {
            _sample_storage_id(None): {
                "sample": "",
                "lam_e": float(n[empty].mean()),
                "knee_umi": float(_empty_cloud_knee_umi(n, empty_idx)),
                "n_empty": int(empty.sum()),
                "total_umi": total_empty_umi,
                "phi": _nb2_phi_from_empty(x_empty),
            }
        }
        adata.uns["ambidose"] = run
        return chi

    if not adata.var_names.is_unique:
        raise ValueError("multi-sample estimate_chi requires unique var_names for gene alignment")
    samples = _validated_sample_values(adata, sample_key)
    names: list[str] = []
    rows: list[np.ndarray] = []
    chi_by_sample: dict[str, np.ndarray] = {}
    empty_umi: dict[str, dict] = {}
    n = np.asarray(x.sum(axis=1)).ravel().astype(np.float64)
    sample_arr = samples.to_numpy()
    for name in samples.unique():
        mask = empty & (sample_arr == name)
        if int(mask.sum()) < min_empty:
            raise ValueError(
                _need(
                    f"Sample {name!r}: need {min_empty} empty droplets, got {int(mask.sum())}.",
                    "Pass the raw matrix for this library and a filtered barcode "
                    "list that is a subset of those barcodes, not the filtered matrix alone.",
                )
            )
        sname = str(name)
        names.append(sname)
        x_empty = x[mask]
        prof = _profile(x_empty, sample=sname)
        rows.append(prof)
        chi_by_sample[sname] = prof
        empty_idx = np.flatnonzero(mask)
        total_empty_umi = float(n[mask].sum())
        chi_umi_min = _chi_empty_umi_threshold(adata.n_vars)
        if total_empty_umi < chi_umi_min:
            get_logger().warning(
                "ambidose: WARNING: sample %r empty-droplet pool has only %.0f total UMIs "
                "(%d empty droplets, recommended >= %.0f UMIs); χ may be noisy "
                "and ρ estimates will be flagged chi_low_evidence",
                sname,
                total_empty_umi,
                int(mask.sum()),
                chi_umi_min,
            )
        empty_umi[_sample_storage_id(sname)] = {
            "sample": sname,
            "lam_e": float(n[mask].mean()),
            "knee_umi": float(_empty_cloud_knee_umi(n, empty_idx)),
            "n_empty": int(mask.sum()),
            "total_umi": total_empty_umi,
            "phi": _nb2_phi_from_empty(x_empty),
        }
    chi = np.vstack(rows)
    if CHI_KEY in adata.var.columns:
        del adata.var[CHI_KEY]
    chi_frame, sample_key_map = _build_chi_frame(chi_by_sample, adata.var_names)
    adata.uns[CHI_KEY] = chi_frame
    run = dict(adata.uns.get("ambidose", {}))
    run["chi_provenance"] = {
        "sample_key": sample_key,
        "layer": layer,
        "droplet_key": droplet_key,
        "empty_label": empty_label,
    }
    if sample_key_map:
        run["chi_sample_keys"] = sample_key_map
    else:
        run.pop("chi_sample_keys", None)
    run["empty_umi"] = empty_umi
    adata.uns["ambidose"] = run
    return chi
