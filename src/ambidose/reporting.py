"""Inspection, summaries, and self-contained HTML reports."""

from __future__ import annotations

import json
import os
import tempfile
from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from ._shared import (
    EMPTY_TYPES,
    _check_raw_integer_counts,
    _chi_empty_umi_threshold,
    _chi_frame_to_sample_by_gene,
    _validated_type_values,
)
from .io import normalize_barcode, read_10x_barcodes, read_10x_h5, read_10x_mtx, sniff_input


def _atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> Path:
    """Write text atomically to ``path`` via a sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(text, encoding=encoding)
        current_umask = os.umask(0)
        os.umask(current_umask)
        try:
            os.chmod(tmp_path, 0o666 & ~current_umask)
        except OSError:
            pass
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return path


def _stable_top_n(values: np.ndarray, names, n: int) -> np.ndarray:
    """Indices of the top-``n`` values, descending; ties broken by name so
    the result doesn't depend on incidental gene order in the object."""
    names_arr = np.asarray(names, dtype=str)
    order = np.lexsort((names_arr, -np.asarray(values, dtype=float)))
    return order[:n]


def _jsonable(value):
    if isinstance(value, pd.DataFrame):
        return {
            "index": [str(x) for x in value.index],
            "columns": [str(x) for x in value.columns],
            "data": value.to_numpy().tolist(),
        }
    if isinstance(value, pd.Series):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [_jsonable(v) for v in sorted(value, key=str)]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def summarize(adata: AnnData, *, layer: str | None = None) -> dict:
    """Return a stable, JSON-serializable result summary."""
    from .pp import require_run_keys

    key, layer_out = require_run_keys(adata)
    if layer is None:
        layer = layer_out
    run = adata.uns.get("ambidose", {})
    is_completed = isinstance(run, dict) and (
        run.get("subtraction_completed") is True
        or run.get("core_completed") is True
        or run.get("completed") is True
    )
    if is_completed:
        missing_obs = [
            name for name in ("ambidose_rho", "ambidose_d") if name not in adata.obs.columns
        ]
        missing_layers = [name for name in ("raw_counts", layer_out) if name not in adata.layers]
        if missing_obs or missing_layers:
            raise RuntimeError(
                "completed AmbiDose object is corrupted: "
                f"missing obs columns={missing_obs}, missing layers={missing_layers}"
            )
    if layer not in adata.layers:
        raise KeyError(f"summary layer={layer!r} missing from adata.layers")
    labels = adata.obs[key]
    counts = labels.astype(str).value_counts().to_dict()
    is_cell = labels.astype(str).to_numpy() == "cell"
    rho = np.asarray(adata.obs.get("ambidose_rho", np.zeros(adata.n_obs)), dtype=float)
    dose = np.asarray(adata.obs.get("ambidose_d", np.zeros(adata.n_obs)), dtype=float)
    out = {
        "n_droplets": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_cells": int(counts.get("cell", int(is_cell.sum()))),
        "n_empty": int(counts.get("empty", 0)),
        "n_other": int(counts.get("other", 0)),
        "n_doublet": int(counts.get("doublet", 0)),
        "median_rho": float(np.median(rho[is_cell])) if is_cell.any() else None,
        "median_predicted_ambient_umi": float(np.median(dose[is_cell])) if is_cell.any() else None,
    }
    trust = adata.obs.get("ambidose_rho_trust")
    if trust is not None:
        trust_s = trust.astype(str).to_numpy()
        cell_trust = trust_s[is_cell]
        out["n_trust_ok"] = int((cell_trust == "ok").sum())
        out["n_trust_chi_low_evidence"] = int((cell_trust == "chi_low_evidence").sum())
        out["n_trust_low_evidence"] = int((cell_trust == "low_evidence").sum())
        out["n_trust_ceiling_risk"] = int((cell_trust == "ceiling_risk").sum())
        out["n_trust_type_structure_risk"] = int((cell_trust == "type_structure_risk").sum())
        out["n_trust_level_risk"] = int((cell_trust == "level_risk").sum())
        out["n_trust_level_capped"] = int((cell_trust == "level_capped").sum())
        out["n_trust_under_execution"] = int((cell_trust == "under_execution").sum())
        out["n_trust_over_removal"] = int((cell_trust == "over_removal").sum())
        out["rho_trust_prompt"] = (
            "QC flags apply to quantitative interpretation of ambidose_rho; "
            "they are not cell-filtering recommendations."
        )
    run = adata.uns.get("ambidose", {})
    trust_meta = run.get("trust", {}) if isinstance(run, dict) else {}
    if isinstance(trust_meta, dict):
        if "verdict" in trust_meta:
            out["verdict"] = str(trust_meta["verdict"])
        if "verdict_reasons" in trust_meta:
            out["verdict_reasons"] = list(trust_meta["verdict_reasons"])
        if "verdict_next_steps" in trust_meta:
            out["verdict_next_steps"] = list(trust_meta["verdict_next_steps"])
        if "sample_dose_unspent" in trust_meta:
            out["sample_dose_unspent"] = bool(trust_meta["sample_dose_unspent"])
    removal = run.get("removal", {}) if isinstance(run, dict) else {}
    ratio_percentiles = removal.get("execution_ratio_percentiles", {})
    if ratio_percentiles:
        out["dose_execution_ratio_percentiles"] = {
            key: float(value) for key, value in ratio_percentiles.items()
        }
    dose_meta = run.get("dose", {}) if isinstance(run, dict) else {}
    selection = dose_meta.get("selection", {}) if isinstance(dose_meta, dict) else {}
    if "n_disagreement" in selection:
        out["n_dose_disagreement"] = int(selection["n_disagreement"])
    dose_type_key = adata.uns.get("ambidose", {}).get("dose_type_key")
    if dose_type_key in adata.obs.columns and is_cell.any():
        validated = _validated_type_values(adata, dose_type_key).to_numpy()
        valid_cell = is_cell & np.array([t not in EMPTY_TYPES for t in validated])
        types = validated[valid_cell]
        rho_cell = rho[valid_cell]
        out["median_rho_by_type"] = {
            str(t): float(np.median(rho_cell[types == t])) for t in pd.unique(types)
        }
    if layer in adata.layers:
        from .pp import raw_count_matrix

        raw = raw_count_matrix(adata)
        den = (
            adata.layers[layer].tocsr()
            if sparse.issparse(adata.layers[layer])
            else sparse.csr_matrix(adata.layers[layer])
        )
        # When gex_only excluded non-GEX features (e.g. ADT), measure RNA UMI
        # removal and retention on Gene Expression features only so untouched
        # protein counts do not dilute total_removed_fraction.
        gex_col_mask = None
        if (
            isinstance(run, dict)
            and run.get("gex_only_applied") is True
            and "feature_types" in adata.var.columns
        ):
            ft_mask = (adata.var["feature_types"].astype(str) == "Gene Expression").to_numpy()
            if ft_mask.any() and not ft_mask.all():
                gex_col_mask = ft_mask
        raw_eval = raw[:, gex_col_mask] if gex_col_mask is not None else raw
        den_eval = den[:, gex_col_mask] if gex_col_mask is not None else den
        raw_per_cell = np.asarray(raw_eval.sum(axis=1)).ravel().astype(float)
        den_per_cell = np.asarray(den_eval.sum(axis=1)).ravel().astype(float)
        raw_total = float(raw_per_cell[is_cell].sum())
        removed = float(raw_total - float(den_per_cell[is_cell].sum()))
        removed_per_cell = raw_per_cell - den_per_cell
        retention = np.ones(adata.n_obs, dtype=float)
        positive_raw = raw_per_cell > 0
        retention[positive_raw] = den_per_cell[positive_raw] / raw_per_cell[positive_raw]
        cell_retention = retention[is_cell]
        out["cell_umi_retention_percentiles"] = (
            dict(
                zip(
                    ("p1", "p5", "median", "p95", "p99"),
                    np.percentile(cell_retention, [1, 5, 50, 95, 99]).tolist(),
                    strict=True,
                )
            )
            if cell_retention.size
            else {}
        )
        out["n_cells_below_50pct_umi_retention"] = int((cell_retention < 0.5).sum())
        out["median_actual_removed_umi"] = (
            float(np.median(removed_per_cell[is_cell])) if is_cell.any() else None
        )
        out["total_removed_umi"] = removed
        out["total_removed_fraction"] = removed / raw_total if raw_total else 0.0
        diff = (den.astype(np.float64) - raw.astype(np.float64)).tocsr()
        out["n_inflated"] = int(np.count_nonzero(diff.data > 1e-6))
        gene_removed = (
            adata.var["ambidose_removed_umi"].to_numpy(dtype=float)
            if "ambidose_removed_umi" in adata.var
            else np.asarray(raw[is_cell].sum(axis=0) - den[is_cell].sum(axis=0)).ravel()
        )
        top = _stable_top_n(gene_removed, adata.var_names, 20)
        out["top_removed_genes"] = [
            {"gene": str(adata.var_names[i]), "removed_umi": int(gene_removed[i])}
            for i in top
            if gene_removed[i] > 0
        ]
    chi = adata.var.get("ambidose_chi")
    if chi is not None:
        values = np.asarray(chi, dtype=float)
        top = _stable_top_n(values, adata.var_names, 20)
        out["top_ambient_genes"] = [
            {"gene": str(adata.var_names[i]), "chi": float(values[i])} for i in top
        ]
    elif "ambidose_chi" in adata.uns:
        frame = _chi_frame_to_sample_by_gene(adata, adata.uns["ambidose_chi"])

        def _top_for_library(name):
            row = frame.loc[name]
            top = _stable_top_n(row.to_numpy(dtype=float), row.index, 20)
            return [{"gene": str(row.index[i]), "chi": float(row.iloc[i])} for i in top]

        out["top_ambient_genes_by_library"] = {
            str(name): _top_for_library(name) for name in frame.index
        }
    out["droplet_key"] = key
    out["layer_out"] = layer
    out["input_layer"] = adata.uns.get("ambidose", {}).get("input_layer")
    cell_calling = adata.uns.get("ambidose", {}).get("cell_calling")
    if isinstance(cell_calling, dict):
        out["cell_calling_method"] = cell_calling.get("method")
        if "n_whitelist" in cell_calling:
            out["cell_calling_n_whitelist"] = cell_calling["n_whitelist"]
        if "n_called" in cell_calling:
            out["cell_calling_n_called"] = cell_calling["n_called"]
        if "n_dropped" in cell_calling:
            out["cell_calling_n_dropped"] = cell_calling["n_dropped"]
    if "ambidose_doublet" in adata.obs:
        out["doublet_marking_run"] = True
        out["n_doublet_scrublet"] = int(
            adata.obs["ambidose_doublet"].fillna(False).to_numpy(dtype=bool).sum()
        )
        if "ambidose_type_residual" in adata.obs:
            residual = adata.obs["ambidose_type_residual"].to_numpy(dtype=float)
            finite = np.isfinite(residual)
            out["n_type_residual_scored"] = int(finite.sum())
            out["n_type_residual_doublet_leaning"] = int((residual[finite] > 0).sum())
            out["n_type_residual_soup_leaning"] = int((residual[finite] < 0).sum())
    out["diagnostics"] = _report_diagnostics(adata.uns.get("ambidose", {}))
    return out


def _report_diagnostics(uns) -> dict:
    """Keep QC-useful uns fields; drop per-gene native index lists."""
    if not isinstance(uns, dict):
        return {}
    skip = {"native_genes_by_type"}
    out = {str(k): _jsonable(v) for k, v in uns.items() if k not in skip}
    native = uns.get("native_genes_by_type")
    if isinstance(native, dict):
        out["n_native_genes_by_type"] = {str(k): int(len(v)) for k, v in native.items()}
    return out


def write_summary_json(adata: AnnData, path: str | Path, *, summary: dict | None = None) -> Path:
    """Write :func:`summarize` as JSON atomically."""
    out = Path(path)
    data = summarize(adata) if summary is None else summary
    return _atomic_write_text(out, json.dumps(_jsonable(data), indent=2, sort_keys=True) + "\n")


def guess_gene_symbol_style(var_names) -> str:
    """``"human-like"``/``"mouse-like"``/``"undetermined"`` from mito gene case.

    Human symbols are ``MT-*``, mouse are ``mt-*``. Used by ``inspect``.
    """
    names = [str(g) for g in var_names]
    if sum(g.startswith("MT-") for g in names) > 2:
        return "human-like"
    if sum(g.startswith("mt-") for g in names) > 2:
        return "mouse-like"
    return "undetermined"


def _aggregate_status(statuses) -> str:
    statuses = set(statuses)
    if "error" in statuses:
        return "error"
    if "warn" in statuses:
        return "warn"
    return "ok"


def inspect_input(path: str | Path, *, cell_barcodes=None, empty_umi_max: int = 100) -> dict:
    """Inspect one input without mutating it or running denoising."""
    resolved = sniff_input(path)
    if resolved.kind == "root":
        if cell_barcodes is not None:
            raise ValueError(
                "cell_barcodes is only supported for single-sample inputs, not multi-sample roots"
            )
        libraries = {
            name: inspect_input(lib_path, empty_umi_max=empty_umi_max)
            for name, lib_path in (resolved.samples or {}).items()
        }
        return {
            "kind": "root",
            "input": str(Path(path)),
            "n_libraries": len(libraries),
            "libraries": libraries,
            "status": _aggregate_status(lib["status"] for lib in libraries.values()),
        }
    if resolved.kind == "h5ad":
        import scanpy as sc

        adata = sc.read_h5ad(resolved.raw)
    elif resolved.kind == "mtx":
        adata = read_10x_mtx(resolved.raw)
    else:
        adata = read_10x_h5(resolved.raw)
    source = cell_barcodes if cell_barcodes is not None else resolved.filtered_barcodes
    barcodes = read_10x_barcodes(source) if isinstance(source, (str, Path)) else source
    totals = np.asarray(adata.X.sum(axis=1)).ravel()
    empty_candidates = (totals > 0) & (totals <= empty_umi_max)
    wanted: set[str] | None = None
    obs_norm: list[str] | None = None
    if barcodes is not None:
        wanted = {normalize_barcode(x) for x in barcodes}
        obs_norm = [normalize_barcode(x) for x in adata.obs_names.astype(str)]
        in_whitelist = np.array([x in wanted for x in obs_norm], dtype=bool)
        empty_candidates &= ~in_whitelist
    if sparse.issparse(adata.X):
        if adata.X.format in ("csr", "csc"):
            matrix_bytes = adata.X.data.nbytes + adata.X.indices.nbytes + adata.X.indptr.nbytes
        elif adata.X.format == "coo":
            matrix_bytes = adata.X.data.nbytes + adata.X.row.nbytes + adata.X.col.nbytes
        else:
            x_csr = adata.X.tocsr()
            matrix_bytes = x_csr.data.nbytes + x_csr.indices.nbytes + x_csr.indptr.nbytes
    else:
        matrix_bytes = np.asarray(adata.X).nbytes
    raw_ok, raw_reason = _check_raw_integer_counts(adata.X)
    empty_total_umi = float(totals[empty_candidates].sum()) if bool(empty_candidates.any()) else 0.0
    feature_type_counts = (
        adata.var["feature_types"].astype(str).value_counts().to_dict()
        if "feature_types" in adata.var
        else {"Gene Expression": int(adata.n_vars)}
    )
    report = {
        "kind": resolved.kind,
        "input": str(Path(path)),
        "raw_matrix": str(resolved.raw),
        "n_droplets": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "raw_counts_valid": bool(raw_ok),
        "estimated_matrix_memory_gib": float(matrix_bytes / 1024**3),
        "empty_umi_max": int(empty_umi_max),
        "n_empty_candidates": int(empty_candidates.sum()),
        "empty_total_umi": empty_total_umi,
        "whitelist_source": None if source is None else str(source),
        "whitelist_mode": "missing"
        if source is None
        else "external"
        if cell_barcodes is not None
        else "cellranger_auto",
        "feature_types": feature_type_counts,
        "gene_symbol_style": guess_gene_symbol_style(adata.var_names),
        "obs_columns": [str(x) for x in adata.obs.columns],
    }
    if wanted is not None and obs_norm is not None:
        matched = len(wanted & set(obs_norm))
        report.update(
            n_whitelist=int(len(wanted)),
            n_whitelist_matched=int(matched),
            whitelist_match_fraction=float(matched / len(wanted)) if wanted else 0.0,
        )
    problems = []
    errors = []
    if not raw_ok:
        msg = (
            f"matrix does not contain raw integer UMI counts ({raw_reason}); "
            "denoise requires raw integer counts"
        )
        problems.append(msg)
        errors.append(msg)
    if source is None:
        problems.append("no cell whitelist found; UMI-threshold mode is smoke-only")
    elif report.get("n_whitelist_matched", 0) == 0:
        msg = "no whitelist barcodes matched the raw matrix"
        problems.append(msg)
        errors.append(msg)
    elif report.get("n_whitelist_matched", 0) < report.get("n_whitelist", 0):
        msg = (
            f"only {report['n_whitelist_matched']}/{report['n_whitelist']} whitelist "
            "barcodes matched the raw matrix; denoise requires all whitelist barcodes "
            "to be present"
        )
        problems.append(msg)
        errors.append(msg)
    if report["n_empty_candidates"] < 10:
        msg = (
            f"fewer than 10 candidate empty droplets ({report['n_empty_candidates']}); "
            "denoise requires at least 10 empty droplets"
        )
        problems.append(msg)
        errors.append(msg)
    else:
        chi_umi_min = _chi_empty_umi_threshold(adata.n_vars)
        if empty_total_umi < chi_umi_min:
            problems.append(
                f"low empty-droplet UMI total ({empty_total_umi:.0f} < {chi_umi_min:.0f}); "
                "ambient profile χ may be noisy (chi_low_evidence)"
            )
    non_gex = {k: v for k, v in feature_type_counts.items() if k != "Gene Expression"}
    if non_gex:
        problems.append(
            f"non-Gene Expression features detected ({non_gex}); "
            "denoise defaults to Gene Expression features only"
        )
    report["problems"] = problems
    if errors:
        report["status"] = "error"
    elif problems:
        report["status"] = "warn"
    else:
        report["status"] = "ok"
    return report


def write_inspection_json(report: dict, path: str | Path) -> Path:
    """Write an inspect_input result as JSON atomically."""
    out = Path(path)
    return _atomic_write_text(out, json.dumps(_jsonable(report), indent=2, sort_keys=True) + "\n")


def write_report(adata: AnnData, path: str | Path, *, summary: dict | None = None) -> Path:
    """Write a self-contained HTML QC report for a completed run."""
    import matplotlib.pyplot as plt

    from . import pl

    fig = pl.summary(adata)
    buffer = BytesIO()
    try:
        fig.savefig(buffer, format="png", dpi=140, bbox_inches="tight")
    finally:
        plt.close(fig)
    image = b64encode(buffer.getvalue()).decode("ascii")
    data = summarize(adata) if summary is None else summary
    rows = "".join(
        f"<tr><th>{escape(str(k))}</th><td>{escape(str(v))}</td></tr>"
        for k, v in data.items()
        if not isinstance(v, (dict, list))
    )
    payload = escape(json.dumps(_jsonable(data), indent=2, sort_keys=True))
    n_ok = data.get("n_trust_ok")
    n_cells = data.get("n_cells")
    layer_name = escape(str(data.get("layer_out", "ambidose_denoised")))
    verdict = data.get("verdict")
    verdict_html = ""
    if verdict:
        v_reasons = data.get("verdict_reasons") or []
        v_steps = data.get("verdict_next_steps") or []
        reason_list = (
            "<ul>" + "".join(f"<li>{escape(str(r))}</li>" for r in v_reasons) + "</ul>"
            if v_reasons
            else ""
        )
        step_list = (
            "<p><strong>Next steps:</strong></p><ul>"
            + "".join(f"<li>{escape(str(s))}</li>" for s in v_steps)
            + "</ul>"
            if v_steps
            else ""
        )
        verdict_html = (
            f"<p><strong>Overall QC verdict: {escape(str(verdict))}</strong></p>"
            f"{reason_list}{step_list}"
        )
    banner = (
        verdict_html + "<p><strong>How to read ambient-fraction QC.</strong> "
        f"Corrected counts are stored in <code>{layer_name}</code>. "
        "<code>ambidose_rho_trust</code> identifies cells where "
        "<code>ambidose_rho</code> should be interpreted cautiously. "
        "These flags are not cell-filtering recommendations.</p>"
    )
    if n_ok is not None and n_cells:
        banner += (
            f"<p>Ambient fraction suitable for interpretation: "
            f"<strong>{n_ok}/{n_cells} cells</strong>. "
            f"Interpret with caution: {n_cells - n_ok} cells "
            f"(low empty-droplet χ evidence: {data.get('n_trust_chi_low_evidence', 0)}; "
            f"too few informative genes: {data.get('n_trust_low_evidence', 0)}; "
            f"near upper limit: {data.get('n_trust_ceiling_risk', 0)}; "
            f"unresolved cell group: {data.get('n_trust_type_structure_risk', 0)}; "
            f"type-level estimate above cross-type evidence: {data.get('n_trust_level_risk', 0)}; "
            f"capped by level_risk guardrail: {data.get('n_trust_level_capped', 0)}; "
            f"under-executed dose: {data.get('n_trust_under_execution', 0)}; "
            f"over-removal: {data.get('n_trust_over_removal', 0)}).</p>"
        )
    if data.get("sample_dose_unspent"):
        trust_diag = data.get("diagnostics", {}).get("trust", {})
        pred_u = trust_diag.get("predicted_removed_umi")
        act_u = trust_diag.get("actual_removed_umi")
        ratio_note = (
            f" (removed {act_u:,.0f} of {pred_u:,.0f} predicted ambient UMIs)"
            if isinstance(pred_u, (int, float)) and isinstance(act_u, (int, float)) and pred_u > 0
            else ""
        )
        banner += (
            "<p><strong>Sample-level dose unspent.</strong> "
            f"Less than half of the predicted library-wide ambient dose was actually "
            f"subtracted{ratio_note}. This typically happens when the estimated ambient "
            "profile χ does not align well with counts in cells (for example, low empty-droplet "
            "coverage, mixed libraries without <code>sample_key</code>, or over-estimated ρ). "
            "Inspect per-type ρ, empty-droplet count, and top ambient genes before relying on "
            "quantitative ambient fractions.</p>"
        )
    dependence = data.get("diagnostics", {}).get("type_sample_dependence", {})
    if dependence.get("n_samples", 1) > 1:
        scope = dependence.get("scope", "unknown")
        banner += (
            "<p><strong>Type-library dependence.</strong> "
            f"Typing scope: {escape(str(scope))}; "
            f"Cramers V={float(dependence.get('cramers_v', 0.0)):.3f}; "
            f"median maximum library fraction per type="
            f"{100.0 * float(dependence.get('median_type_sample_fraction', 0.0)):.1f}%. "
            + (
                "Automatic types were constructed independently per library, so library-exclusive cluster labels are expected and are not themselves a warning."
                if scope == "per_sample"
                else "Strong dependence may reflect batch structure or real composition differences; inspect the contingency table."
            )
            + "</p>"
        )
    retention = data.get("cell_umi_retention_percentiles", {})
    if retention:
        banner += (
            "<p><strong>Count-retention check.</strong> "
            f"Total cell UMI retained: {100.0 * (1.0 - data.get('total_removed_fraction', 0.0)):.1f}%. "
            f"Per-cell retention: p1={100.0 * retention['p1']:.1f}%, "
            f"p5={100.0 * retention['p5']:.1f}%, "
            f"median={100.0 * retention['median']:.1f}%. "
            f"Cells below 50% retention: {data.get('n_cells_below_50pct_umi_retention', 0)}. "
            "Validated zero-ambient simulations still lose about 5-7% of total UMIs; "
            "compare corrected counts with raw_counts for expression-sensitive analyses.</p>"
        )
    by_type = data.get("median_rho_by_type")
    type_rows = (
        "<h2>Median &rho; by type</h2><table>"
        + "".join(
            f"<tr><th>{escape(str(t))}</th><td>{escape(f'{v:.3f}')}</td></tr>"
            for t, v in sorted(by_type.items())
        )
        + "</table>"
        if by_type
        else ""
    )
    top_genes = data.get("top_removed_genes")
    gene_rows = (
        "<h2>Top ambient-removed genes</h2>"
        "<table><tr><th>gene</th><th>removed UMI (cells)</th></tr>"
        + "".join(
            f"<tr><td>{escape(str(g['gene']))}</td><td>{g['removed_umi']}</td></tr>"
            for g in top_genes[:20]
        )
        + "</table>"
        if top_genes
        else ""
    )
    background_matched = data.get("diagnostics", {}).get("background_matched_genes")
    background_matched_identity = data.get("diagnostics", {}).get(
        "background_matched_group_identity", {}
    )
    background_matched_rows = ""
    if background_matched:
        max_groups_shown = 100
        group_ids = list(background_matched.keys())
        n_groups_total = len(group_ids)
        group_ids.sort(
            key=lambda gid: int(background_matched_identity.get(gid, {}).get("n_cells", 0)),
            reverse=True,
        )
        shown_ids = group_ids[:max_groups_shown]
        groups_html = "".join(
            f"<tr><td>{escape(str(identity.get('sample', '')) or '(single sample)')}</td>"
            f"<td>{escape(str(identity.get('type', '')))}</td>"
            f"<td>{int(identity.get('n_cells', 0))}</td>"
            f"<td>{escape(str(gene))}</td>"
            f"<td>{float(mean_umi):.3f}</td>"
            f"<td>{100.0 * float(detected):.1f}%</td></tr>"
            for group_id in shown_ids
            for group in [background_matched[group_id]]
            for identity in [background_matched_identity.get(group_id, {})]
            for gene, mean_umi, detected in zip(
                group.get("gene", []),
                group.get("mean_umi_per_cell", []),
                group.get("detection_fraction", []),
                strict=True,
            )
        )
        truncation_note = (
            f"<p>Showing the {max_groups_shown} largest of {n_groups_total} groups "
            "by cell count; see the machine-readable summary for the rest.</p>"
            if n_groups_total > max_groups_shown
            else ""
        )
        background_matched_rows = (
            "<h2>Genes left uncorrected as background-consistent</h2>"
            "<p>These (sample, type) groups had unowned-gene signal that matched "
            "the empty-droplet background, so AmbiDose skipped extra-clear there. "
            "If you independently know a listed gene should be absent from that "
            "cell type (for example, after inspecting marker expression across "
            "clusters), the residual may be contamination beyond what AmbiDose "
            "modeled as normal background. This is a diagnosis.</p>"
            f"{truncation_note}"
            "<table><tr><th>sample</th><th>type</th><th>n cells</th>"
            "<th>gene</th><th>mean UMI/cell</th><th>% cells with UMI&gt;0</th></tr>"
            f"{groups_html}</table>"
        )
    document = f"""<!doctype html><html><head><meta charset="utf-8"><title>AmbiDose QC report</title><style>body{{font:15px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem}}table{{border-collapse:collapse}}th,td{{padding:.35rem .7rem;border:1px solid #ccc;text-align:left}}img{{max-width:100%}}pre{{background:#f5f5f5;padding:1rem;overflow:auto}}.banner{{background:#fff3cd;border:1px solid #ffc107;padding:1rem;margin:1rem 0}}</style></head><body><h1>AmbiDose QC report</h1><div class="banner">{banner}</div><table>{rows}</table><h2>Diagnostics</h2><img alt="AmbiDose summary plots" src="data:image/png;base64,{image}">{type_rows}{gene_rows}{background_matched_rows}<h2>Machine-readable summary</h2><pre>{payload}</pre></body></html>"""
    out = Path(path)
    return _atomic_write_text(out, document, encoding="utf-8")
