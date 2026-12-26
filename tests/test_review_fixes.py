"""Regression tests for silent-error, result-loss, and UX fixes."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData
from scipy import sparse

import ambidose as amdose
from ambidose._shared import (
    CHI_KEY,
    LAYER_OUT,
    RHO_TRUST_KEY,
    TRUST_CHI_LOW_EVIDENCE,
    get_logger,
)
from ambidose.cli import main as cli_main
from ambidose.datasets import make_toy
from ambidose.io import find_10x_samples, sniff_input, write_h5ad
from ambidose.reporting import inspect_input, summarize, write_report


def _run_cli(argv: list[str]) -> tuple[int, str]:
    try:
        rc = cli_main(argv)
        return rc, ""
    except SystemExit as exc:
        if exc.code is None:
            return 0, ""
        if isinstance(exc.code, int):
            return exc.code, ""
        return 1, str(exc.code)


# --- Item 2: raw= count consistency check ---


def test_raw_kwarg_rejects_mismatched_integer_counts():
    raw1 = make_toy(n_samples=1, n_empty=40, n_cells=30, seed=10)
    raw2 = make_toy(n_samples=1, n_empty=40, n_cells=30, seed=99)
    # Force identical barcodes and gene names, different counts
    raw2.obs_names = raw1.obs_names.copy()
    raw2.var_names = raw1.var_names.copy()
    cells = raw1.obs_names[raw1.obs["droplet"].astype(str) == "cell"].tolist()
    filtered = raw1[cells].copy()

    with pytest.raises(ValueError, match="count mismatch"):
        amdose.denoise(filtered, raw=raw2, sample_key=None)


def test_raw_kwarg_warns_when_filtered_is_normalized(caplog):
    raw = make_toy(n_samples=1, n_empty=40, n_cells=30, seed=11)
    cells = raw.obs_names[raw.obs["droplet"].astype(str) == "cell"].tolist()
    filtered = raw[cells].copy()
    filtered.X = sparse.csr_matrix(np.log1p(filtered.X.toarray().astype(np.float64)))

    with caplog.at_level(logging.WARNING, logger="ambidose"):
        out = amdose.denoise(filtered, raw=raw.copy(), sample_key=None)
    assert out.n_obs == len(cells)
    assert any("could not be verified" in rec.message for rec in caplog.records)


# --- Item 3: chi_low_evidence when empty-droplet UMI total is low ---


def test_chi_low_evidence_flagged_for_sparse_empty_pool(caplog):
    rng = np.random.default_rng(7)
    n_genes = 2000
    n_empty = 10
    n_cells = 60
    chi = rng.dirichlet(np.ones(n_genes) * 0.5)
    # 10 empty droplets with ~20 UMI each => ~200 total UMI << 4000 threshold
    empty_x = rng.poisson(20.0 * chi, size=(n_empty, n_genes))
    empty_x[empty_x.sum(axis=1) == 0, 0] = 1
    p1 = rng.dirichlet(np.ones(n_genes) * 0.2)
    p2 = rng.dirichlet(np.ones(n_genes) * 0.2)
    cells_x = np.vstack(
        [
            rng.poisson(0.1 * 2000 * chi + 0.9 * 2000 * p1, size=(n_cells // 2, n_genes)),
            rng.poisson(0.1 * 2000 * chi + 0.9 * 2000 * p2, size=(n_cells // 2, n_genes)),
        ]
    )
    X = sparse.csr_matrix(np.vstack([empty_x, cells_x]).astype(np.float64))
    adata = AnnData(X)
    adata.obs_names = [f"E{i}" for i in range(n_empty)] + [f"C{i}" for i in range(n_cells)]
    adata.var_names = [f"G{i}" for i in range(n_genes)]
    adata.obs["cell_type"] = ["empty"] * n_empty + ["T1"] * (n_cells // 2) + ["T2"] * (n_cells // 2)
    cell_bcs = [f"C{i}" for i in range(n_cells)]

    with caplog.at_level(logging.WARNING, logger="ambidose"):
        amdose.denoise(adata, cell_barcodes=cell_bcs, type_key="cell_type", sample_key=None)

    assert any("chi_low_evidence" in rec.message for rec in caplog.records)
    summary = summarize(adata)
    assert summary["n_trust_chi_low_evidence"] > 0
    assert summary["n_trust_ok"] == 0
    assert summary["verdict"] in ("WARN", "FAIL")
    cell_trust = adata.obs.loc[cell_bcs, RHO_TRUST_KEY].astype(str)
    assert (cell_trust == TRUST_CHI_LOW_EVIDENCE).any()


# --- Item 4: merged multi-library warning when sample_key is None ---


def test_merged_multi_library_warns_on_suffixes_and_batch_col(caplog):
    adata = make_toy(n_samples=1, n_empty=40, n_cells=30, seed=12)
    n = adata.n_obs
    adata.obs_names = [f"BC{i}-1" if i < n // 2 else f"BC{i}-2" for i in range(n)]
    adata.obs["batch"] = ["libA" if i < n // 2 else "libB" for i in range(n)]
    cells = adata.obs_names[adata.obs["droplet"].astype(str) == "cell"].tolist()

    with caplog.at_level(logging.WARNING, logger="ambidose"):
        amdose.denoise(adata, cell_barcodes=cells, type_key="cell_type", sample_key=None)

    msgs = " ".join(rec.message for rec in caplog.records)
    assert "barcode suffixes" in msgs
    assert "batch" in msgs
    assert len(adata.uns["ambidose"].get("input_warnings", [])) >= 2


# --- Item 5: ADT / non-Gene Expression features excluded by default ---


def test_adt_features_excluded_by_default_and_preserved_untouched(caplog):
    adata = make_toy(n_samples=1, n_empty=50, n_cells=40, seed=15)
    n_obs = adata.n_obs
    # Add 5 huge ADT features that would dominate χ if included
    rng = np.random.default_rng(15)
    adt_counts = rng.poisson(500, size=(n_obs, 5)).astype(np.float64)
    X_full = sparse.hstack([adata.X, sparse.csr_matrix(adt_counts)], format="csr")
    var = pd.DataFrame(
        {
            "feature_types": ["Gene Expression"] * adata.n_vars + ["Antibody Capture"] * 5,
        },
        index=list(adata.var_names) + [f"ADT_{i}" for i in range(5)],
    )
    mixed = AnnData(X=X_full, obs=adata.obs.copy(), var=var)
    cells = mixed.obs_names[mixed.obs["droplet"].astype(str) == "cell"].tolist()

    with caplog.at_level(logging.WARNING, logger="ambidose"):
        amdose.denoise(mixed, cell_barcodes=cells, type_key="cell_type", sample_key=None)

    assert any("Antibody Capture" in rec.message for rec in caplog.records)
    assert mixed.uns["ambidose"]["gex_only_applied"] is True
    assert mixed.uns["ambidose"]["n_non_gex_excluded"] == 5
    # ADT χ must be 0, GEX χ sums to 1
    chi = mixed.var[CHI_KEY].to_numpy()
    assert np.allclose(chi[-5:], 0.0)
    assert np.isclose(chi[:-5].sum(), 1.0)
    # ADT counts must be untouched in denoised layer
    np.testing.assert_allclose(mixed.layers[LAYER_OUT][:, -5:].toarray(), adt_counts)


# --- Item 6 & 7: save data before report, early output check, atomic writes ---


def test_cli_saves_data_before_report_failure(tmp_path, monkeypatch):
    adata = make_toy(n_samples=1, n_empty=30, n_cells=20, seed=21)
    inp = tmp_path / "raw.h5ad"
    out = tmp_path / "denoised.h5ad"
    write_h5ad(adata, inp)
    cells = adata.obs_names[adata.obs["droplet"].astype(str) == "cell"].tolist()
    bc_path = tmp_path / "barcodes.tsv"
    bc_path.write_text("\n".join(cells) + "\n")

    def boom(*args, **kwargs):
        raise OSError("disk full on report")

    monkeypatch.setattr("ambidose.reporting.write_report", boom)
    rc, _ = _run_cli(
        [
            "denoise",
            "--input",
            str(inp),
            "--cell-barcodes",
            str(bc_path),
            "--output",
            str(out),
            "--report",
            str(tmp_path / "report.html"),
        ]
    )
    assert rc == 0
    assert out.is_file()
    loaded = sc.read_h5ad(out)
    assert LAYER_OUT in loaded.layers


def test_raw_kwarg_report_failure_still_returns_denoised(tmp_path, monkeypatch):
    raw = make_toy(n_samples=1, n_empty=40, n_cells=30, seed=22)
    cells = raw.obs_names[raw.obs["droplet"].astype(str) == "cell"].tolist()
    filtered = raw[cells].copy()

    def boom(*args, **kwargs):
        raise OSError("cannot write report")

    monkeypatch.setattr("ambidose.reporting.write_report", boom)
    out = amdose.denoise(
        filtered, raw=raw.copy(), sample_key=None, report=tmp_path / "bad_report.html"
    )
    assert out.n_obs == len(cells)
    assert LAYER_OUT in out.layers
    assert out.uns["ambidose"]["report_completed"] is False


def test_cli_fails_fast_on_unwritable_output(tmp_path, monkeypatch):
    inp = tmp_path / "raw.h5ad"
    inp.touch()
    # Passing an existing directory as --output for h5ad must fail before reading input
    existing_dir = tmp_path / "outdir"
    existing_dir.mkdir()

    def should_not_load(*args, **kwargs):
        raise AssertionError("should have failed before loading input")

    monkeypatch.setattr("ambidose.cli._load", should_not_load)
    rc, msg = _run_cli(["denoise", "--input", str(inp), "--output", str(existing_dir)])
    assert rc == 1
    assert "directory" in msg.lower()


# --- Item 8: transposed multi-sample chi + slash in gene and sample names ---


def test_multisample_chi_genes_by_samples_with_slashes_roundtrip(tmp_path):
    adata = make_toy(n_samples=2, n_empty=40, n_cells=30, seed=25)
    # Put '/' in both a gene name and a sample name!
    var_names = list(adata.var_names)
    var_names[0] = "GENE_A/B"
    adata.var_names = var_names
    adata.obs["sample"] = (
        adata.obs["sample"].astype(str).replace({"s0": "donor1/lane1", "s1": "donor2/lane2"})
    )
    cells = adata.obs_names[adata.obs["droplet"].astype(str) == "cell"].tolist()

    amdose.denoise(adata, cell_barcodes=cells, type_key="cell_type", sample_key="sample")
    chi_df = adata.uns[CHI_KEY]
    # Canonical orientation: genes x samples
    assert chi_df.shape == (adata.n_vars, 2)
    assert "GENE_A/B" in chi_df.index

    out_path = tmp_path / "multi_slash.h5ad"
    write_h5ad(adata, out_path)
    reloaded = sc.read_h5ad(out_path)
    s = summarize(reloaded)
    assert set(s["top_ambient_genes_by_library"].keys()) == {"donor1/lane1", "donor2/lane2"}


# --- Item 9: inspect_input matches denoise validation ---


def test_inspect_rejects_partial_whitelist_and_normalized_matrix(tmp_path):
    adata = make_toy(n_samples=1, n_empty=30, n_cells=20, seed=30)
    raw_path = tmp_path / "raw.h5ad"
    write_h5ad(adata, raw_path)
    cells = adata.obs_names[adata.obs["droplet"].astype(str) == "cell"].tolist()

    # Partial whitelist: 20 matched + 1 missing
    rep_partial = inspect_input(raw_path, cell_barcodes=cells + ["MISSING_BC-1"])
    assert rep_partial["status"] == "error"
    assert any("20/21" in p for p in rep_partial["problems"])

    # Normalized matrix
    norm = adata.copy()
    norm.X = sparse.csr_matrix(np.log1p(norm.X.toarray().astype(np.float64)))
    norm_path = tmp_path / "norm.h5ad"
    write_h5ad(norm, norm_path)
    rep_norm = inspect_input(norm_path, cell_barcodes=cells)
    assert rep_norm["status"] == "error"
    assert rep_norm["raw_counts_valid"] is False
    assert any("raw integer" in p for p in rep_norm["problems"])


# --- Item 10: overall verdict and sample_dose_unspent in log & report ---


def test_verdict_and_sample_dose_unspent_in_report(tmp_path):
    adata = make_toy(n_samples=1, n_empty=30, n_cells=20, seed=31)
    cells = adata.obs_names[adata.obs["droplet"].astype(str) == "cell"].tolist()
    amdose.denoise(adata, cell_barcodes=cells, type_key="cell_type", sample_key=None)
    summary = summarize(adata)
    assert summary["verdict"] in ("PASS", "WARN", "FAIL")
    report_path = tmp_path / "qc.html"
    write_report(adata, report_path, summary=summary)
    html = report_path.read_text(encoding="utf-8")
    assert "Overall QC verdict:" in html
    if summary.get("sample_dose_unspent"):
        assert "Sample-level dose unspent" in html


# --- Item 11: --root supports .h5 and cellranger multi / --manifest hint ---


def test_find_10x_samples_finds_h5_and_multi_hint(tmp_path):
    # --root with .h5 only
    s1 = tmp_path / "root_h5" / "libA" / "outs"
    s1.mkdir(parents=True)
    (s1 / "raw_feature_bc_matrix.h5").touch()
    found = find_10x_samples(tmp_path / "root_h5")
    assert "libA" in found
    assert found["libA"] == s1 / "raw_feature_bc_matrix.h5"

    # Cell Ranger multi single-sample layout
    multi = tmp_path / "cr_multi"
    mc = multi / "outs" / "multi" / "count"
    mc.mkdir(parents=True)
    (mc / "raw_feature_bc_matrix.h5").touch()
    ps = multi / "outs" / "per_sample_outs" / "S1" / "count"
    ps.mkdir(parents=True)
    (ps / "sample_filtered_feature_bc_matrix.h5").touch()
    resolved = sniff_input(multi)
    assert resolved.kind == "h5"
    assert resolved.raw == mc / "raw_feature_bc_matrix.h5"
    assert resolved.filtered_barcodes == ps / "sample_filtered_feature_bc_matrix.h5"

    # Unrecognized dir mentions --manifest
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="--manifest"):
        sniff_input(empty_dir)


# --- Item 12: CLI clean errors for corrupt .h5 and missing path ---


def test_cli_clean_errors_for_corrupt_h5_and_missing_path(tmp_path):
    bad_h5 = tmp_path / "corrupt.h5"
    bad_h5.write_bytes(b"not an hdf5 file")
    rc, msg = _run_cli(["inspect", "--input", str(bad_h5)])
    assert rc == 1
    assert "HDF5" in msg or "corrupt.h5" in msg

    missing = tmp_path / "does_not_exist.h5"
    rc2, msg2 = _run_cli(["inspect", "--input", str(missing)])
    assert rc2 == 1
    assert "path not found" in msg2.lower()


# --- Item 13: logger respects user level, propagates, and CLI --quiet/--verbose ---


def test_logger_preserves_user_level_and_propagates(caplog):
    log = logging.getLogger("ambidose")
    old_level = log.level
    old_handlers = list(log.handlers)
    try:
        log.handlers.clear()
        log.setLevel(logging.WARNING)
        got = get_logger()
        assert got.level == logging.WARNING
        assert got.propagate is True
        with caplog.at_level(logging.WARNING, logger="ambidose"):
            got.warning("visible warning")
            got.info("hidden info")
        assert any("visible warning" in r.message for r in caplog.records)
        assert not any("hidden info" in r.message for r in caplog.records)
    finally:
        log.handlers[:] = old_handlers
        log.setLevel(old_level)


def test_cli_quiet_and_verbose_flags(tmp_path):
    log = get_logger()
    old_level = log.level
    try:
        adata = make_toy(n_samples=1, n_empty=20, n_cells=10, seed=40)
        p = tmp_path / "raw.h5ad"
        write_h5ad(adata, p)
        rc, _ = _run_cli(["inspect", "--quiet", "--input", str(p)])
        assert rc == 0
        assert log.level == logging.WARNING
        rc2, _ = _run_cli(["inspect", "--verbose", "--input", str(p)])
        assert rc2 == 0
        assert log.level == logging.DEBUG
    finally:
        log.setLevel(old_level)


# --- Item 1: 30,000+ gene regression test & level_risk guardrail ---


def test_30k_genes_high_shared_expression_level_risk_guardrail():
    """32,000-gene regression test: when fixed overestimates and triggers level_risk,
    the default guardrail clamps executed rho to the cross-type reading."""
    rng = np.random.default_rng(42)
    n_genes = 32_000
    n_types = 6
    cells_per_type = 70
    n_empty = 400
    true_rho = 0.10

    # Shared baseline expression across many genes + type-specific marker blocks
    base = rng.gamma(0.3, 1.0, size=n_genes)
    base = base / base.sum()
    native_profiles = []
    block_size = 150
    for t in range(n_types):
        p = 0.70 * base.copy()
        start = t * block_size
        markers = rng.gamma(2.0, 1.0, size=block_size)
        p[start : start + block_size] += 0.30 * (markers / markers.sum())
        p /= p.sum()
        native_profiles.append(p)
    chi = np.mean(native_profiles, axis=0)
    chi /= chi.sum()

    # Build sparse counts directly via multinomial draws so 32k genes stays fast
    rows_data = []
    rows_idx = []
    indptr = [0]
    obs_names = []
    cell_types = []

    # Empty droplets (~30 UMI each => ~12,000 total empty UMIs >= 5,000)
    for i in range(n_empty):
        umi = int(rng.integers(20, 45))
        g_idx = rng.choice(n_genes, size=umi, p=chi)
        u_g, u_c = np.unique(g_idx, return_counts=True)
        rows_idx.append(u_g)
        rows_data.append(u_c)
        indptr.append(indptr[-1] + u_g.size)
        obs_names.append(f"E{i}")
        cell_types.append("empty")

    # Cells (~2,000 UMI each, 10% ambient + 90% native)
    cell_bcs = []
    for t in range(n_types):
        p_cell = true_rho * chi + (1.0 - true_rho) * native_profiles[t]
        p_cell /= p_cell.sum()
        for j in range(cells_per_type):
            umi = int(rng.integers(1800, 2200))
            g_idx = rng.choice(n_genes, size=umi, p=p_cell)
            u_g, u_c = np.unique(g_idx, return_counts=True)
            rows_idx.append(u_g)
            rows_data.append(u_c)
            indptr.append(indptr[-1] + u_g.size)
            bc = f"C_{t}_{j}"
            obs_names.append(bc)
            cell_bcs.append(bc)
            cell_types.append(f"T{t}")

    X = sparse.csr_matrix(
        (
            np.concatenate(rows_data).astype(np.float64),
            np.concatenate(rows_idx).astype(np.int32),
            np.array(indptr, dtype=np.int64),
        ),
        shape=(len(obs_names), n_genes),
    )
    adata_base = AnnData(X)
    adata_base.obs_names = obs_names
    adata_base.var_names = [f"G{i}" for i in range(n_genes)]
    adata_base.obs["cell_type"] = pd.Categorical(cell_types)

    # Without guardrail vs with guardrail (default)
    ad_unclamped = adata_base.copy()
    amdose.denoise(
        ad_unclamped,
        cell_barcodes=cell_bcs,
        type_key="cell_type",
        sample_key=None,
        clamp_level_risk=False,
    )
    ad_clamped = adata_base.copy()
    amdose.denoise(
        ad_clamped,
        cell_barcodes=cell_bcs,
        type_key="cell_type",
        sample_key=None,
        clamp_level_risk=True,
    )

    sum_unclamped = summarize(ad_unclamped)
    sum_clamped = summarize(ad_clamped)
    # With guardrail enabled, median_rho and total_removed_fraction stay close to true 10%
    assert abs(sum_clamped["median_rho"] - true_rho) < 0.08
    assert sum_clamped["total_removed_fraction"] < 0.16
    # If unclamped triggered level_risk, clamped must have strictly lower error
    if sum_unclamped["n_trust_level_risk"] > 0:
        assert ad_clamped.uns["ambidose"]["dose"]["level_risk_guardrail"]["n_clamped_groups"] > 0
        assert sum_clamped["total_removed_fraction"] < sum_unclamped["total_removed_fraction"]


def test_level_risk_guardrail_clamps_when_fixed_and_mixture_contradict(monkeypatch):
    """When fixed overestimates (0.89), mixture is ~0.08, and cross-type reading is ~0.10,
    the default level_risk guardrail clamps executed rho down to the cross-type reading."""
    rng = np.random.default_rng(123)
    n_genes = 32_000
    n_types = 6
    cells_per_type = 70
    n_empty = 300
    true_rho = 0.10

    native_profiles = []
    block_size = 120
    for t in range(n_types):
        p = np.full(n_genes, 1e-6, dtype=np.float64)
        start = t * block_size
        p[start : start + block_size] = rng.gamma(2.0, 1.0, size=block_size)
        p /= p.sum()
        native_profiles.append(p)
    chi = np.mean(native_profiles, axis=0)
    chi /= chi.sum()

    rows_data, rows_idx, indptr = [], [], [0]
    obs_names, cell_types, cell_bcs = [], [], []
    for i in range(n_empty):
        umi = int(rng.integers(25, 45))
        u_g, u_c = np.unique(rng.choice(n_genes, size=umi, p=chi), return_counts=True)
        rows_idx.append(u_g)
        rows_data.append(u_c)
        indptr.append(indptr[-1] + u_g.size)
        obs_names.append(f"E{i}")
        cell_types.append("empty")
    for t in range(n_types):
        p_cell = true_rho * chi + (1.0 - true_rho) * native_profiles[t]
        p_cell /= p_cell.sum()
        for j in range(cells_per_type):
            umi = int(rng.integers(1500, 2000))
            u_g, u_c = np.unique(rng.choice(n_genes, size=umi, p=p_cell), return_counts=True)
            rows_idx.append(u_g)
            rows_data.append(u_c)
            indptr.append(indptr[-1] + u_g.size)
            bc = f"C_{t}_{j}"
            obs_names.append(bc)
            cell_bcs.append(bc)
            cell_types.append(f"T{t}")

    X = sparse.csr_matrix(
        (
            np.concatenate(rows_data).astype(np.float64),
            np.concatenate(rows_idx).astype(np.int32),
            np.array(indptr, dtype=np.int64),
        ),
        shape=(len(obs_names), n_genes),
    )
    adata_base = AnnData(X)
    adata_base.obs_names = obs_names
    adata_base.var_names = [f"G{i}" for i in range(n_genes)]
    adata_base.obs["cell_type"] = pd.Categorical(cell_types)

    # Simulate the exact contradiction: fixed=0.89, mixture=0.08 => blend=0.42
    from ambidose import _dose as dose_mod

    orig_estimate_dose = dose_mod.estimate_dose

    def inflated_fixed_dose(ad, *args, **kwargs):
        orig_estimate_dose(ad, *args, **kwargs)
        is_c = ad.obs["ambidose_droplet"].astype(str).to_numpy() == "cell"
        n = ad.obs["n_umi"].to_numpy(dtype=np.float64)
        rho = np.zeros(ad.n_obs, dtype=np.float64)
        rho[is_c] = 0.89
        ad.obs["ambidose_rho"] = rho
        ad.obs["ambidose_d"] = rho * n
        return ad.obs["ambidose_d"].to_numpy()

    orig_mix = dose_mod.estimate_dose_mixture

    def inflated_mixture_dose(ad, *args, **kwargs):
        orig_mix(ad, *args, **kwargs)
        is_c = ad.obs["ambidose_droplet"].astype(str).to_numpy() == "cell"
        n = ad.obs["n_umi"].to_numpy(dtype=np.float64)
        rho = np.zeros(ad.n_obs, dtype=np.float64)
        rho[is_c] = 0.40
        ad.obs["ambidose_rho_mixture"] = rho
        ad.obs["ambidose_dose_mixture"] = rho * n
        return ad.obs["ambidose_dose_mixture"].to_numpy()

    monkeypatch.setattr(dose_mod, "estimate_dose", inflated_fixed_dose)
    monkeypatch.setattr(dose_mod, "estimate_dose_mixture", inflated_mixture_dose)

    ad_off = adata_base.copy()
    amdose.denoise(
        ad_off,
        cell_barcodes=cell_bcs,
        type_key="cell_type",
        sample_key=None,
        clamp_level_risk=False,
    )
    ad_on = adata_base.copy()
    amdose.denoise(
        ad_on,
        cell_barcodes=cell_bcs,
        type_key="cell_type",
        sample_key=None,
        clamp_level_risk=True,
    )

    s_off = summarize(ad_off)
    s_on = summarize(ad_on)
    # Without guardrail: level_risk fires across all types and executed rho is inflated (~0.37)
    level_off = ad_off.uns["ambidose"]["trust"]["level_check"]
    assert sum(1 for r in level_off.values() if r["level_risk"]) == n_types
    assert s_off["median_rho"] > 0.30
    assert s_off["verdict"] == "FAIL"
    # With guardrail: monotonically capped at LEVEL_RISK_CAP_DEFAULT (1.1x) cross-type reading,
    # zero float-boundary level_risk leakage, cells labeled level_capped (not ok), verdict is WARN.
    from ambidose._level import LEVEL_RISK_CAP_DEFAULT

    guardrail = ad_on.uns["ambidose"]["dose"]["level_risk_guardrail"]
    assert guardrail["enabled"] is True
    assert guardrail["cap_multiplier"] == LEVEL_RISK_CAP_DEFAULT
    assert guardrail["n_clamped_groups"] == n_types
    assert s_on["n_trust_level_risk"] == 0
    assert s_on["n_trust_level_capped"] > 0
    assert s_on["n_trust_ok"] == 0
    assert s_on["median_rho"] < s_off["median_rho"] * 0.5
    assert abs(s_on["median_rho"] - LEVEL_RISK_CAP_DEFAULT * true_rho) < 0.05
    assert s_on["verdict"] == "WARN"
    assert any("level_risk guardrail" in r for r in s_on.get("verdict_reasons", []))


def test_contingency_columns_sanitized_for_slash_sample_names(tmp_path):
    adata = make_toy(n_samples=2, n_empty=40, n_cells=30, seed=51)
    adata.obs["sample"] = (
        adata.obs["sample"].astype(str).replace({"s0": "donor1/lane1", "s1": "donor2/lane2"})
    )
    cells = adata.obs_names[adata.obs["droplet"].astype(str) == "cell"].tolist()
    amdose.denoise(adata, cell_barcodes=cells, type_key="cell_type", sample_key="sample")
    dep = adata.uns["ambidose"]["type_sample_dependence"]
    assert all("/" not in str(c) for c in dep["contingency"].columns)
    assert "contingency_sample_keys" in dep
    out_path = tmp_path / "slash_contingency.h5ad"
    write_h5ad(adata, out_path)
    assert out_path.is_file()


def test_atomic_writes_preserve_umask_permissions(tmp_path):
    import os
    import stat

    adata = make_toy(n_samples=1, n_empty=30, n_cells=20, seed=52)
    cells = adata.obs_names[adata.obs["droplet"].astype(str) == "cell"].tolist()
    amdose.denoise(adata, cell_barcodes=cells, type_key="cell_type", sample_key=None)
    h5_path = tmp_path / "out.h5ad"
    rep_path = tmp_path / "report.html"
    write_h5ad(adata, h5_path)
    write_report(adata, rep_path)
    cur_umask = os.umask(0)
    os.umask(cur_umask)
    expected_mode = 0o666 & ~cur_umask
    assert stat.S_IMODE(h5_path.stat().st_mode) == expected_mode
    assert stat.S_IMODE(rep_path.stat().st_mode) == expected_mode


def test_raw_kwarg_x_none_and_counts_layer_check_and_filtered_batch():
    raw1 = make_toy(n_samples=1, n_empty=40, n_cells=30, seed=53)
    raw2 = make_toy(n_samples=1, n_empty=40, n_cells=30, seed=54)
    raw2.obs_names = raw1.obs_names.copy()
    raw2.var_names = raw1.var_names.copy()
    cells = raw1.obs_names[raw1.obs["droplet"].astype(str) == "cell"].tolist()

    # adata.X = None with no counts layer works and records a WARN in verdict
    filtered_none = AnnData(obs=raw1[cells].obs.copy(), var=raw1.var.copy())
    filtered_none.obs["batch"] = ["b1" if i < len(cells) // 2 else "b2" for i in range(len(cells))]
    out_none = amdose.denoise(filtered_none, raw=raw1.copy(), sample_key=None)
    s_none = summarize(out_none)
    assert s_none["verdict"] in ("WARN", "FAIL")
    assert any("raw=" in r for r in s_none.get("verdict_reasons", []))
    assert any("batch" in r for r in s_none.get("verdict_reasons", []))

    # Normalized X with mismatched layers["counts"] must raise ValueError
    filtered_norm = raw1[cells].copy()
    filtered_norm.layers["counts"] = filtered_norm.X.copy()
    filtered_norm.X = sparse.csr_matrix(np.log1p(filtered_norm.X.toarray().astype(np.float64)))
    with pytest.raises(ValueError, match="count mismatch"):
        amdose.denoise(filtered_norm, raw=raw2, sample_key=None)


def test_donor_column_does_not_false_warn(caplog):
    adata = make_toy(n_samples=1, n_empty=40, n_cells=30, seed=55)
    adata.obs["donor"] = ["D1" if i < adata.n_obs // 2 else "D2" for i in range(adata.n_obs)]
    cells = adata.obs_names[adata.obs["droplet"].astype(str) == "cell"].tolist()
    with caplog.at_level(logging.WARNING, logger="ambidose"):
        amdose.denoise(adata, cell_barcodes=cells, type_key="cell_type", sample_key=None)
    assert not any("donor" in rec.message for rec in caplog.records)


def test_cellranger_multi_multisample_advises_merging_barcodes(tmp_path):
    multi = tmp_path / "cr_multi_2"
    mc = multi / "outs" / "multi" / "count"
    mc.mkdir(parents=True)
    (mc / "raw_feature_bc_matrix.h5").touch()
    for s in ("S1", "S2"):
        (multi / "outs" / "per_sample_outs" / s / "count").mkdir(parents=True)
    with pytest.raises(ValueError, match="merge"):
        sniff_input(multi)


def test_verdict_5pct_threshold_keeps_single_flagged_cell_pass():
    from ambidose._denoise import _compute_verdict

    verdict, reasons, _steps = _compute_verdict(
        {
            "ok": 1199,
            "chi_low_evidence": 0,
            "low_evidence": 1,
            "ceiling_risk": 0,
            "type_structure_risk": 0,
            "level_risk": 0,
            "under_execution": 0,
            "over_removal": 0,
        },
        n_cell=1200,
        sample_unspent=False,
        input_warnings=[],
    )
    assert verdict == "PASS"
    assert reasons == []


def test_adt_before_gex_remaps_native_indices_and_summarize_excludes_adt():
    adata = make_toy(n_samples=1, n_empty=50, n_cells=40, seed=56)
    n_obs = adata.n_obs
    n_adt = 5
    rng = np.random.default_rng(56)
    adt_counts = rng.poisson(500, size=(n_obs, n_adt)).astype(np.float64)
    # Put ADT columns BEFORE Gene Expression columns!
    X_full = sparse.hstack([sparse.csr_matrix(adt_counts), adata.X], format="csr")
    var = pd.DataFrame(
        {
            "feature_types": ["Antibody Capture"] * n_adt + ["Gene Expression"] * adata.n_vars,
        },
        index=[f"ADT_{i}" for i in range(n_adt)] + list(adata.var_names),
    )
    mixed = AnnData(X=X_full, obs=adata.obs.copy(), var=var)
    cells = mixed.obs_names[mixed.obs["droplet"].astype(str) == "cell"].tolist()

    amdose.denoise(mixed, cell_barcodes=cells, type_key="cell_type", sample_key=None)
    native_map = mixed.uns["ambidose"].get("native_genes_by_type", {})
    for idxs in native_map.values():
        assert all(int(i) >= n_adt for i in idxs)

    # Compare summarize total_removed_fraction vs pure GEX run
    pure = adata.copy()
    amdose.denoise(pure, cell_barcodes=cells, type_key="cell_type", sample_key=None)
    s_mixed = summarize(mixed)
    s_pure = summarize(pure)
    assert np.isclose(
        s_mixed["total_removed_fraction"], s_pure["total_removed_fraction"], atol=1e-6
    )
    # Check version and full params recorded in uns
    assert mixed.uns["ambidose"]["version"] == amdose.__version__ == "0.6.6"
    params = mixed.uns["ambidose"]["params"]
    assert params["gex_only"] is True
    assert params["clamp_level_risk"] is True
    for key in (
        "expect_cells",
        "max_cells",
        "doublet_exclude_q",
        "typing_fast",
        "high_u_remaining_multiplier",
        "relax_hk_when_soup_like",
        "cap_high_u_to_remaining",
        "n_jobs",
    ):
        assert key in params


def test_under_execution_20pct_threshold():
    from ambidose._denoise import _compute_verdict

    base = {
        "chi_low_evidence": 0,
        "low_evidence": 0,
        "ceiling_risk": 0,
        "type_structure_risk": 0,
        "level_risk": 0,
        "over_removal": 0,
    }
    v_ok, _, _ = _compute_verdict(
        {**base, "ok": 880, "under_execution": 120},
        n_cell=1000,
        sample_unspent=False,
        input_warnings=[],
    )
    assert v_ok == "PASS"
    v_warn, reasons, _ = _compute_verdict(
        {**base, "ok": 750, "under_execution": 250},
        n_cell=1000,
        sample_unspent=False,
        input_warnings=[],
    )
    assert v_warn == "WARN"
    assert any("under_execution" in r for r in reasons)


def test_mark_doublets_excludes_adt_features():
    adata = make_toy(n_samples=1, n_empty=40, n_cells=60, seed=57)
    cells = adata.obs_names[adata.obs["droplet"].astype(str) == "cell"].tolist()
    pure = adata.copy()
    amdose.classify_droplets(pure, cell_barcodes=cells)
    amdose.mark_doublets(pure, sample_key=None)

    rng = np.random.default_rng(57)
    adt_counts = rng.poisson(500, size=(adata.n_obs, 5)).astype(np.float64)
    X_full = sparse.hstack([sparse.csr_matrix(adt_counts), adata.X], format="csr")
    var = pd.DataFrame(
        {"feature_types": ["Antibody Capture"] * 5 + ["Gene Expression"] * adata.n_vars},
        index=[f"ADT_{i}" for i in range(5)] + list(adata.var_names),
    )
    mixed = AnnData(X=X_full, obs=adata.obs.copy(), var=var)
    amdose.classify_droplets(mixed, cell_barcodes=cells)
    amdose.mark_doublets(mixed, sample_key=None)
    s_mixed = mixed.obs["ambidose_doublet_score"].to_numpy()
    s_pure = pure.obs["ambidose_doublet_score"].to_numpy()
    fin = np.isfinite(s_mixed) & np.isfinite(s_pure)
    assert fin.sum() == len(cells)
    assert float(np.corrcoef(s_mixed[fin], s_pure[fin])[0, 1]) > 0.99
    np.testing.assert_allclose(s_mixed[fin], s_pure[fin], atol=0.05)


def test_raw_kwarg_filtered_adt_missing_from_gex_raw_gives_adt_hint():
    raw = make_toy(n_samples=1, n_empty=40, n_cells=30, seed=58)
    cells = raw.obs_names[raw.obs["droplet"].astype(str) == "cell"].tolist()
    filt = raw[cells].copy()
    adt = sparse.csr_matrix(np.ones((filt.n_obs, 3), dtype=np.float64))
    filt_adt = AnnData(
        X=sparse.hstack([filt.X, adt], format="csr"),
        obs=filt.obs.copy(),
        var=pd.DataFrame(
            {"feature_types": ["Gene Expression"] * filt.n_vars + ["Antibody Capture"] * 3},
            index=list(filt.var_names) + ["ADT0", "ADT1", "ADT2"],
        ),
    )
    with pytest.raises(ValueError, match="Gene Expression"):
        amdose.denoise(filt_adt, raw=raw, sample_key=None)


def test_backed_anndata_rejected_with_to_memory_hint(tmp_path):
    adata = make_toy(n_samples=1, n_empty=30, n_cells=20, seed=59)
    p = tmp_path / "backed.h5ad"
    write_h5ad(adata, p)
    backed = sc.read_h5ad(p, backed="r")
    try:
        with pytest.raises(ValueError, match="to_memory"):
            amdose.denoise(backed, sample_key=None)
    finally:
        backed.file.close()


def test_cli_help_lists_no_clamp_level_risk(capsys):
    rc, _ = _run_cli(["denoise", "--help"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "--no-clamp-level-risk" in out
    assert "--level-risk-cap" in out


def test_small_types_merged_into_single_verdict_reason():
    from ambidose._denoise import _compute_verdict

    small = {
        f"small_{i:06d}": {"sample": f"s{i % 4}", "type": f"T{i}", "n_cells": 25} for i in range(20)
    }
    verdict, reasons, _ = _compute_verdict(
        {"ok": 1000},
        n_cell=1000,
        sample_unspent=False,
        input_warnings=[],
        guardrail_meta={"unverified": True, "unverified_small_types": small},
    )
    assert verdict == "WARN"
    assert len(reasons) == 1
    assert "20 small/rare type(s)" in reasons[0]
    assert "4 sample(s)" in reasons[0]
