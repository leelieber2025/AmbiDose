"""Regression tests for bugs and edge cases fixed in the codebase audit."""

from __future__ import annotations

import h5py
import matplotlib
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

from ambidose._budget import (
    _analytic_anchor_cell_weights,
    _dose_enrichment_scales,
    _integerize_corrected,
    _revoke_u_with_expressing_subset,
    _selected_data_positions,
)
from ambidose._dose import (
    DOSE_RATIO_QUANTILE,
    _calibrate_ratio_quantile,
    _mle_rho_on_genes,
    diagnose_dose_disagreement,
    estimate_dose,
    estimate_dose_adaptive,
)
from ambidose._droplets import _ordmag_count, call_cells, classify_droplets
from ambidose._level import _type_readings, _weighted_median
from ambidose._mixture import _simplex, estimate_dose_mixture
from ambidose._ownership import _cross_type_anchor_mask, _type_sd
from ambidose._shared import (
    CHI_KEY,
    DOSE_KEY,
    DROPLET_KEY,
    EMPTY_TYPE,
    _nb2_phi_from_empty,
    _stable_count_order,
    _validate_chi_frame,
    _validated_type_values,
)
from ambidose.baselines import read_cellbender_h5
from ambidose.cli import _print_run_summary
from ambidose.cli import main as cli_main
from ambidose.datasets import make_toy, merge_type_labels, split_type_labels
from ambidose.io import (
    cast_int32_counts,
    find_filtered_barcodes,
    read_10x_h5,
    read_manifest,
    sniff_input,
    write_10x_mtx,
)
from ambidose.metrics import barnyard_kill_row, leakage_by_species
from ambidose.pp import denoise, estimate_chi
from ambidose.reporting import _jsonable, inspect_input, write_report

matplotlib.use("Agg")


def test_integerize_corrected_does_not_produce_negative_counts_on_near_integer_floats():
    raw = sparse.csr_matrix(np.array([[2.9999995, 5.0]], dtype=np.float64))
    corrected = raw.copy()
    corrected.data[0] = 0.0
    out = _integerize_corrected(
        raw, corrected, gene_keys=np.array(["g0", "g1"]), dose=np.array([3.0])
    )
    assert out.toarray().min() >= 0
    assert out[0, 0] == 0


def test_level_type_readings_ignores_zero_chi_genes():
    rng = np.random.default_rng(0)
    n_types = 5
    n_per = 65
    n_genes = 200
    counts = np.zeros((n_types * n_per, n_genes), dtype=np.float64)
    types = []
    # First 100 genes have positive chi; last 100 genes have chi == 0.
    chi = np.zeros(n_genes, dtype=np.float64)
    chi[:100] = 1.0 / 100.0
    for t in range(n_types):
        r0, r1 = t * n_per, (t + 1) * n_per
        types.extend([f"t{t}"] * n_per)
        # Positive-chi ambient background + type-specific positive-chi markers.
        counts[r0:r1, :100] = rng.poisson(2.0, size=(n_per, 100))
        counts[r0:r1, t * 20 : (t + 1) * 20] += 50.0
        # Zero-chi expressed genes that previously hijacked top-100 markers.
        counts[r0:r1, 100 + t * 20 : 100 + (t + 1) * 20] = 200.0
    x = sparse.csr_matrix(counts)
    n = np.asarray(x.sum(axis=1)).ravel()
    in_sample = np.ones(x.shape[0], dtype=bool)
    _, readings = _type_readings(x, n, chi, in_sample, np.array(types, dtype=object))
    assert len(readings) == n_types


def test_weighted_median_handles_empty_and_zero_weights():
    assert np.isnan(_weighted_median(np.array([1.0, 2.0]), np.array([0.0, 0.0])))
    assert _weighted_median(np.array([3.0, 1.0, 2.0]), np.array([1.0, 1.0, 1.0])) == 2.0


def test_stable_count_order_handles_unsigned_integer_totals():
    adata = AnnData(sparse.csr_matrix(np.array([[0, 0], [10, 20], [5, 5]], dtype=np.uint16)))
    adata.obs_names = ["empty0", "cell1", "cell2"]
    totals = np.asarray(adata.X.sum(axis=1)).ravel()
    assert np.issubdtype(totals.dtype, np.unsignedinteger)
    order = _stable_count_order(adata, totals)
    assert list(adata.obs_names[order]) == ["cell1", "cell2", "empty0"]


def test_classify_droplets_unsigned_uint16_expected_cells():
    x = sparse.csr_matrix(np.array([[0, 0], [1, 0], [50, 50], [40, 40]], dtype=np.uint16))
    adata = AnnData(x)
    adata.obs_names = ["e0", "e1", "c0", "c1"]
    classify_droplets(adata, expected_cells=2)
    assert set(adata.obs_names[adata.obs[DROPLET_KEY] == "cell"]) == {"c0", "c1"}


def test_nb2_phi_and_type_sd_do_not_overflow_uint16():
    x = sparse.csr_matrix(np.array([[300, 10], [310, 12], [290, 8], [305, 11]], dtype=np.uint16))
    phi = _nb2_phi_from_empty(x)
    assert np.isfinite(phi) and phi < 1.0
    mean = np.asarray(x.mean(axis=0)).ravel()
    sd = _type_sd(x, np.arange(4), mean)
    assert np.allclose(sd, np.std(x.toarray().astype(float), axis=0, ddof=1), atol=1e-6)


def test_dose_enrichment_scales_bounded_in_unit_interval():
    x = sparse.csr_matrix(np.array([[10, 1], [10, 2], [10, 3], [10, 4]], dtype=np.float64))
    idx = np.arange(4)
    take = np.array([1.0, 1.0])
    dose = np.array([1.0, 2.0, 3.0, 4.0])
    lib = np.array([100.0, 100.0, 100.0, 100.0])
    scales = _dose_enrichment_scales(x, idx, take, dose, lib)
    assert np.all((scales >= 0.0) & (scales <= 1.0))


def test_revoke_u_with_expressing_subset_sparse_matches_dense():
    dense = np.array(
        [[0, 0, 50], [0, 0, 50], [0, 0, 50], [0, 0, 50], [0, 0, 50]],
        dtype=np.float64,
    )
    chi = np.array([0.4, 0.3, 0.3])
    is_u = np.array([True, True, True])
    lib = np.array([100.0] * 5)
    out_sparse = _revoke_u_with_expressing_subset(
        sparse.csr_matrix(dense), np.arange(5), lib, chi, is_u, min_cells=3
    )
    out_dense = _revoke_u_with_expressing_subset(dense, np.arange(5), lib, chi, is_u, min_cells=3)
    assert np.array_equal(out_sparse, out_dense)
    assert not out_sparse[2]


def test_analytic_anchor_cell_weights_zeros_out_zero_dose_cells():
    x = sparse.csr_matrix(np.array([[10, 5], [10, 5], [10, 5]], dtype=np.float64))
    w, _ = _analytic_anchor_cell_weights(
        x,
        np.arange(3),
        np.array([15.0, 15.0, 15.0]),
        np.array([0.5, 0.5]),
        np.array([True, False]),
        np.array([0.0, 5.0, 10.0]),
    )
    assert w[0] == 0.0
    assert w[1] > 0.0 and w[2] > 0.0


def test_selected_data_positions_unsorted_rows_and_no_zero_drop():
    x = sparse.csr_matrix(np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float64))
    pos = _selected_data_positions(x, np.array([2, 0]))
    pos.eliminate_zeros()
    assert pos[0, 0] == 1  # 1-based position for x.data[0]
    assert pos[2, 1] == 6  # 1-based position for x.data[5]


def test_cross_type_anchor_mask_allows_min_chi_zero():
    x = sparse.csr_matrix(np.ones((40, 20), dtype=np.float64))
    n = np.full(40, 20.0)
    chi = np.array([0.0] * 5 + [1.0 / 15.0] * 15)
    types = np.array(["A"] * 20 + ["B"] * 20, dtype=object)
    means = {"A": np.ones(20), "B": np.ones(20)}
    u_masks = {"A": np.ones(20, dtype=bool), "B": np.ones(20, dtype=bool)}
    res = _cross_type_anchor_mask(x, n, chi, types, means, u_masks, max_type_mean=0.1, min_chi=0.0)
    assert set(res) == {"A", "B"}


def test_simplex_rejects_negative_values_within_pseudocount():
    with pytest.raises(ValueError, match="nonnegative"):
        _simplex(np.array([-1e-9, 1.0]), pseudocount=1e-6)


def test_estimate_dose_mixture_handles_all_zero_cells():
    adata = AnnData(sparse.csr_matrix((10, 5), dtype=np.float64))
    adata.obs_names = [f"c{i}" for i in range(10)]
    adata.var_names = [f"g{i}" for i in range(5)]
    adata.obs[DROPLET_KEY] = "cell"
    adata.obs["cell_type"] = ["A"] * 5 + ["B"] * 5
    adata.var[CHI_KEY] = np.full(5, 0.2)
    dose = estimate_dose_mixture(adata, type_key="cell_type", split_heterogeneous=True)
    assert np.all(dose == 0.0)


def test_calibrate_ratio_quantile_falls_back_when_empty_has_no_positive_ratios():
    x = sparse.csr_matrix((20, 5), dtype=np.float64)
    n = np.zeros(20, dtype=np.float64)
    chi = np.full(5, 0.2)
    q = _calibrate_ratio_quantile(x, n, chi, np.arange(20), np.arange(5))
    assert q == DOSE_RATIO_QUANTILE


def test_mle_rho_on_genes_sparse_matches_formula():
    x = sparse.csr_matrix(np.array([[2.0, 0.0, 3.0], [0.0, 0.0, 0.0]]))
    n = np.array([10.0, 10.0])
    chi = np.array([0.2, 0.3, 0.5])
    rho, nv = _mle_rho_on_genes(x, n, chi, np.array([0, 1]), np.array([0, 2]))
    assert np.isclose(rho[0], 5.0 / (10.0 * 0.7))
    assert nv[0] == 2 and nv[1] == 0


def test_estimate_dose_view_does_not_realize_view():
    adata = make_toy(n_samples=1, seed=0)
    view = adata[:10]
    assert view.is_view
    with pytest.raises(ValueError, match="view"):
        estimate_dose(view)
    assert view.is_view


def test_doublet_exclude_q_still_estimates_dose_for_high_doublet_cells():
    adata = make_toy(n_samples=1, n_cells=60, n_empty=80, seed=1)
    cells = adata.obs_names[adata.obs["droplet"] == "cell"].tolist()
    classify_droplets(adata, cell_barcodes=cells)
    estimate_chi(adata, sample_key=None)
    adata.obs["ambidose_doublet_score"] = np.linspace(0.0, 1.0, adata.n_obs)
    estimate_dose(adata, type_key="cell_type", sample_key=None, doublet_exclude_q=0.8)
    is_cell = adata.obs[DROPLET_KEY].astype(str).to_numpy() == "cell"
    # High-doublet cells should still have finite rho_raw (not skipped as NaN).
    assert np.isfinite(adata.obs.loc[is_cell, "ambidose_rho_raw"]).any()
    high_doublet = is_cell & (adata.obs["ambidose_doublet_score"].to_numpy() > 0.9)
    assert np.isfinite(adata.obs.loc[high_doublet, "ambidose_rho_raw"]).all()


def test_diagnose_dose_disagreement_uses_mean_for_converged_fraction():
    adata = AnnData(sparse.csr_matrix(np.full((4, 3), 10.0)))
    adata.obs[DROPLET_KEY] = "cell"
    adata.obs["n_umi"] = 30.0
    adata.obs[DOSE_KEY] = np.array([15.0, 15.0, 15.0, 15.0])
    adata.obs["ambidose_dose_mixture"] = np.array([3.0, 3.0, 3.0, 3.0])
    adata.obs["ambidose_mixture_converged"] = pd.array([True, False, False, False], dtype="boolean")
    prov = {
        "type_key": "cell_type",
        "sample_key": None,
        "layer": None,
        "droplet_key": DROPLET_KEY,
        "cell_label": "cell",
    }
    adata.uns["ambidose"] = {"dose_provenance": prov, "mixture_provenance": prov}
    summary = diagnose_dose_disagreement(adata, droplet_key=DROPLET_KEY)
    assert np.isclose(summary["mixture_converged_fraction_disagreement"], 0.25)


def test_estimate_dose_adaptive_handles_zero_umi_cells():
    adata = make_toy(n_samples=1, n_cells=20, n_empty=30, seed=2)
    cells = adata.obs_names[adata.obs["droplet"] == "cell"].tolist()
    classify_droplets(adata, cell_barcodes=cells)
    estimate_chi(adata, sample_key=None)
    is_cell = adata.obs[DROPLET_KEY].astype(str).to_numpy() == "cell"
    x = adata.X.toarray()
    x[is_cell] = 0
    adata.X = sparse.csr_matrix(x)
    adata.obs["n_umi"] = np.asarray(adata.X.sum(axis=1)).ravel()
    dose = estimate_dose_adaptive(adata, type_key="cell_type", sample_key=None)
    assert np.all(dose[is_cell] == 0.0)


def test_validated_type_values_keeps_empty_type_sentinel_as_missing():
    adata = AnnData(sparse.csr_matrix((3, 2)))
    adata.obs["t"] = pd.Series(["A", EMPTY_TYPE, None], index=adata.obs_names, dtype=object)
    vals = _validated_type_values(adata, "t")
    assert vals.iloc[0] == "A"
    assert vals.iloc[1] is EMPTY_TYPE
    assert vals.iloc[2] is EMPTY_TYPE


def test_validate_chi_frame_rejects_duplicate_var_names():
    adata = AnnData(sparse.csr_matrix((2, 2)))
    adata.obs["sample"] = ["s1", "s1"]
    adata.var_names = ["g0", "g0"]
    adata.uns[CHI_KEY] = pd.DataFrame([[0.5, 0.5]], index=["s1"], columns=["g0", "g1"])
    with pytest.raises(ValueError, match="unique"):
        _validate_chi_frame(adata, "sample")


def test_ordmag_count_empty_totals():
    assert _ordmag_count(np.array([], dtype=np.float64), 10) == (0, 0.0)


def test_call_cells_rejects_view():
    adata = make_toy(n_samples=1, seed=0)
    with pytest.raises(ValueError, match="view"):
        call_cells(adata[:10], method="ordmag", expect_cells=5)


def test_split_and_merge_type_labels_preserve_missing_values():
    adata = make_toy(n_samples=1, n_cells=20, n_empty=10, seed=0)
    adata.obs["cell_type"] = adata.obs["cell_type"].astype(object)
    adata.obs.iloc[0, adata.obs.columns.get_loc("cell_type")] = None
    adata.obs.iloc[1, adata.obs.columns.get_loc("cell_type")] = np.nan

    split_type_labels(adata, type_key="cell_type", key_added="split_t")
    assert pd.isna(adata.obs["split_t"].iloc[0])
    assert pd.isna(adata.obs["split_t"].iloc[1])

    merge_type_labels(adata, type_key="cell_type", key_added="merge_t")
    assert pd.isna(adata.obs["merge_t"].iloc[0])
    assert pd.isna(adata.obs["merge_t"].iloc[1])


def test_sniff_input_and_find_filtered_barcodes_support_outs_layout(tmp_path):
    adata = make_toy(n_samples=1, n_cells=10, n_empty=20, seed=0)
    sample_dir = tmp_path / "pbmc3k"
    outs = sample_dir / "outs"
    write_10x_mtx(adata, outs / "raw_feature_bc_matrix")
    cells = adata[adata.obs["droplet"] == "cell"].copy()
    write_10x_mtx(cells, outs / "filtered_feature_bc_matrix")

    resolved = sniff_input(sample_dir)
    assert resolved.kind == "mtx"
    assert resolved.raw == outs / "raw_feature_bc_matrix"
    assert resolved.filtered_barcodes == outs / "filtered_feature_bc_matrix" / "barcodes.tsv.gz"
    assert find_filtered_barcodes(outs) == outs / "filtered_feature_bc_matrix" / "barcodes.tsv.gz"


def test_read_10x_h5_multi_genome_filtered_preserves_single_species_cells(tmp_path):
    p = tmp_path / "filtered_barnyard.h5"
    with h5py.File(p, "w") as f:
        for genome, bcs, gene in (
            ("hg19", [b"H1-1", b"M1-1"], b"HUMAN1"),
            ("mm10", [b"M1-1", b"U1-1"], b"MOUSE1"),
        ):
            g = f.create_group(genome)
            g.create_dataset("barcodes", data=np.array(bcs, dtype="S10"))
            g.create_dataset("gene_names", data=np.array([gene], dtype="S10"))
            g.create_dataset("genes", data=np.array([gene], dtype="S10"))
            g.create_dataset("data", data=np.array([10, 10], dtype=np.int32))
            g.create_dataset("indices", data=np.array([0, 0], dtype=np.int32))
            g.create_dataset("indptr", data=np.array([0, 1, 2], dtype=np.int32))
            g.create_dataset("shape", data=np.array([1, 2], dtype=np.int32))
    ad = read_10x_h5(p)
    assert set(ad.obs_names) == {"H1-1", "M1-1", "U1-1"}
    assert set(ad.var["genome"]) == {"hg19", "mm10"}


def test_read_manifest_rejects_empty_raw_counts_and_strips_whitespace(tmp_path):
    m = tmp_path / "manifest.tsv"
    m.write_text("library\traw_counts\tcell_barcodes\ns1\t   \t\n")
    with pytest.raises(ValueError, match="empty raw_counts"):
        read_manifest(m)


def test_read_cellbender_h5_vlen_bytes_and_droplet_latents(tmp_path):
    p = tmp_path / "cb.h5"
    vlen_bytes = h5py.special_dtype(vlen=bytes)
    with h5py.File(p, "w") as f:
        m = f.create_group("matrix")
        m.create_dataset("data", data=np.array([5, 6], dtype=np.int32))
        m.create_dataset("indices", data=np.array([0, 1], dtype=np.int32))
        m.create_dataset("indptr", data=np.array([0, 1, 2], dtype=np.int32))
        m.create_dataset("shape", data=np.array([2, 2], dtype=np.int32))
        m.create_dataset("barcodes", data=np.array([b"AA-1", b"BB-1"], dtype=vlen_bytes))
        m.create_dataset("gene_names", data=np.array([b"G1", b"G1"], dtype=vlen_bytes))
        dl = f.create_group("droplet_latents")
        dl.create_dataset("barcode_indices_for_latents", data=np.array([1], dtype=np.int32))
    ad = read_cellbender_h5(p)
    assert list(ad.obs_names) == ["BB-1"]
    assert ad.var_names.is_unique


def test_inspect_input_generator_barcodes_and_jsonable_np_bool(tmp_path):
    from ambidose.io import write_h5ad

    adata = make_toy(n_samples=1, n_cells=10, n_empty=20, seed=0)
    p = tmp_path / "raw.h5ad"
    write_h5ad(adata, p)
    bcs = (bc for bc in adata.obs_names[adata.obs["droplet"] == "cell"])
    rep = inspect_input(p, cell_barcodes=bcs)
    assert rep["n_whitelist_matched"] == 10
    assert rep["status"] == "ok"
    assert _jsonable({"flag": np.bool_(True), "path": tmp_path}) == {
        "flag": True,
        "path": str(tmp_path),
    }


def test_print_run_summary_handles_zero_cells(capsys):
    _print_run_summary({"total_removed_fraction": 0.0, "median_actual_removed_umi": None})
    err = capsys.readouterr().err
    assert "0.0%" in err


def test_write_report_handles_all_nan_doublet_scores(tmp_path):
    adata = make_toy(n_samples=1, n_cells=20, n_empty=30, seed=0)
    cells = adata.obs_names[adata.obs["droplet"] == "cell"].tolist()
    denoise(adata, cell_barcodes=cells, type_key="cell_type", sample_key=None)
    adata.obs["ambidose_type_residual"] = np.zeros(adata.n_obs)
    adata.obs["ambidose_doublet_score"] = np.full(adata.n_obs, np.nan)
    report_path = tmp_path / "report.html"
    write_report(adata, report_path)
    assert report_path.exists()


def test_cli_input_outs_with_diem_ignores_auto_detected_filtered_barcodes(tmp_path):
    adata = make_toy(n_samples=1, n_cells=15, n_empty=40, seed=0)
    outs = tmp_path / "sample" / "outs"
    write_10x_mtx(adata, outs / "raw_feature_bc_matrix")
    cells = adata[adata.obs["droplet"] == "cell"].copy()
    write_10x_mtx(cells, outs / "filtered_feature_bc_matrix")
    out_h5ad = tmp_path / "out.h5ad"
    rc = cli_main(
        [
            "denoise",
            "--input",
            str(outs),
            "--output",
            str(out_h5ad),
            "--cell-calling",
            "diem",
            "--report",
            "off",
        ]
    )
    assert rc == 0
    assert out_h5ad.exists()


def test_metrics_leakage_and_barnyard_kill_row_denominators():
    raw = AnnData(sparse.csr_matrix(np.array([[10, 2], [2, 10], [1, 1]], dtype=np.float64)))
    raw.var["genome"] = ["hg19", "mm10"]
    raw.obs["ambidose_species"] = ["hg19", "mm10", "unassigned"]
    den = raw.copy()
    row = barnyard_kill_row(raw, den, method="test")
    # Denominator should be 2 assigned cells, not 3 total rows.
    assert np.isclose(row["off_umi_mean"], 2.0)
    assert np.isclose(row["on_umi_mean"], 10.0)

    raw.uns["ambidose"] = {"droplet_key": "custom_drop"}
    with pytest.raises(KeyError, match="custom_drop"):
        leakage_by_species(raw)


def test_cast_int32_counts_empty():
    out = cast_int32_counts(np.array([], dtype=np.float64))
    assert out.dtype == np.int32 and out.size == 0
