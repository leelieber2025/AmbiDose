"""Invariance and regression tests for AmbiDose 0.6.0 fixes."""

from __future__ import annotations

import importlib.util
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

from ambidose._dose import _dose_quantile_from_chi, estimate_dose
from ambidose._mixture import estimate_dose_mixture
from ambidose._shared import CHI_KEY, DOSE_KEY, DROPLET_KEY, RHO_KEY, _available_ram_bytes
from ambidose._typing import _resolve_coarse_resolution
from ambidose.cli import main as cli_main
from ambidose.io import write_10x_mtx
from ambidose.pp import denoise, estimate_chi


def _make_multitype_adata(
    *,
    n_types: int = 5,
    n_per_type: int = 65,
    n_empty: int = 120,
    n_genes: int = 120,
    seed: int = 7,
    ambient_range: tuple[int, int] = (40, 90),
    empty_range: tuple[int, int] = (20, 60),
) -> AnnData:
    """Synthetic multi-type dataset with >=5 types and >=60 cells/type."""
    rng = np.random.default_rng(seed)
    chi_true = rng.dirichlet(np.ones(n_genes) * 0.5)
    rows = []
    droplets = []
    types = []
    block = n_genes // n_types
    for t in range(n_types):
        prof = np.full(n_genes, 1e-4)
        prof[t * block : (t + 1) * block] = 1.0
        prof /= prof.sum()
        for _ in range(n_per_type):
            n_nat = int(rng.integers(700, 1300))
            n_amb = int(rng.integers(ambient_range[0], ambient_range[1]))
            rows.append(rng.multinomial(n_nat, prof) + rng.multinomial(n_amb, chi_true))
            droplets.append("cell")
            types.append(f"T{t}")
    for _ in range(n_empty):
        n_e = int(rng.integers(empty_range[0], empty_range[1]))
        rows.append(rng.multinomial(n_e, chi_true))
        droplets.append("empty")
        types.append("empty")
    x = sparse.csr_matrix(np.vstack(rows).astype(np.float32))
    obs = pd.DataFrame(
        {
            DROPLET_KEY: np.array(droplets, dtype=object),
            "cell_type": np.array(types, dtype=object),
        },
        index=pd.Index([f"bc_{i:05d}" for i in range(x.shape[0])], dtype=object),
    )
    var = pd.DataFrame(index=pd.Index([f"g_{j:04d}" for j in range(n_genes)], dtype=object))
    return AnnData(X=x, obs=obs, var=var)


def _append_other_droplets(adata: AnnData, other_counts: np.ndarray, prefix: str) -> AnnData:
    n_other = other_counts.shape[0]
    x_all = sparse.vstack(
        [sparse.csr_matrix(adata.X), sparse.csr_matrix(other_counts.astype(np.float32))],
        format="csr",
    )
    obs_other = pd.DataFrame(
        {DROPLET_KEY: ["other"] * n_other, "cell_type": ["other"] * n_other},
        index=[f"{prefix}_{i:05d}" for i in range(n_other)],
    )
    obs = pd.concat([adata.obs, obs_other], axis=0)
    return AnnData(X=x_all, obs=obs, var=adata.var.copy())


def test_h5ad_roundtrip_with_five_types_level_check(tmp_path):
    """5+ types with >=60 cells/type populates level_check and writes cleanly to h5ad."""
    adata = _make_multitype_adata(n_types=5, n_per_type=65, n_empty=120, n_genes=120, seed=11)
    denoise(adata, type_key="cell_type", sample_key=None)

    level_check = adata.uns["ambidose"]["trust"]["level_check"]
    assert isinstance(level_check, dict)
    assert len(level_check) > 0

    out_path = tmp_path / "denoised.h5ad"
    adata.write_h5ad(out_path)
    reloaded = ad.read_h5ad(out_path)
    assert reloaded.shape == adata.shape
    assert set(reloaded.uns["ambidose"]["trust"]["level_check"].keys()) == set(level_check.keys())


def test_invariance_to_other_and_zero_umi_droplets():
    """Adding 0-UMI or high-UMI 'other' droplets must not alter denoised cell outputs."""
    rng = np.random.default_rng(19)
    base = _make_multitype_adata(
        n_types=3,
        n_per_type=40,
        n_empty=100,
        n_genes=90,
        seed=19,
        ambient_range=(70, 120),
        empty_range=(25, 55),
    )
    zeros = np.zeros((300, base.n_vars), dtype=np.float32)
    high_other = rng.poisson(lam=6.0, size=(80, base.n_vars)).astype(np.float32)

    a_base = base.copy()
    a_zero = _append_other_droplets(base, zeros, "zero")
    a_high = _append_other_droplets(base, high_other, "high")

    denoise(a_base, type_key="cell_type", sample_key=None)
    denoise(a_zero, type_key="cell_type", sample_key=None)
    denoise(a_high, type_key="cell_type", sample_key=None)

    cell_names = base.obs_names[base.obs[DROPLET_KEY] == "cell"]
    x_base = a_base[cell_names].X.toarray()
    np.testing.assert_array_equal(a_zero[cell_names].X.toarray(), x_base)
    np.testing.assert_array_equal(a_high[cell_names].X.toarray(), x_base)
    np.testing.assert_allclose(
        a_zero[cell_names].obs[DOSE_KEY].to_numpy(),
        a_base[cell_names].obs[DOSE_KEY].to_numpy(),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        a_high[cell_names].obs[DOSE_KEY].to_numpy(),
        a_base[cell_names].obs[DOSE_KEY].to_numpy(),
        rtol=0,
        atol=1e-12,
    )


def test_single_type_quantile_calibration_ignores_other_droplets():
    """_dose_quantile_from_chi, estimate_dose, and estimate_dose_mixture ignore 'other' droplets."""
    rng = np.random.default_rng(23)
    base = _make_multitype_adata(
        n_types=1, n_per_type=40, n_empty=80, n_genes=60, seed=23, ambient_range=(50, 90)
    )
    high_other = rng.poisson(lam=8.0, size=(80, base.n_vars)).astype(np.float32)
    with_other = _append_other_droplets(base, high_other, "high")

    for fn in (
        lambda a: _dose_quantile_from_chi(a, droplet_key=DROPLET_KEY, sample_key=None),
        lambda a: estimate_dose(a, type_key="cell_type", droplet_key=DROPLET_KEY, sample_key=None),
        lambda a: estimate_dose_mixture(
            a, type_key="cell_type", droplet_key=DROPLET_KEY, sample_key=None
        ),
    ):
        a1 = base.copy()
        a2 = with_other.copy()
        estimate_chi(a1, sample_key=None)
        estimate_chi(a2, sample_key=None)
        d1 = fn(a1)
        d2 = fn(a2)
        n_base = base.n_obs
        np.testing.assert_allclose(d2[:n_base], d1, rtol=0, atol=1e-12)


def test_invariance_x_vs_layer_including_level_risk():
    """Counts in X vs layers['counts'] must yield identical outputs and level_risk flags."""
    base = _make_multitype_adata(n_types=5, n_per_type=65, n_empty=120, n_genes=120, seed=31)
    a_x = base.copy()
    a_layer = base.copy()
    a_layer.layers["counts"] = base.X.copy()
    # Non-integer transformed matrix in X to ensure layer='counts' is used everywhere.
    a_layer.X = sparse.csr_matrix(np.log1p(base.X.toarray()).astype(np.float32))

    denoise(a_x, type_key="cell_type", sample_key=None)
    denoise(a_layer, type_key="cell_type", sample_key=None, layer="counts")

    np.testing.assert_array_equal(
        a_x.layers["ambidose_denoised"].toarray(),
        a_layer.layers["ambidose_denoised"].toarray(),
    )
    np.testing.assert_array_equal(
        a_x.obs["ambidose_rho_trust"].astype(str).to_numpy(),
        a_layer.obs["ambidose_rho_trust"].astype(str).to_numpy(),
    )
    assert a_x.uns["ambidose"]["trust"]["counts"] == a_layer.uns["ambidose"]["trust"]["counts"]
    assert (
        a_x.uns["ambidose"]["trust"]["level_check"]
        == a_layer.uns["ambidose"]["trust"]["level_check"]
    )


@pytest.mark.parametrize("use_type_key", [True, False])
def test_invariance_to_cell_order_permutation(use_type_key):
    """Shuffling droplet row order must produce identical corrected counts and doses."""
    rng = np.random.default_rng(43)
    base = _make_multitype_adata(n_types=3, n_per_type=40, n_empty=80, n_genes=90, seed=43)
    perm = rng.permutation(base.n_obs)
    inv = np.argsort(perm)

    a1 = base.copy()
    a2 = base[perm].copy()
    tk = "cell_type" if use_type_key else None
    denoise(a1, type_key=tk, sample_key=None)
    denoise(a2, type_key=tk, sample_key=None)

    np.testing.assert_array_equal(a1.X.toarray(), a2.X.toarray()[inv])
    np.testing.assert_allclose(
        a1.obs[DOSE_KEY].to_numpy(),
        a2.obs[DOSE_KEY].to_numpy()[inv],
        rtol=0,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        a1.obs[RHO_KEY].to_numpy(),
        a2.obs[RHO_KEY].to_numpy()[inv],
        rtol=0,
        atol=1e-10,
    )


def test_available_ram_bytes_handles_missing_resource_module(monkeypatch):
    """Simulates Windows where stdlib 'resource' is unavailable."""
    monkeypatch.setitem(sys.modules, "resource", None)
    avail = _available_ram_bytes()
    assert avail is None or (isinstance(avail, int) and avail >= 0)


def test_whitelist_with_max_cells_raises():
    """Passing max_cells alongside direct cell_barcodes must raise, not silently ignore."""
    base = _make_multitype_adata(n_types=2, n_per_type=30, n_empty=60, n_genes=60, seed=53)
    whitelist = base.obs_names[base.obs[DROPLET_KEY] == "cell"].tolist()
    del base.obs[DROPLET_KEY]

    with pytest.raises(ValueError, match="max_cells is not used"):
        denoise(base, cell_barcodes=whitelist, max_cells=10, type_key="cell_type", sample_key=None)


def test_failed_denoise_rolls_back_droplet_labels(monkeypatch):
    """If denoise() fails mid-run, both added and overwritten obs columns are restored."""
    base = _make_multitype_adata(n_types=2, n_per_type=30, n_empty=60, n_genes=60, seed=61)
    whitelist = base.obs_names[base.obs[DROPLET_KEY] == "cell"].tolist()
    del base.obs[DROPLET_KEY]
    base.obs["n_umi"] = -1.0

    import ambidose._denoise as denoise_mod

    def boom(*args, **kwargs):
        raise RuntimeError("injected mid-run failure")

    # Fail after estimate_dose_adaptive (which overwrites obs['n_umi']).
    monkeypatch.setattr(denoise_mod, "subtract", boom)
    with pytest.raises(RuntimeError, match="injected mid-run failure"):
        denoise(base, cell_barcodes=whitelist, type_key="cell_type", sample_key=None)

    assert DROPLET_KEY not in base.obs.columns
    assert CHI_KEY not in base.var.columns
    assert "ambidose" not in base.uns
    np.testing.assert_array_equal(base.obs["n_umi"].to_numpy(), np.full(base.n_obs, -1.0))

    # Restore subtract and verify rerun succeeds cleanly on the same object.
    monkeypatch.undo()
    denoise(base, cell_barcodes=whitelist, type_key="cell_type", sample_key=None)
    assert base.uns["ambidose"]["completed"] is True


def test_invariance_to_cell_order_permutation_large_scale():
    """6 types x 2000 genes with high ambient must have zero element diffs after row shuffle."""
    rng = np.random.default_rng(83)
    base = _make_multitype_adata(
        n_types=6,
        n_per_type=60,
        n_empty=150,
        n_genes=2000,
        seed=83,
        ambient_range=(200, 300),
        empty_range=(40, 60),
    )
    perm = rng.permutation(base.n_obs)
    inv = np.argsort(perm)

    a1 = base.copy()
    a2 = base[perm].copy()
    denoise(a1, type_key="cell_type", sample_key=None)
    denoise(a2, type_key="cell_type", sample_key=None)

    np.testing.assert_array_equal(a1.X.toarray(), a2.X.toarray()[inv])
    np.testing.assert_allclose(
        a1.obs[DOSE_KEY].to_numpy(),
        a2.obs[DOSE_KEY].to_numpy()[inv],
        rtol=0,
        atol=1e-10,
    )


def test_cli_root_and_manifest_max_cells_with_and_without_chi(tmp_path):
    """--root/--manifest with --max-cells requires --cell-calling chi, and works when chi is set."""
    has_nullable_setting = hasattr(ad.settings, "allow_write_nullable_strings")
    prev_nullable = ad.settings.allow_write_nullable_strings if has_nullable_setting else None
    if has_nullable_setting:
        ad.settings.allow_write_nullable_strings = True
    try:
        # Without --cell-calling chi, --max-cells must fail early before reading data.
        with pytest.raises(SystemExit, match="--max-cells with --root requires --cell-calling chi"):
            cli_main(
                [
                    "denoise",
                    "--root",
                    str(tmp_path / "nonexistent"),
                    "--max-cells",
                    "20",
                    "--output",
                    str(tmp_path / "out.h5ad"),
                ]
            )
        with pytest.raises(
            SystemExit, match="--max-cells with --manifest requires --cell-calling chi"
        ):
            cli_main(
                [
                    "denoise",
                    "--manifest",
                    str(tmp_path / "nonexistent.tsv"),
                    "--max-cells",
                    "20",
                    "--output",
                    str(tmp_path / "out.h5ad"),
                ]
            )

        # With --cell-calling chi, --root --max-cells N must succeed.
        root = tmp_path / "samples"
        for name, seed in (("s1", 91), ("s2", 92)):
            sample_dir = root / name / "outs"
            raw_dir = sample_dir / "raw_feature_bc_matrix"
            filt_dir = sample_dir / "filtered_feature_bc_matrix"
            a = _make_multitype_adata(
                n_types=2,
                n_per_type=20,
                n_empty=40,
                n_genes=60,
                seed=seed,
                ambient_range=(30, 60),
            )
            write_10x_mtx(a, raw_dir)
            write_10x_mtx(a[a.obs[DROPLET_KEY] == "cell"].copy(), filt_dir)

        out_path = tmp_path / "root_chi_max.h5ad"
        rc = cli_main(
            [
                "denoise",
                "--root",
                str(root),
                "--cell-calling",
                "chi",
                "--max-cells",
                "25",
                "--empty-umi-max",
                "100",
                "--output",
                str(out_path),
            ]
        )
        assert rc == 0
        assert out_path.exists()
        out = ad.read_h5ad(out_path)
        assert bool(out.uns["ambidose"]["completed"]) is True
        for s in ("s1", "s2"):
            n_cells_s = int(
                ((out.obs["sample"].astype(str) == s) & (out.obs[DROPLET_KEY] == "cell")).sum()
            )
            assert 1 <= n_cells_s <= 25
    finally:
        if has_nullable_setting:
            ad.settings.allow_write_nullable_strings = prev_nullable


def test_scfair_missing_emits_warning(monkeypatch):
    """Falling back to fixed resolution 0.35 without scfair must emit a UserWarning."""
    base = _make_multitype_adata(n_types=2, n_per_type=35, n_empty=40, n_genes=60, seed=71)
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name == "scfair":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    with pytest.warns(UserWarning, match="scfair.*0\\.35"):
        res = _resolve_coarse_resolution(base, droplet_key=DROPLET_KEY, cell_label="cell")
    assert res == pytest.approx(0.35)
