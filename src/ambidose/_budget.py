"""Continuous and integer ambient-removal budget allocation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from ._shared import MIN_TYPE_CELLS

# Blend of pooled take vs take × max(Pearson(y/n, ρ), 0). 0 = pooled.
ENRICH_STRENGTH = 0.1
# At this take/capacity, rank-1 stays type-pooled; below it, per cell.
SAT_FRAC = 1.0
# Leftover cannot land above the ρ=1 ceiling (r_t > 1).
REALLOC_RT_MAX = 1.0
# Extra-clear uses the full χ mass of U genes.
SOUP_ONLY_CHI_MASS = 1.0
# Gate ceiling/collision protection on a cross-type r_t comparison.
CEILING_CROSS_TYPE_GATE = True
# Default conservative native-gene protection strength on non-U expected-share subtraction.
NATIVE_PROTECTION_DEFAULT = 0.05
# Protection strength on lineage-enriched owned markers (dominant or subtype-enriched, non-ubiquitous).
OWNED_PROTECTION_STRENGTH = 0.85


def _high_chi_u_mask(
    is_u: np.ndarray, chi: np.ndarray, mass: float = SOUP_ONLY_CHI_MASS
) -> np.ndarray:
    """U genes inside the smallest χ-prefix covering ``mass`` of total χ."""
    from ._ownership import _chi_mass_prefix_mask

    return np.asarray(is_u, dtype=bool) & _chi_mass_prefix_mask(chi, mass)


def _revoke_u_with_expressing_subset(
    x,
    idx: np.ndarray,
    library: np.ndarray,
    chi: np.ndarray,
    is_u: np.ndarray,
    *,
    min_cells: int = MIN_TYPE_CELLS,
    d_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Drop high-χ U when a subset of the type exceeds the type χ ceiling.

    Type-mean U gates miss a native minority merged into a larger type:
    the mean is diluted below n̄χ, soupOnly then wipes the minority.
    Compare to max(n̄χ, 2.0) (requiring >=3 UMIs per cell so single/double-UMI
    ambient counts on low-χ genes never trigger revocation). When per-cell
    ``d_idx`` is provided, exclude high-dose outlier cells (e.g. doublets
    with ρ_c > max(3·ρ_t, ρ_t + 0.10)) and require at least max(min_cells,
    1% of evaluated cells) hot cells so trace doublets in large clusters do
    not revoke true foreign markers from U.
    """
    is_u = np.asarray(is_u, dtype=bool).copy()
    idx = np.asarray(idx, dtype=np.int64)
    genes = np.flatnonzero(_high_chi_u_mask(is_u, chi))
    if genes.size == 0 or idx.size < min_cells:
        return is_u
    n = np.clip(np.asarray(library, dtype=np.float64)[idx], 1e-12, None)
    eval_idx = idx
    eval_n = n
    if d_idx is not None and idx.size >= min_cells:
        rho_c = np.clip(np.asarray(d_idx, dtype=np.float64), 0.0, None) / n
        rho_t = float(np.median(rho_c))
        keep = rho_c <= max(3.0 * rho_t, rho_t + 0.10)
        if int(keep.sum()) >= int(min_cells):
            eval_idx = idx[keep]
            eval_n = n[keep]
    block = x[eval_idx][:, genes]
    thresh = np.maximum(float(eval_n.mean()) * np.asarray(chi, dtype=np.float64)[genes], 2.0)
    if sparse.issparse(block):
        b = block.tocsr()
        hot = b.data > thresh[b.indices]
        n_hot = np.bincount(b.indices[hot], minlength=genes.size)
    else:
        y = np.asarray(block, dtype=np.float64)
        n_hot = np.count_nonzero(y > thresh[None, :], axis=0)
    min_hot = max(int(min_cells), int(0.03 * eval_idx.size))
    is_u[genes[n_hot >= min_hot]] = False
    return is_u


def _cap_take_to_remaining(
    take: np.ndarray,
    remaining: np.ndarray,
    chi: np.ndarray | None = None,
) -> np.ndarray:
    """Cap a type-pooled U-gene take to remaining per-cell dose.

    When ``chi`` is provided and ``take.sum() > remaining.sum()``, allocate
    budget greedily in descending ``chi`` order so dominant foreign ambient
    markers are cleared completely before marginal low-χ tail genes, rather
    than proportionally shrinking every foreign marker and leaving residuals.
    """
    take = np.asarray(take, dtype=np.float64).copy()
    cap = float(np.clip(np.asarray(remaining, dtype=np.float64), 0.0, None).sum())
    tgt = float(take.sum())
    if cap <= 0.0 or tgt <= 0.0:
        take[:] = 0.0
        return take
    if tgt <= cap:
        return take
    if chi is None:
        take *= cap / tgt
        return take
    chi_v = np.asarray(chi, dtype=np.float64)
    pos = np.flatnonzero(take > 0.0)
    # Deterministic descending chi order (tie-break by gene index).
    order = pos[np.lexsort((pos, -chi_v[pos]))]
    out = np.zeros_like(take)
    left = cap
    for g in order:
        if left <= 0.0:
            break
        v = float(take[g])
        if v <= left:
            out[g] = v
            left -= v
        else:
            out[g] = left
            left = 0.0
            break
    return out


def _dose_enrichment_scales(
    x, idx, take: np.ndarray, dose: np.ndarray, library: np.ndarray
) -> np.ndarray:
    """Per-gene scale in [0, 1] = max(Pearson(y/n, ρ), 0) within a type."""
    scales = np.ones(take.shape[0], dtype=np.float64)
    genes = np.flatnonzero(take > 1e-12)
    if genes.size == 0 or idx.size < 3:
        return scales
    n = np.clip(np.asarray(library, dtype=np.float64)[idx], 1e-12, None)
    rho = np.asarray(dose, dtype=np.float64)[idx] / n
    rho_c = rho - rho.mean()
    var_rho = float(np.dot(rho_c, rho_c))
    if var_rho <= 0:
        return scales
    block = x[idx][:, genes].tocsr()
    inv_n = 1.0 / n
    rate = block.multiply(inv_n[:, np.newaxis])
    mean_rate = np.asarray(rate.mean(axis=0)).ravel()
    cov = np.asarray(rate.T.dot(rho_c)).ravel()
    sum_sq = np.asarray(rate.multiply(rate).sum(axis=0)).ravel()
    var_rate = np.maximum(sum_sq - idx.size * mean_rate**2, 0.0)
    corr = np.zeros(genes.size, dtype=np.float64)
    ok = var_rate > 1e-12 * np.maximum(sum_sq, 1.0)
    corr[ok] = cov[ok] / np.sqrt(var_rate[ok] * var_rho)
    scales[genes] = np.clip(corr, 0.0, 1.0)
    return scales


def _preserve_take_sum(
    take: np.ndarray, mass: float, observed: np.ndarray | None = None
) -> np.ndarray:
    """Scale ``take`` so its sum is ``mass``, optionally clipped to observed."""
    take = np.asarray(take, dtype=np.float64).copy()
    mass = float(mass)
    if mass <= 0:
        take[:] = 0.0
        return take
    tgt = float(take.sum())
    if tgt <= 0:
        return take
    take *= mass / tgt
    if observed is not None:
        take = np.minimum(take, np.asarray(observed, dtype=np.float64))
        tgt = float(take.sum())
        if tgt > mass:
            take *= mass / tgt
    return take


def _apply_dose_enrichment(
    x,
    idx,
    take: np.ndarray,
    dose: np.ndarray,
    library: np.ndarray,
    *,
    strength: float = ENRICH_STRENGTH,
    renormalize: bool = False,
    observed: np.ndarray | None = None,
) -> np.ndarray:
    """Reweight unowned pooled take when counts do not track per-cell dose.

    Default shrinks the type take. ``renormalize`` keeps the original sum
    (responsibility is allocation, not a smaller budget).
    """
    take = np.asarray(take, dtype=np.float64)
    if strength <= 0:
        return take.copy()
    mass = float(take.sum())
    scales = _dose_enrichment_scales(x, idx, take, dose, library)
    out = (1.0 - strength) * take + strength * take * scales
    if renormalize:
        return _preserve_take_sum(out, mass, observed)
    return out


def _alloc_budget(tgt: float, room: np.ndarray, ws: np.ndarray) -> np.ndarray:
    """Spend ``tgt`` on buckets with capacity ``room``, weights ``ws``.

    If some genes saturate, leftover goes to genes that still have room.
    Callers must zero weights on protected genes.
    """
    n = int(room.size)
    out = np.zeros(n, dtype=np.float64)
    if tgt <= 0 or n == 0:
        return out
    room = np.clip(np.asarray(room, dtype=np.float64), 0.0, None)
    ws = np.clip(np.asarray(ws, dtype=np.float64), 0.0, None)
    ws = np.where(room > 0, ws, 0.0)
    s = float(ws.sum())
    if s <= 0:
        return out
    ws = ws / s
    want = tgt * ws
    if np.all(want <= room + 1e-12):
        return np.minimum(want, room)
    o = np.argsort(np.divide(room, ws, out=np.full(n, np.inf), where=ws > 0))
    w = ws[o]
    y = room[o]
    cy = np.concatenate([[0.0], np.cumsum(y[:-1])])
    # Reverse cumsum for the tail. ``1 - cumsum(w[:i])`` can round a tiny
    # last weight to 0 and admit one extra saturated bucket.
    tail_w = np.cumsum(w[::-1])[::-1]
    k = np.full(n, np.inf, dtype=np.float64)
    nz = w > 0
    k[nz] = y[nz] / w[nz] * tail_w[nz] + cy[nz]
    sat = k <= tgt
    resid = tgt - float(y[sat].sum())
    w_left = float(w[~sat].sum())
    extra = np.zeros(n, dtype=np.float64)
    extra[sat] = y[sat]
    if resid > 0 and w_left > 0:
        extra[~sat] = resid * (w[~sat] / w_left)
    out[o] = extra
    return np.minimum(out, room)


def _soup_first_chi(
    chi: np.ndarray,
    native_confidence: np.ndarray,
    is_u: np.ndarray,
) -> np.ndarray:
    """Renormalize χ toward unexpressed and low-confidence genes.

    Used only when the low-soup band already turned protection off. High
    native confidence would otherwise absorb the rank-1 budget on genes the
    type expresses, leaving exclusive soup on the χ tail.
    """
    chi = np.asarray(chi, dtype=np.float64)
    conf = np.clip(np.asarray(native_confidence, dtype=np.float64), 0.0, 1.0)
    weight = np.where(np.asarray(is_u, dtype=bool), 1.0, 1.0 - conf)
    tilted = chi * weight
    total = float(tilted.sum())
    if total <= 0.0:
        return chi
    return tilted / total


def _confidence_weighted_take(
    observed: np.ndarray,
    chi: np.ndarray,
    dose: float,
    native_confidence: np.ndarray,
    is_u: np.ndarray | None = None,
    *,
    protect_scale: float = 1.0,
) -> np.ndarray:
    """Rank-1 take scaled by native confidence; optional soupOnly on U genes.

    ``dose`` is a χ-direction budget (typically the sum of per-cell ``d_c``
    in the type), not a per-gene allocation of per-cell ``d_c``.
    Confidence 0 takes ``dose·χ``. Confidence 1 takes
    ``(1 - 0.9·protect_scale)·dose·χ``. ``protect_scale=0`` is a full χ
    take (low soup vs empty). Unexpressed unowned genes (``is_u``) are
    extra-cleared to the observed count; that extra-clear is outside the
    rank-1 budget.
    """
    confidence = np.clip(native_confidence, 0.0, 1.0)
    scale = float(np.clip(protect_scale, 0.0, 1.0))
    protected_take = dose * chi * (1.0 - 0.9 * confidence * scale)
    take = np.minimum(observed, protected_take)
    if is_u is not None:
        take = np.where(is_u, observed, take)
    return take


def _realloc_unspent_rank1(
    take: np.ndarray,
    observed: np.ndarray,
    chi: np.ndarray,
    dose: float,
    is_p: np.ndarray,
    is_u: np.ndarray,
    r_t: np.ndarray | None = None,
    *,
    leftover_cap: float | None = None,
    rho_t: float | None = None,
) -> np.ndarray:
    """Spend leftover χ-budget on non-protected, non-U genes.

    ``leftover_cap`` bounds the total leftover (from unique-argmax
    ownership). Given ``r_t``, weight by 1/max(1, r_t) and skip r_t > 1.
    """
    leftover = max(0.0, float(dose) - float(np.sum(take)))
    if leftover_cap is not None:
        leftover = min(leftover, max(0.0, float(leftover_cap)))
    if leftover <= 0:
        return take
    blocked = is_p | is_u
    room = np.where(blocked, 0.0, np.maximum(observed - take, 0.0))
    weights = np.where(blocked, 0.0, chi)
    if r_t is not None:
        rt = np.asarray(r_t, dtype=np.float64)
        weights = weights / np.maximum(1.0, rt)
        weights = np.where(rt <= REALLOC_RT_MAX, weights, 0.0)
    return take + _alloc_budget(leftover, room, weights)


def _ambient_slope_support(x, idx, library, chi, dose):
    """Within-type evidence that gene abundance follows per-cell rho."""
    idx = np.asarray(idx, dtype=np.int64)
    n = np.asarray(library, dtype=np.float64)[idx]
    d = np.asarray(dose, dtype=np.float64)
    chi = np.asarray(chi, dtype=np.float64)
    if idx.size == 0 or float(n.sum()) <= 0:
        return np.zeros(chi.size, dtype=np.float64)
    rho = np.divide(d, n, out=np.zeros_like(d), where=n > 0)
    rho_bar = float(np.dot(n, rho) / n.sum())
    centered = rho - rho_bar
    denom = float(np.dot(n, centered * centered))
    if denom <= 0:
        return np.zeros(chi.size, dtype=np.float64)
    covariance = np.asarray(centered @ x[idx]).ravel().astype(np.float64)
    slope = covariance / denom
    return np.clip(np.divide(slope, chi, out=np.zeros_like(slope), where=chi > 0), 0.0, 1.0)


def _migrate_unspent_rank1(
    take,
    observed,
    chi,
    dose,
    is_p,
    is_u,
    r_t,
    *,
    leftover_cap=None,
    native_confidence=None,
    ambient_support=None,
):
    """Allocate legacy-sized leftover by evidence across all non-U genes.

    Protected and unprotected genes compete in one pool. Their weights use
    within-library chi and r_t; every target must remain at or below the
    physical rho=1 ambient ceiling. Protection never bypasses that evidence
    requirement. No fixed protected/unprotected split is used.
    """
    old = _realloc_unspent_rank1(
        take,
        observed,
        chi,
        dose,
        is_p,
        is_u,
        r_t,
        leftover_cap=leftover_cap,
    )
    budget = max(float(np.sum(old) - np.sum(take)), 0.0)
    rt = np.asarray(r_t, dtype=np.float64)
    evidence = np.ones_like(rt)
    if native_confidence is not None:
        confidence = np.clip(np.asarray(native_confidence, dtype=np.float64), 0.0, 1.0)
        evidence = np.where(is_p, 1.0 - confidence, evidence)
    if ambient_support is not None:
        support = np.clip(np.asarray(ambient_support, dtype=np.float64), 0.0, 1.0)
        evidence = evidence * support
    room = np.where(
        is_u,
        0.0,
        np.maximum(observed - take, 0.0) * evidence,
    )
    weights = np.where(
        is_u,
        0.0,
        np.asarray(chi, dtype=np.float64) * evidence / np.maximum(rt, 1.0),
    )
    weights = np.where(rt <= REALLOC_RT_MAX, weights, 0.0)
    return take + _alloc_budget(budget, room, weights)


def _analytic_anchor_cell_weights(x, idx, library, chi, anchor_mask, dose):
    """Blend dose and anchor ranks using Poisson noise-corrected reliability."""
    idx = np.asarray(idx, dtype=np.int64)
    anchors = np.asarray(anchor_mask, dtype=bool)
    local_dose = np.asarray(dose, dtype=np.float64)
    mass = float(np.asarray(chi, dtype=np.float64)[anchors].sum())
    dose_rank = pd.Series(local_dose).rank(pct=True, method="average").to_numpy()
    pos_dose = local_dose > 0
    if idx.size == 0 or mass <= 0:
        if pos_dose.any():
            dose_rank = np.where(pos_dose, dose_rank, 0.0)
        return dose_rank, {"reliability": 0.0, "anchor_weight": 0.0}
    n = np.asarray(library, dtype=np.float64)[idx]
    exposure = n * mass
    count = np.asarray(x[idx][:, anchors].sum(axis=1)).ravel().astype(np.float64)
    rate = np.divide(count, exposure, out=np.zeros_like(count), where=exposure > 0)
    sampling = np.divide(count, exposure**2, out=np.zeros_like(count), where=exposure > 0)
    observed_var = float(np.var(rate))
    noise_var = float(np.mean(sampling))
    signal_var = max(observed_var - noise_var, 0.0)
    reliability = signal_var / observed_var if observed_var > 0 else 0.0
    anchor_weight = reliability / (1.0 + reliability)
    anchor_rank = pd.Series(rate).rank(pct=True, method="average").to_numpy()
    weights = (1.0 - anchor_weight) * dose_rank + anchor_weight * anchor_rank
    if pos_dose.any():
        weights = np.where(pos_dose, weights, 0.0)
    return weights, {
        "observed_variance": observed_var,
        "sampling_variance": noise_var,
        "reliability": reliability,
        "anchor_weight": anchor_weight,
    }


def _subtract_row(y: np.ndarray, chi_g: np.ndarray, d: float) -> np.ndarray:
    """Rank-1 take. Used by the type-naive path and by research scripts."""
    return np.minimum(y, d * chi_g)


def _alloc_integer_budget(
    tgt: float, room: np.ndarray, ws: np.ndarray, *, tie_keys=None
) -> np.ndarray:
    """Spend the feasible half-up-rounded budget on positive-weight buckets."""
    room_i = np.rint(np.clip(room, 0.0, None)).astype(np.int64)
    weights = np.clip(np.asarray(ws, dtype=np.float64), 0.0, None)
    keys = (
        np.arange(room_i.size).astype(str) if tie_keys is None else np.asarray(tie_keys).astype(str)
    )
    if keys.shape != room_i.shape:
        raise ValueError("tie_keys must match room")
    if not pd.Index(keys).is_unique:
        raise ValueError("tie_keys must be unique after string conversion")
    return _alloc_integer_budget_validated(tgt, room_i, weights, keys)


def _alloc_integer_budget_validated(
    tgt: float,
    room_i: np.ndarray,
    weights: np.ndarray,
    keys: np.ndarray,
) -> np.ndarray:
    """Integer allocation after shape/type/key validation by the caller."""
    active = (room_i > 0) & (weights > 0)
    out = np.zeros(room_i.size, dtype=np.int64)
    if not active.any():
        return out
    target = min(
        int(np.floor(max(tgt, 0.0) + 0.5)),
        int(room_i[active].sum()),
    )
    continuous = _alloc_budget(float(target), room_i[active], weights[active])
    allocated = np.floor(continuous).astype(np.int64)
    remaining = target - int(allocated.sum())
    if remaining > 0:
        eligible = np.flatnonzero(allocated < room_i[active])
        fractions = continuous[eligible] - allocated[eligible]
        active_keys = keys[active]
        order = np.lexsort((active_keys[eligible], -fractions))
        allocated[eligible[order[:remaining]]] += 1
    out[np.flatnonzero(active)] = allocated
    if int(out.sum()) != target:
        raise RuntimeError("integer budget allocation failed to spend feasible target")
    return out


def _integerize_corrected(raw, corrected, *, gene_keys, dose=None):
    """Convert continuous removal to deterministic integer UMI removal per cell.

    Genes in one cell compete for a single integer budget. When ``dose`` is
    given, that budget is the continuous removal rounded half up, and it
    cannot exceed ``floor(d_c)``. No row is scaled back to ``d_c`` after the
    fact: scaling would return UMIs that extra-clear had already removed.
    """
    raw = raw.tocsr(copy=False)
    corrected = corrected.tocsr(copy=False)
    if not (
        np.array_equal(raw.indptr, corrected.indptr)
        and np.array_equal(raw.indices, corrected.indices)
    ):
        raise RuntimeError("corrected matrix lost raw CSR sparsity alignment")
    raw_int = np.rint(raw.data).astype(np.int64)
    continuous = np.clip(raw.data - corrected.data, 0.0, raw_int.astype(np.float64))
    removed = np.floor(continuous).astype(np.int64)
    fractions = continuous - removed
    gene_keys = np.asarray(gene_keys).astype(str)
    if gene_keys.shape != (raw.shape[1],):
        raise ValueError("gene_keys must have length n_vars")
    dose_v = None if dose is None else np.asarray(dose, dtype=np.float64).ravel()
    if dose_v is not None and dose_v.shape != (raw.shape[0],):
        raise ValueError("dose must have one value per cell")
    pos_idx = np.flatnonzero(continuous > 0)
    if pos_idx.size:
        changed_rows = np.unique(np.searchsorted(raw.indptr[1:], pos_idx, side="right"))
    else:
        changed_rows = np.array([], dtype=np.int64)
    for row in changed_rows:
        start, stop = int(raw.indptr[row]), int(raw.indptr[row + 1])
        if start == stop:
            continue
        target = int(np.floor(float(continuous[start:stop].sum()) + 0.5))
        if dose_v is not None and np.isfinite(dose_v[row]):
            target = min(target, int(np.floor(float(dose_v[row]) + 1e-9)))
        target = max(target, 0)
        floor_sum = int(removed[start:stop].sum())
        if floor_sum > target:
            room = raw_int[start:stop].astype(np.float64)
            weights = continuous[start:stop]
            keys = gene_keys[raw.indices[start:stop]]
            removed[start:stop] = _alloc_integer_budget(float(target), room, weights, tie_keys=keys)
            continue
        remaining = target - floor_sum
        if remaining <= 0:
            continue
        local = np.arange(start, stop)
        eligible = local[removed[start:stop] < raw_int[start:stop]]
        order = np.lexsort((gene_keys[raw.indices[eligible]], -fractions[eligible]))
        chosen = eligible[order[:remaining]]
        removed[chosen] += 1
    corrected.data = raw_int - removed
    corrected.eliminate_zeros()
    return corrected


def _selected_data_positions(x, rows: np.ndarray):
    """CSR map from selected matrix entries to their 1-based positions in ``x.data``."""
    rows = np.unique(np.asarray(rows, dtype=np.int64))
    counts = np.diff(x.indptr)[rows]
    total = int(counts.sum())
    row_counts = np.zeros(x.shape[0], dtype=np.int64)
    row_counts[rows] = counts
    indptr = np.concatenate([[0], np.cumsum(row_counts)])
    if total == 0:
        return sparse.csr_matrix(x.shape, dtype=np.int64)
    packed_offsets = np.repeat(np.cumsum(counts) - counts, counts)
    data_idx = np.repeat(x.indptr[rows], counts) + np.arange(total, dtype=np.int64) - packed_offsets
    return sparse.csr_matrix(
        (data_idx + 1, x.indices[data_idx], indptr),
        shape=x.shape,
        copy=False,
    )


def _pre_enrich_sat_mask(
    take: np.ndarray, observed: np.ndarray, sat_frac: float = SAT_FRAC
) -> np.ndarray:
    """Genes whose type-level take already meets ``sat_frac`` of observed capacity."""
    take = np.asarray(take, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    return (take > 1e-12) & (take / np.maximum(observed, 1e-12) >= sat_frac)


def _expand_unsat_cell_carry(
    x,
    idx: np.ndarray,
    take_g: np.ndarray,
    weights: np.ndarray,
    *,
    data_positions,
    gene_names: np.ndarray,
) -> None:
    """Spend unsaturated type take as per-cell budgets across remaining genes."""
    gidx = np.flatnonzero(take_g > 1e-12)
    if gidx.size == 0 or idx.size == 0:
        return
    w = np.clip(np.asarray(weights, dtype=np.float64), 0.0, None)
    w_sum = float(w.sum())
    if w_sum <= 0:
        return
    budget = w * (float(take_g[gidx].sum()) / w_sum)
    gene_w = take_g[gidx]
    names = np.asarray(gene_names).astype(str)[gidx]
    if not pd.Index(names).is_unique:
        raise ValueError("gene_names must be unique after string conversion")
    loc = data_positions[idx][:, gidx].tocsr()
    for i in range(idx.size):
        if budget[i] <= 1e-12:
            continue
        a, b = int(loc.indptr[i]), int(loc.indptr[i + 1])
        if a == b:
            continue
        data_idx = loc.data[a:b] - 1
        local_genes = loc.indices[a:b]
        room = np.rint(x.data[data_idx]).astype(np.int64)
        take_i = _alloc_integer_budget_validated(
            float(budget[i]),
            room,
            gene_w[local_genes],
            names[local_genes],
        )
        x.data[data_idx] = room - take_i


def _expand_take_to_cells(
    x,
    idx: np.ndarray,
    take_g: np.ndarray,
    weights: np.ndarray,
    *,
    data_positions=None,
    cell_keys=None,
    sat_mask=None,
    gene_names=None,
) -> None:
    """Write type-level take through sparse gene columns onto CSR data.

    ``sat_mask`` True genes stay on the type-level integer allocator.
    The rest of a positive take is spent inside each cell (unsaturated
    rank-1). ``sat_mask is None`` type-pools every gene.
    """
    take_g = np.asarray(take_g, dtype=np.float64)
    if sat_mask is not None:
        sat_mask = np.asarray(sat_mask, dtype=bool)
        if sat_mask.shape != take_g.shape:
            raise ValueError("sat_mask must match take_g")
        if gene_names is None:
            raise ValueError("gene_names required when sat_mask is set")
        take_sat = np.where(sat_mask, take_g, 0.0)
        take_unsat = np.where(~sat_mask, take_g, 0.0)
        _expand_take_to_cells(
            x, idx, take_sat, weights, data_positions=data_positions, cell_keys=cell_keys
        )
        idx = np.asarray(idx, dtype=np.int64)
        if data_positions is None:
            x.sort_indices()
            data_positions = sparse.csr_matrix(
                (np.arange(1, x.nnz + 1, dtype=np.int64), x.indices, x.indptr),
                shape=x.shape,
                copy=False,
            )
        _expand_unsat_cell_carry(
            x, idx, take_unsat, weights, data_positions=data_positions, gene_names=gene_names
        )
        return
    gidx = np.flatnonzero(take_g > 1e-12)
    if gidx.size == 0 or idx.size == 0:
        return
    idx = np.asarray(idx, dtype=np.int64)
    w = np.clip(np.asarray(weights, dtype=np.float64), 0.0, None)
    keys = (
        np.arange(idx.size).astype(str) if cell_keys is None else np.asarray(cell_keys).astype(str)
    )
    if keys.shape != (idx.size,):
        raise ValueError("cell_keys must match idx")
    if not pd.Index(keys).is_unique:
        raise ValueError("cell_keys must be unique after string conversion")
    if data_positions is None:
        x.sort_indices()
        data_positions = sparse.csr_matrix(
            (
                np.arange(1, x.nnz + 1, dtype=np.int64),
                x.indices,
                x.indptr,
            ),
            shape=x.shape,
            copy=False,
        )
    chunk_size = 3000
    for start in range(0, gidx.size, chunk_size):
        chunk = gidx[start : start + chunk_size]
        positions = data_positions[idx][:, chunk].tocsc()
        for j, gene in enumerate(chunk):
            a, b = int(positions.indptr[j]), int(positions.indptr[j + 1])
            if a == b:
                continue
            data_idx = positions.data[a:b] - 1
            values = x.data[data_idx]
            has_room = values > 0
            if not has_room.any():
                continue
            local_rows = positions.indices[a:b][has_room]
            room_i = np.rint(values[has_room]).astype(np.int64)
            local_weights = np.clip(w[local_rows], 0.0, None)
            take = _alloc_integer_budget_validated(
                float(take_g[gene]),
                room_i,
                local_weights,
                keys[local_rows],
            )
            x.data[data_idx[has_room]] = room_i - take


def _expected_share_nonu_subtract(
    x,
    idx: np.ndarray,
    d_idx: np.ndarray,
    rem_d: np.ndarray,
    n_idx: np.ndarray,
    chi: np.ndarray,
    is_u: np.ndarray,
    *,
    data_positions,
    cell_keys,
    protect_strength: float = NATIVE_PROTECTION_DEFAULT,
    native_confidence: np.ndarray | None = None,
    owned_protect_scale: float = 1.0,
    rank1_budget: float | None = None,
) -> None:
    """Subtract ambient from non-U genes by expected share with strict D_t*chi_g cap.

    For each cell c in type t and non-U gene g:
      - lam = d_eff_c * chi_g
      - mu_type = max(n_c - d_c, 0) * p_nat_g, where p_nat_g ~ max(Y_tg - D_t*chi_g, 0)
      - Unbiased within-type heterogeneity guard: if y_cg significantly exceeds
        mu_type + lam (subpopulation or continuous-program outlier), shift mu_eff
        upward to max(mu_type, y_cg - lam) so removal stays near ~lam.
      - Expected share: share = lam / (lam + mu_eff), scaled by
        (1 - protect_strength * mu_type / (lam + mu_type)).
      - Hard per-(type, gene) cap: integer total removal <= D_eff * chi_g,
        allocated deterministically across cells by cell_keys.
    """
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        return
    dk = np.clip(np.asarray(d_idx, dtype=np.float64), 0.0, None)
    rem = np.clip(np.asarray(rem_d, dtype=np.float64), 0.0, None)
    nk = np.clip(np.asarray(n_idx, dtype=np.float64), 0.0, None)
    chi = np.asarray(chi, dtype=np.float64)
    is_u = np.asarray(is_u, dtype=bool)
    D_t = float(dk.sum())
    if D_t <= 0.0 or float(rem.sum()) <= 0.0:
        return

    keys = (
        np.arange(idx.size).astype(str) if cell_keys is None else np.asarray(cell_keys).astype(str)
    )
    if keys.shape != (idx.size,):
        raise ValueError("cell_keys must match idx")
    if not pd.Index(keys).is_unique:
        raise ValueError("cell_keys must be unique after string conversion")

    sub_csr = x[idx]
    obs_t = np.asarray(sub_csr.sum(axis=0)).ravel().astype(np.float64)
    non_u_g = np.flatnonzero((~is_u) & (obs_t > 0.0) & (chi > 0.0))
    if non_u_g.size == 0:
        return

    # Effective per-cell non-U dose: bounded by remaining per-cell budget and rank1_budget.
    chi_nonu = float(chi[~is_u].sum())
    if chi_nonu <= 0.0:
        return
    cell_scale = np.minimum(1.0, np.divide(rem, np.maximum(dk * chi_nonu, 1e-12)))
    dk_eff = dk * cell_scale
    if rank1_budget is not None and np.isfinite(rank1_budget):
        d_eff_sum = float(dk_eff.sum())
        if d_eff_sum > float(rank1_budget) and d_eff_sum > 0.0:
            dk_eff = dk_eff * (max(float(rank1_budget), 0.0) / d_eff_sum)
    D_eff = float(dk_eff.sum())
    if D_eff <= 0.0:
        return

    exp_t = D_t * chi
    nat_tot = np.maximum(obs_t - exp_t, 0.0)
    nat_tot[is_u] = 0.0
    nat_sum = float(nat_tot.sum())
    p_nat = nat_tot / nat_sum if nat_sum > 0.0 else np.zeros_like(chi)
    n_nat = np.maximum(nk - dk, 0.0)
    p_str = float(np.clip(protect_strength, 0.0, 1.0))
    own_scale = float(np.clip(owned_protect_scale, 0.0, 1.0))
    conf_v = (
        np.clip(np.asarray(native_confidence, dtype=np.float64), 0.0, 1.0)
        if native_confidence is not None
        else None
    )

    if data_positions is None:
        x.sort_indices()
        data_positions = sparse.csr_matrix(
            (np.arange(1, x.nnz + 1, dtype=np.int64), x.indices, x.indptr),
            shape=x.shape,
            copy=False,
        )

    chunk_size = 3000
    for start in range(0, non_u_g.size, chunk_size):
        chunk = non_u_g[start : start + chunk_size]
        pos_csc = data_positions[idx][:, chunk].tocsc()
        for j, g in enumerate(chunk):
            a, b = int(pos_csc.indptr[j]), int(pos_csc.indptr[j + 1])
            if a == b:
                continue
            d_idx_col = pos_csc.data[a:b] - 1
            values = x.data[d_idx_col]
            has_room = values > 0.0
            if not has_room.any():
                continue
            d_idx_col = d_idx_col[has_room]
            loc_rows = pos_csc.indices[a:b][has_room]
            y_val = values[has_room]
            room_i = np.rint(y_val).astype(np.int64)

            lam_g = dk_eff[loc_rows] * chi[g]
            mu_type_g = n_nat[loc_rows] * p_nat[g]
            exp_tot_g = mu_type_g + lam_g
            outlier = y_val > (exp_tot_g + 2.5 * np.sqrt(np.maximum(exp_tot_g, 0.25)) + 0.5)
            mu_eff_g = np.where(outlier, np.maximum(mu_type_g, y_val - lam_g), mu_type_g)

            denom = lam_g + mu_eff_g
            share = np.divide(lam_g, denom, out=np.zeros_like(lam_g), where=denom > 0.0)
            take = y_val * share
            if conf_v is not None and own_scale > 0.0 and conf_v[g] > 0.0:
                take = take * (1.0 - OWNED_PROTECTION_STRENGTH * conf_v[g] * own_scale)
            elif p_str > 0.0:
                denom_t = lam_g + mu_type_g
                nat_frac = np.divide(
                    mu_type_g, denom_t, out=np.zeros_like(lam_g), where=denom_t > 0.0
                )
                take = take * (1.0 - p_str * nat_frac)

            tot_take = float(take.sum())
            if tot_take <= 1e-12:
                continue
            lim_g = D_eff * chi[g]
            tgt = min(tot_take, float(lim_g))
            if tgt < 0.5:
                continue
            col_take = _alloc_integer_budget_validated(
                tgt,
                room_i,
                take,
                keys[loc_rows],
            )
            x.data[d_idx_col] = room_i - col_take
