# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

## [0.6.6] - 2026-12-26

### Changed

- Added **lineage-owned marker protection** (`OWNED_PROTECTION_STRENGTH = 0.85`) in `_expected_share_nonu_subtract` for dominant-owner and multi-subtype co-owner genes (`prof >= 0.35 * max_p` and `prof >= 2.5 * median_other_p`, excluding ubiquitous genes), while keeping shared/ubiquitous genes at `native_protection = 0.05`. This prevents over-subtraction of endogenous lineage markers in dominant-lineage tissues (e.g. `GSE218853` `nuc2` PT loss `37.8% -> 6.8%`, `ERS 0.818 -> 0.931`) and multi-subcluster lineages (e.g. DRG neuron subtypes `Tubb3` retention `94.4% -> 98.8%`).
- Upgraded `_cap_take_to_remaining()` to allocate per-cell U-gene budget greedily in descending $\chi_g$ order when total U-gene take exceeds the remaining dose budget, ensuring top ambient markers are cleared completely rather than proportionally diluted.
- Added a **cell-size asymmetry rescue branch** to `strong_other` in `subtract()`: alongside the `12x` normalized-profile exclusive marker rule (`rt_ceil <= 0.85`), genes that are `>=4x` higher in normalized profile AND `>=20x` higher in raw mean UMI/cell in another type (with `rt_ceil <= 0.50`) are rescued into `is_u` so additive ambient UMI from large cells (e.g. 60k–90k UMI neurons) into small cells (e.g. 2k UMI glia) is cleared cleanly (DRG `Tubb3` off-target detection `33.4% -> 11.5%`, off-target UMI removal `86.9%`).
- Raised the expressing-subset U-revocation minimum fraction in `_revoke_u_with_expressing_subset()` from `max(20, 1%)` to `max(20, 3%)` so 1–2% heterotypic doublets do not revoke true foreign markers for an entire cluster.

## [0.6.5] - 2026-12-25

### Changed

- In `diagnose_dose_disagreement()`, select `mixture` directly on large `fixed_high` disagreement instead of blending via `mix / (1 - fixed + mix)`, which amplified fixed-estimator overestimation as `fixed -> 1` on few-type and tissue libraries (e.g. PBMC, kidney).
- Lowered `LEVEL_MIN_REFERENCES` in `cross_type_level_check()` from `4` (requiring $\ge 5$ types) to `2` (requiring $\ge 3$ types with $\ge 60$ cells) so 3-lineage libraries such as coarse-clustered PBMC (T/NK, B, myeloid) are covered by the cross-type level guardrail.
- Fixed false `FAIL` (`under_execution` / `sample_dose_unspent`) verdicts on clean/zero-ambient libraries where empty-consistent skipping intentionally caps removal, and hardened within-type subpopulation protection in `_expected_share_nonu_subtract` and `_revoke_u_with_expressing_subset` (using `max(n̄·χ_g, 2.0)`, excluding high-dose doublet outliers with $\rho_c > \max(3\rho_t, \rho_t + 0.10)$, and requiring at least $\max(20, 1\%)$ hot cells so trace doublets or single-UMI ambient noise on low-$\chi$ genes do not revoke true foreign markers).
- Tuned default `native_protection` from `0.35` to `0.05` (with half-up per-gene cap rounding and `15x` strong other-type exclusive marker rescue under the $\rho=1$ ambient ceiling $r_t \le 0.85$) to eliminate double-discounting under the accurate `0.6.5` mixture dose, improving foreign-marker clearing across real tissues and species mixtures while keeping native over-removal under `0.3%–1.7%`.

## [0.6.4] - 2026-12-25

### Changed

- Replaced non-U rank-1 leftover budget migration with U-first conservative expected-share subtraction (`_expected_share_nonu_subtract`): unexpressed unowned genes (`is_u`, including strongly other-type-owned exclusive markers) are extra-cleared first within per-cell dose, and non-U genes are subtracted by expected ambient share with an unbiased within-type heterogeneity guard, conservative native protection (`native_protection=0.35` by default), and a strict per-(type, gene) $D_t \chi_g$ cap allocated deterministically in integer UMIs.
- Improved `cross_type_level_check` (`_level.py`) to select exclusive reference markers by cross-type expression gap and aggregate reference readings with the robust 25th percentile (`q25`) rather than the minimum, preventing single noisy clusters from collapsing readings while remaining resilient to closely related subtypes; tightened the default one-sided `level_risk_cap` from `1.5` to `1.1`.
- Added an independent QC check (`ubiquitous_over_removal`) in `uns['ambidose']['trust']` that compares removal on ubiquitous/shared genes against the independent cross-type ambient expectation rather than the model's own dose, and refined `WARN` thresholds so routine minor guardrail calibration (`<=1.5x`), small unverified clusters (`<=5%` of cells), and conservative native-protection execution ratios no longer cause false-alarm `WARN` verdicts.

## [0.6.3] - 2026-12-25

### Changed

- Lowered the default `level_risk` guardrail cap from `2.0x` to `1.5x` the cross-type reading based on `GSE218853` genotype validation (`level_risk_cap=1.5` by default; configurable via `level_risk_cap=` or CLI `--level-risk-cap`), with the trigger threshold and cap value unified to eliminate discontinuities.
- Added a dedicated `level_capped` trust label in `obs['ambidose_rho_trust']` (and `n_trust_level_capped` in `summarize()` / HTML reports) so cells capped by the guardrail are no longer marked `ok`.

### Fixed

- Added `1e-9` floating-point tolerance to `cross_type_level_check` (`level > ratio * reading * (1 + 1e-9)`) so capped types sitting at the exact cap boundary do not randomly re-trigger `level_risk` / `FAIL`.
- Small/rare types (`<60` cells) are now flagged in `unverified_small_types` only when their executed $\rho$ exceeds `level_risk_cap` times the peer median reading (avoiding false alarms on low $\rho$), and multiple unverified small types are summarized in a single verdict line while keeping full details in `uns`.

## [0.6.2] - 2026-12-25

### Changed

- **Behavior change vs 0.6.1 (when `level_risk` triggers):** Added a monotonic `level_risk` guardrail (`clamp_level_risk=True` by default; disable with `clamp_level_risk=False` or CLI `--no-clamp-level-risk`) that caps types whose executed $\rho$ exceeds `2x` the cross-type reading at `2x` that reading (continuous and order-preserving), logs a `WARNING`, and reports at least `WARN`. Libraries where `level_risk` triggers will therefore produce lower, less over-subtracted counts than `0.6.1`. Per-sample checks also flag unverified samples ($<5$ eligible types with $\ge 60$ cells) and unverified small/rare types ($<60$ cells).
- Added an overall `PASS` / `WARN` / `FAIL` QC verdict with reasons and next steps (`WARN` above 5% for severe/model cell flags and above 20% for `under_execution`) and explicit `sample_dose_unspent` explanations in logs and HTML reports.
- `denoise()` now records `uns['ambidose']['version']` and the full resolved parameter set in `uns['ambidose']['params']`.

### Fixed

- `denoise(adata, raw=...)` now spot-checks count consistency between `adata.X` (or `layers['counts']`/`layers['raw_counts']`/`layers['raw']` when `X` is `None` or normalized) and the raw pool, raising `ValueError` on integer count mismatch, giving an explicit hint when filtered ADT features are missing from a GEX-only raw pool, and recording an input warning (into the verdict) when counts cannot be verified.
- Backed-mode AnnData (`backed='r'`/`'r+'`) now fails fast with a clear `ValueError` advising `adata = adata.to_memory()`.
- Added empty-droplet total-UMI evidence checks and the `chi_low_evidence` trust flag so sparse empty-droplet pools warn instead of reporting `ok`.
- Added `WARNING` checks when `sample_key=None` on objects with multiple numeric barcode suffixes or multi-valued GEM/library columns (`batch`, `library`, `library_id`, `gem_group`, `lane`), including on the filtered object in `raw=` mode, with wording distinguishing separate GEMs from multiplexed donors in one GEM.
- `denoise(..., gex_only=True)` (default) and `mark_doublets()` now exclude non-`Gene Expression` features (e.g. `Antibody Capture`) from $\chi$, dose, subtraction, Scrublet scoring, and `summarize()` removal fractions while preserving non-GEX counts untouched and remapping `native_genes_by_type` indices back to the full matrix.
- CLI `denoise` now writes output data before generating the HTML report/summary JSON, validates output writability up front, writes files atomically with standard umask permissions (avoiding `0600`), and degrades report failures to warnings without losing denoised results.
- Multi-sample `uns['ambidose_chi']` is now stored as `genes x samples` (with HDF5-safe keys when sample names contain `/`, plus sanitized `contingency` columns in `_typing.py`), speeding up 36k-gene `.h5ad` I/O by >100x and preventing HDF5 path errors on `/` in gene or sample names.
- `inspect_input()` now shares raw-integer count and full-whitelist validation with `denoise()`, rejecting partial whitelist matches and normalized matrices.
- `get_logger()` preserves user-configured log levels and keeps propagation enabled without duplicate stderr output; added CLI `-q/--quiet` and `-v/--verbose` flags.
- Improved CLI error handling for corrupt `.h5` files and missing paths, added `.h5` sample discovery to `--root`, and added Cell Ranger `multi` recognition with single-GEM barcode-merging guidance.

## [0.6.1] - 2026-12-21

### Fixed

- `uns["ambidose"]["trust"]["level_check"]` is stored as a dict of dicts (`level_000000`, ...) instead of a list of dicts so `adata.write_h5ad()` succeeds when 5+ types with >=60 cells each are present.
- Empty-droplet masks in `_subtract.py`, `_dose.py`, and `_mixture.py` now select only droplets labeled `"empty"` (`_resolve_empty_mask`) rather than all non-cell droplets (`~is_cell`), preventing `"other"` and 0-UMI droplets from distorting subtraction and quantile calibration.
- `denoise()` computes `cross_type_level_check` (`level_risk`) on `layer="raw_counts"` instead of the already-denoised `adata.X`, matching `denoise(layer=...)`.
- `_available_ram_bytes()` catches `ImportError` when stdlib `resource` is unavailable (e.g. on Windows).
- `denoise()` raises a clear `ValueError` instead of silently ignoring `max_cells` when using a direct `cell_barcodes` whitelist (or `empty_umi_max` cutoff alone), while preserving pre-classified multi-sample `--root`/`--manifest` runs with `--cell-calling chi --max-cells`; the CLI rejects `--max-cells` on `--root`/`--manifest` without `--cell-calling chi` before reading data.
- `denoise()` snapshots and restores `obs`, `var`, `layers`, and `uns` if an exception occurs before core denoising completes, preventing partial state or overwritten columns (such as `obs["n_umi"]`) from blocking reruns.
- Canonicalized cell and type ordering and replaced sparse `.mean(axis=0)` with `.sum(axis=0) / n` across coarse Leiden typing (`_typing.py`, `baselines.py`), mixture subgroup splitting (`_mixture.py`), dose estimation (`_dose.py`), cross-type level check (`_level.py`), gene ownership (`_ownership.py`), and subtraction (`_subtract.py`) so results are invariant to row permutation.
- Emit a `UserWarning` when optional `scfair` is not installed and coarse typing falls back to fixed Leiden resolution `0.35`.

## [0.6.0] - 2026-12-01

### Fixed

- `_integerize_corrected` rounds near-integer float counts with `np.rint` instead of truncating, preventing negative corrected counts on float matrices within `atol=1e-6`.
- `_level._type_readings` restricts candidate markers to `chi > 0` genes so zero-`chi` expressed genes cannot hijack cross-type reference markers on shallow or targeted libraries.
- `_stable_count_order` casts UMI totals to `float64` before negation, fixing unsigned-integer wraparound that sorted 0-UMI empty droplets ahead of cells in `classify_droplets(..., expected_cells=...)`.
- `denoise(raw=...)` forwards `doublet_exclude_q`, aligns `uns['ambidose_chi']` columns to `out.var_names`, and preserves `EMPTY_TYPE` sentinel handling without converting it to `"<object object ...>"`.
- `doublet_exclude_q` now excludes high-doublet cells only from type-level means/variances while still estimating per-cell doses for those cells, and uses matched doublet-excluded indices consistently in `subtract()`.
- `sniff_input` and `find_filtered_barcodes` recognize standard Cell Ranger sample directories containing an `outs/` subdirectory; `read_10x_h5` uses `join="outer", fill_value=0` on multi-genome v2 filtered `.h5` files so single-species cells are preserved.
- CLI `--input <outs> --cell-calling diem|emptydrops` no longer collides with auto-detected filtered barcodes; multi-sample `--root` / `--manifest` with `--cell-calling chi` passes rejected barcodes as `other_barcodes` and explicitly rejects single-sample-only calling flags (`--expected-cells`, `diem`, `emptydrops`, `ordmag`, `force`).
- `mark_doublets` runs Scrublet per sample when `sample_key` is set and preserves `pd.NA` predictions; `pl.summary` / `write_report` handle all-NaN doublet scores and close figures safely; `pl.gene_change` plots called cells and rejects duplicated gene names.
- `_embed_coarse_hvg` falls back cleanly when optional `pynndescent` is missing or fewer than 3 HVGs are selected; `split_type_labels` and `merge_type_labels` preserve real missing values instead of converting them to `"nan"`/`"None"`.
- Fixed additional edge cases: `estimate_dose_mixture` on all-zero cells, `estimate_dose_adaptive` on zero-UMI cells, `_calibrate_ratio_quantile` with no positive empty ratios, `diagnose_dose_disagreement` mean calculation for `mixture_converged_fraction_disagreement`, `_dose_enrichment_scales` `[0, 1]` clipping and variance cancellation guard, integer squaring overflow in `_nb2_phi_from_empty` and `_type_sd`, `_atomic_obs_uns` view preservation, `inspect_input` generator/COO/0-obs handling, `_jsonable` serialization of `np.bool_`/`Path`/`set`, `read_cellbender_h5` vlen-bytes/v0.3 `droplet_latents/` support, `barnyard_kill_row` mean denominators, and `leakage_by_species` custom `droplet_key` reporting.

### Changed

- Eliminated large unguarded dense allocations in `_revoke_u_with_expressing_subset`, `_cross_type_anchor_mask`, `_mle_rho_on_genes`, and `_calibrate_ratio_quantile`, and replaced the `(M, chunk_size)` broadcast in `_mc_bin_pvals` with `np.searchsorted`.
- `cli.py` computes `summarize(adata)` once per run (passed to `write_report` and `write_summary_json`), and `io.py` lazily imports `scanpy` to speed up CLI startup.

## [0.5.15] - 2026-11-11

### Fixed

- `subtract()` uses only this sample's stored `empty_umi`. A missing record
  turns the empty-consistent rank-1 cap and the knee gate off. Another
  sample's `lam_e` / `knee_umi` is not reused.
- Rho-trust reads mixture gene counts only when `obs['ambidose_dose_rule']`
  is `mixture`. Blended cells keep the fixed estimator's evidence.

### Changed

- Cross-type structure protection compares adjusted \(R^2\) with the 99th
  percentile of a within-type permutation null. The anchor ratio stays 2.5.
  Dose estimation does not read this cutoff.
- `estimate_dose_adaptive` and `write_10x_mtx` are exported from the package
  root. Stepwise dose estimation should call `estimate_dose_adaptive`;
  `estimate_dose` remains the fixed estimator.
- `scfair` is optional (`ambidose[typing]`). Without it, label-free typing
  uses Leiden resolution 0.35.
- The unused `ambidose_type` constant is no longer exported. Automatic
  typing still writes `obs['ambidose_cluster']`.
- Checked-in `PKG-INFO` is no longer part of the source tree. Version stays
  in `src/ambidose/_version.py`.

## [0.5.13] - 2026-10-13

### Added

- A non-dominant type can be refit with one native profile per Leiden
  sub-group. The sub-group ρ replaces the whole-type ρ only when it lies
  closer to that type's cross-type reading. The largest type is never
  split. `obs['ambidose_mixture_split']` marks cells that used the
  sub-group fit.
- `obs['ambidose_rho_trust']` can be `level_risk` when a type's executed
  ρ is more than twice its cross-type reading. The flag does not change
  dose, ρ, or corrected counts. The per-type table is
  `uns['ambidose']['trust']['level_check']`.

### Changed

- When the fixed dose estimate exceeds the mixture estimate beyond
  Poisson error, executed ρ is `ρ_mix / (1 - ρ_fixed + ρ_mix)`. It lies
  between the two estimates. Mixture-higher disagreement and agreement
  are unchanged. The selection summary records `n_blended`.
- Within one sample, fixed-dose estimation scans each type's counts once
  and reuses that profile. Selecting the executed dose reuses
  `obs['n_umi']` from that scan.

### Fixed

- `eval_0p36_datasets.py --job kidney` and `--job fetal` keep
  `uns['ambidose']['empty_umi']` already stored on the phase-1 objects
  when the separate empty-mean cache file is absent.

## [0.5.12] - 2026-10-02

### Fixed

- Integer UMI rounding no longer lets one cell's total removal exceed
  `floor(d_c)`. Genes in that cell compete for the rounded continuous
  budget, capped by the dose. Rows are not scaled back onto `d_c`.
- Type means used for ownership are computed inside the current sample.
  The same type label in another sample does not enter the mean.
  `_type_means` documents that contract: other samples must be marked
  empty before the call.

### Added

- QC report and `summarize()` diagnostics gain a "genes left uncorrected as
  background-consistent" section: for `(sample, type)` groups where
  unowned-gene UMI mass matched the empty-droplet background (extra-clear
  skipped, `n_empty_consistent_skip_cells`), the top unowned genes by mean
  UMI/cell are listed with per-group detection fraction
  (`uns['ambidose']['background_matched_genes']` /
  `background_matched_group_identity`). Diagnostic only; correction
  behavior is unchanged. Intended for cross-checking against post-clustering
  marker inspection, not as an automatic trigger to rerun with different
  settings.

## [0.5.11] - 2026-09-21

### Changed

- Inside the low-soup band (soup per cell within 3× the empty-cloud knee),
  the rank-1 budget is spent on unexpressed and low-confidence genes
  instead of in proportion to χ. High-confidence genes no longer take the
  integer counts first.
- The empty-cloud knee is now stored on `uns['ambidose']['empty_umi']` as
  `knee_umi` when χ is estimated, instead of being recomputed on every
  `subtract()` call. Cells routed through the low-soup band are counted in
  `uns['ambidose']['n_low_soup_full_chi_cells']`.
- Progress messages (e.g. the tiny-group extra-clear notice) go through
  the `ambidose` logger instead of `print(..., file=sys.stderr)`.

### Fixed

- `get_logger()`'s handler now resolves `sys.stderr` at write time instead
  of binding to it once when the handler is first created. The package
  logger is a process-wide singleton, so the previous binding could
  outlive whatever `sys.stderr` was current at that first call —
  redirecting `sys.stderr` afterward (as test runners commonly do) would
  not reach it.

## [0.5.10] - 2026-09-20

### Changed

- When a type is not empty-consistent but soup per cell is still within
  3× the empty-cloud UMI knee (barcode-rank knee of empties below the
  cell/debris inflection), rank-1 uses a full χ take (`protect_scale=0`)
  and U genes share that take. Skip/cap at true empty-consistent groups
  is unchanged. The knee is stored on `uns['ambidose']['empty_umi']` as
  `knee_umi` when χ is estimated. Cells on that path are counted in
  `n_low_soup_full_chi_cells`. Progress messages use the `ambidose` logger.

### Fixed

- `_native_profile_orthogonal_to_chi` moved from `scripts/run_zero_ambient_control_pbmc.py`
  into `ambidose._dose`. The test covering it previously loaded that
  script from disk by path, which fails wherever `scripts/` is not
  present alongside `tests/` (it is intentionally excluded from the
  distributed package). The test now imports the function directly from
  `ambidose._dose`.

## [0.5.9] - 2026-09-20

### Changed

- Zero-ambient PBMC4k control (`scripts/run_zero_ambient_control_pbmc.py`)
  simulates cells from a native profile orthogonal to empty-droplet χ
  (`type_mean ≈ α χ + native`), not from the raw 10x type mean. Empties
  stay real. Pass `--no-orthogonalize` for the old design.

## [0.5.8] - 2026-09-20

### Changed

- Extra-clear and leftover realloc are skipped, and rank-1 is capped at
  empty U-gene soup, when a type's unexpressed-unowned mass matches empty
  droplets, estimated soup per cell is not above the empty mean, or
  unexpressed genes owned by *other* types match empty (no extra
  cross-type soup). That last check is the data feature that separates
  clean cells from barnyard off-species. Affected cells are counted in
  `uns["ambidose"]["n_empty_consistent_skip_cells"]`.

### Fixed

- SoupOnly extra-clear no longer splits unexpressed-unowned (U) genes into
  a "high-χ" and "low-χ" group before capping them at the remaining
  `d_c`. That split was left over from 0.5.6's change to cover the full χ
  mass (`SOUP_ONLY_CHI_MASS = 1.0`): every U gene with nonzero χ already
  fell in the "high" group, so only a gene with exactly zero χ (an edge
  case) ever reached the "low" group, where it additionally received a
  dose-correlation reweighting no other U gene gets. All U genes now go
  through the same single capping path. No change for any gene with
  nonzero χ.

## [0.5.7] - 2026-09-19

### Changed

- `denoise()` and the CLI now use a Cell Ranger filtered barcode list as
  cells as-is by default (explicit `--cell-barcodes`, auto-detected
  `filtered_*`, or a manifest/root library). Previously that list was
  refined against ambient χ by default. Pass `cell_calling='chi'`
  (`--cell-calling chi`) to trim it against soup instead;
  `cell_calling='off'` remains equivalent to the new default.
  `'diem'` / `'emptydrops'` / `expect_cells` are unchanged and only apply
  when no filtered list is available.
- Error messages for missing empty droplets, an unmatched barcode list,
  and dose/χ or subtract/dose provenance mismatches now state the problem
  and what to pass next, instead of a single terse sentence. Exact
  message text changed; code matching on the old wording should match on
  the new wording instead.

## [0.5.6] - 2026-09-18

Several dose, ownership, and soupOnly thresholds that were fixed constants
fitted on a small number of evaluation panels are now computed from each
sample's own data, or dropped where the fixed value added nothing beyond
an existing bound.

### Changed

- `estimate_dose_adaptive()` no longer rescales the selected ρ by a fixed
  piecewise curve `s(q)`. Executed dose is the selected estimator directly.
  Per-sample `q = median(ρ̂) n̄ / λ_e` is still recorded as a diagnostic.
- The adaptive dose estimator switches from the fixed to the mixture
  estimate when their disagreement exceeds the Poisson sampling error of
  the two estimates, instead of a fixed fold/gap threshold.
- SoupOnly extra-clear now covers the full χ mass of unexpressed-unowned
  (U) genes, not a fixed 80% prefix, and is capped by default at the
  remaining `d_c` after rank-1 with no soft allowance beyond it
  (`high_u_remaining_multiplier` default is now `1.0`, was `1.10`).
- SoupOnly extra-clear eligibility is now a per-gene test (is this type's
  mean compatible with that type's own ρ, under a Poisson sampling
  margin) instead of a single fixed cross-type ratio cutoff.
- Exclusive gene ownership is now decided by comparing each candidate's
  conservative mean (point estimate minus its sampling error) against the
  runner-up, instead of requiring a fixed fold-change margin. Housekeeping
  ties stay unowned.
- High-χ unique-argmax ownership uses the Lorenz-curve knee of the
  sample's own χ to decide single-winner eligibility, instead of a fixed
  χ-mass threshold.
- A merged fragment now inherits its meta-group's ownership only when it
  is the sole member of that group or its own mean still exceeds every
  other meta-group's mean, instead of a fixed minimum-share threshold.
- Several dose defaults are now derived from the sample instead of fixed:
  the χ prefix used for evidence genes is the sample's own Lorenz knee,
  the ratio floor is calibrated so empty droplets land at a median ρ̂ of
  about 1, and the unexpressed-gene mean floor is the sample's own
  Poisson-expected value rather than a fixed UMI count.
- Dose log-ρ shrinkage now uses each sample's own median evidence
  (valid-gene count or exposure) as the shrinkage weight, instead of a
  fixed constant.
- The opt-in `relax_hk_when_soup_like` test now uses a Poisson ceiling on
  leftover native mass versus the empty-droplet χ, run whenever expected
  soup on that gene is at least 1 UMI, instead of two fixed thresholds.

### Removed

- The global soupOnly ρ floor: extra-clear eligibility is already bounded
  by the remaining `d_c` and by the per-gene type-ρ-compatibility test
  above, so the separate floor was redundant.
- Unused `REALLOC_CAP_FOLD`, `_topk_owner_masks`, and `OWNER_TOP_K` (dead
  code, not reachable from the product path).

## [0.5.5] - 2026-09-17

### Changed

- High-χ soupOnly extra-clear (the χ-mass-prefix-0.8 unexpressed-unowned
  genes) is capped by default at 1.10× the remaining `d_c` after rank-1,
  instead of unbounded. Configurable via `subtract()`/`denoise()`'s new
  `cap_high_u_to_remaining` (default `True`) and `high_u_remaining_multiplier`
  (default `1.10`). Low-χ U is unchanged (already capped at remaining `d_c`).
- `estimate_dose_adaptive()` (the `denoise()` default dose path) shrinks
  per-cell dose toward the sample median using each cell's ambient exposure
  (library size × ambient χ mass on unexpressed-unowned genes) rather than
  the count of positive-evidence genes. New `evidence_mode` parameter on
  `estimate_dose()`, `estimate_dose_adaptive()`, `subtract()`, and
  `denoise()`; `estimate_dose()`'s own default is unchanged
  (`"positive_genes"`), `estimate_dose_adaptive()`'s default is now
  `"exposure"`.

### Fixed

- A sample with no cells carrying a valid selected dose (for example, every
  droplet fell back to empty after refinement) no longer passes NaN into the
  unlabeled-scale calculation; it now uses the neutral scale (1.0).
- `estimate_dose_adaptive()` now rolls back `obs`/`uns` on any exception,
  matching `estimate_dose()`'s existing atomicity.
- `subtract()` called on its own (not via `denoise()`) with the default
  `dose="ambidose_dose"` and no explicit `droplet_key` now reuses the
  droplet grouping recorded when that dose was estimated, instead of
  resolving it independently.
- Cells scored through the mixture-dose fallback path now report QC
  fallback status consistent with `ambidose_mixture_status`, instead of
  carrying over the typed-MLE path's fallback flag.

### Added

- `subtract()` warns when `type_key` is given together with
  `clip_negative=False`, since that combination silently ignores `type_key`
  and uses the untyped continuous χ-direction path.

### Documentation

- `simulate_barnyard()`'s docstring notes it is a compact workflow/edge-case
  fixture, not a calibrated performance benchmark.

## [0.5.3] - 2026-09-14

### Changed

- Leftover rank-1 budget is evaluated jointly across protected and unprotected non-soupOnly genes within each library and type. Targets above the physical r_t = 1 ambient ceiling remain ineligible.
- Within-type gene response to cell-specific rho now limits both the priority and capacity of leftover allocation. Protected targets also require this response and are scaled by one minus native confidence; unsupported residual budget remains unspent instead of being forced onto weak evidence. No fixed protected/unprotected split or cross-library calibration is used.
- Protected-gene takes are allocated to cells by a Poisson noise-corrected blend of dose rank and the within-type soupOnly-anchor rate, falling back to dose rank when the anchor has no resolved signal.

## [0.5.2] - 2026-09-12

### Changed

- After high-χ single-winner ownership, a type no longer owns a gene
  when its `r_t = mean/(n̄χ)` is at most 1, if some other type in the
  same sample has `r_t > 1`. Types that still look ambient-level on a
  gene do not inherit protection when a clear expressor is present.
- SoupOnly extra-clear is not applied to a gene in the type that is the
  exclusive `r_t` argmax (fold over the runner-up). A type that uniquely
  leads on a gene is not extra-cleared on that gene. Libraries with a
  single usable type are unchanged.
- Unused rank-1 budget is not reallocated onto genes already above the
  ρ=1 ambient ceiling (`r_t > 1`).
- `estimate_chi` records empty-droplet NB2 overdispersion φ on
  `uns["ambidose"]["empty_umi"]`. It is not used at subtraction.

## [0.5.1] - 2026-09-10


### Changed

- Product dose path is `estimate_dose_adaptive`. Executed ρ uses a
  sample-level unlabeled scale `s(q)`, `q = median(ρ̂) n̄ / λ_e` from
  empty-droplet mean UMI (replaces a global 0.704). The map shrinks at
  low q (floor 0.50) and expands at high q (cap 1.25). Shrink is blended
  out as median selected ρ̂ approaches 0 so clean libraries are not
  treated like fat-empty high-contamination runs. `estimate_chi` stores
  `λ_e` in `uns["ambidose"]["empty_umi"]`; missing empties raise.
- Default subtraction is dual-channel: rank-1 along χ under type
  budgets, plus soupOnly extra-clear of unexpressed unowned genes that
  may exceed `d_c`. Unsaturated rank-1 is spent inside cells; saturated
  gene columns stay type-level; protected genes are allocated by library
  size. High-χ U extra-clear uses an 80% χ-mass prefix. Pearson
  reweighting reallocates unowned rank-1 without shrinking the type
  budget.
- Ownership: gap-cascade with noise-aware folds; ambient-ceiling
  exceptions require cross-type specificity; high-χ U is revoked when a
  minority of cells in the type exceeds the type ceiling.
- `ambidose_rho_trust` is a run-state label, not a calibrated
  probability that a cell was correctly corrected. Count monotonicity
  (`0 ≤ corrected ≤ raw`) does not bound native-molecule loss.

## [0.3.3] - 2026-09-07

### Changed

- Ambient dose estimation for samples with more than one cell type now
  estimates each type's own contribution to the empty-droplet profile
  directly, instead of comparing it against a pooled profile of every
  other type. This removes spurious cross-type differences in estimated
  contamination, improves native signal retention, and improves
  specificity/precision on barnyard validation data with no loss of
  sensitivity.
- Gene-ownership decisions between cell types now account for sampling
  noise: a fold-change gap that only clears the ownership threshold by
  less than its own measurement uncertainty is no longer treated as a
  confident decision.
- High-χ genes (the smallest set of ambient genes covering 15% of the
  empty-droplet profile) use single-owner assignment; other genes keep
  shared ownership across related clusters. Prevents highly ambient genes
  such as hemoglobin from being co-owned by every fragment of a merged
  cluster.

### Fixed

- `denoise()`'s documentation still described the previous ambient
  dose-estimation method; updated to match the change above.

## [0.3.2] - 2026-09-04

### Changed

- Dominant-gene ownership now allows a marker gene to be shared by several
  related sub-population clusters ("gap cascade") instead of being awarded
  to a single global-argmax winner, better matching biology where markers
  are routinely shared across related sub-populations rather than owned
  exclusively by one.
- Leftover pooled-dose reallocation is now capped against what the
  previous single-winner ownership rule would have redistributed for the
  same type/gene, and down-weights genes whose observed level already
  exceeds the ambient ceiling. Both are defensive safeguards against
  over-correction on small or fragmented clusters; no change to must-win
  barnyard benchmarks.
- `write_10x_mtx()` and CLI `--output-format 10x-mtx` default to Cell Ranger
  v3 (`features.tsv.gz`). Pass `version=2` or `--mtx-version 2` for v2
  (`genes.tsv`). Input discovery prefers v3+ `raw_feature_bc_matrix` (and
  `.gz` barcodes) when both layouts are present.

## [0.3.1] - 2026-09-03

### Documentation

- Default Python call is `denoise(adata, raw=...)` after loading the filtered matrix.
- R tutorial leads with `reticulate`.
- Bioconda install, PyPI download badge, and Zenodo DOI `10.5281/zenodo.22278199`.

## [0.3.0] - 2026-09-02

First public release.

### Added

- `denoise()` as the product entry: empty-droplet χ, coarse Leiden types
  (scFair population-count routing at 0.08 / 0.2 / 0.35), frozen operational
  ρ, and type-aware subtraction to non-negative integer counts.
- Rank-1 leftover reallocation along χ onto genes that are neither
  native-protected nor soupOnly. soupOnly extra-clear of unowned unexpressed
  genes is unchanged.
- `denoise(adata, raw=...)` for a filtered cells-only AnnData plus the
  matching raw matrix. CLI with Cell Ranger `outs/`, `--root`, and
  `--manifest`; HTML report and 10x MTX export.
- Diagnostic plots (`ambidose.pl`) and QC report (`write_report`).
- Tutorials: Cell Ranger to denoised counts, reports on GSE147203, external
  cell whitelists, and using the Python API from R via `reticulate` or the CLI.

### Notes

- `rho` is an operational dose, not a calibrated contamination fraction.
  Inspect `obs["ambidose_rho_trust"]` and the QC report before treating it as
  a quantitative rate. Automatic Leiden groups are a coarse identity for
  subtraction, not cell-type names.
