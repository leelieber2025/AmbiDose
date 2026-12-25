# `uns['ambidose']`

`denoise()` writes this dictionary on the AnnData it returns. Older fields stay. The ones below say where χ came from and which subtraction path ran.

| Field | Written by | Meaning |
|---|---|---|
| `version`, `params` | `denoise` | Package version (`__version__`) and full resolved parameter dictionary used for the run. |
| `chi_provenance` | `estimate_chi` | `sample_key`, `layer`, `droplet_key`, `empty_label` used to build χ. |
| `chi_sample_keys` | `estimate_chi` | Present only when multi-sample names contain `/`; maps HDF5-safe column keys in `uns['ambidose_chi']` (`genes × samples`) back to original sample names. |
| `empty_umi[<sample>]` | `estimate_chi`, refreshed by `subtract` | Per library: `lam_e` (mean empty UMI), `knee_umi` (empty-cloud barcode-rank knee), `n_empty`, `total_umi`, `phi`. |
| `n_empty_consistent_skip_cells` | `subtract` | Cells whose type matched empty droplets. Extra-clear is off and rank-1 is capped at empty U-gene soup. |
| `background_matched_group_identity`, `background_matched_genes` | `subtract` | Present only when `n_empty_consistent_skip_cells > 0`. Per `(sample, type)` group that hit the empty-consistent skip, the top unowned genes by mean UMI/cell left uncorrected, with per-group detection fraction. Diagnostic only, rendered in the QC report; does not change correction. |
| `n_low_soup_full_chi_cells` | `subtract` | Cells that were not empty-consistent, but soup per cell was still within 3× the empty-cloud knee. Rank-1 is a full χ take (`protect_scale=0`). |
| `n_tiny_protected_cells` | `subtract` | Cells in groups smaller than the minimum type size. Extra-clear is skipped. |
| `removal` | `subtract` | How much of the stored dose was actually removed, including execution-ratio percentiles. |
| `dose` | `estimate_dose_adaptive` | Which dose estimator ran, per-sample `lam_e`, `q`, `rho_median`, and `level_risk_guardrail` (`enabled`, `cap_multiplier`, `n_clamped_groups`, `clamped_groups`, `unverified`, `unverified_samples`, `unverified_small_types`). |
| `trust` | `denoise` | Per-cell trust counts (including `level_capped` and `chi_low_evidence`), `sample_dose_unspent`, `level_check`, and overall `verdict` (`PASS`/`WARN`/`FAIL`) with `verdict_reasons` and `verdict_next_steps`. |
| `gex_only_applied`, `n_non_gex_excluded` | `denoise` | Present when non-`Gene Expression` features (e.g. ADT) were excluded from ambient estimation and preserved untouched. |
| `input_warnings` | `denoise` | Present when input checks emitted warnings (e.g. suspected merged GEM libraries without `sample_key`, or unverified `raw=` counts). |
| `cell_calling` | `denoise` | Method and how many barcodes were called, when AmbiDose called cells itself. |
| `postprocess_completed` | `denoise` | Summary and trust columns were written. |

If `n_low_soup_full_chi_cells` is 0, the library did not enter the low-soup full-χ path. A cells-only matrix uses `knee_umi` stored for that same sample at `estimate_chi` time. A missing sample record turns the empty-consistent cap and the knee gate off. Another sample's `empty_umi` record is not used.

Log lines go to the `ambidose` logger (stderr). Command output that is the result of the CLI (JSON, file paths, χ tables) stays on stdout.
