# Method

## Scope

AmbiDose is a count-removal operator for droplet scRNA-seq. Empty droplets identify ambient composition; broad cell populations identify genes unlikely to contain native expression; cell depth converts a contamination fraction into an absolute UMI dose.

Cell calling is an input-preparation step rather than the inferential target. AmbiDose is not a batch integration model or a posterior generative denoiser.

## Ambient profile

For empty droplet $e$ in sample $s$,

$$y_e \sim \operatorname{Poisson}(n_e\chi_s), \qquad \sum_g \chi_{s,g}=1.$$

The implementation estimates $\chi_s$ by summing counts over that sample's empty droplets and normalizing the gene totals to a simplex. Profiles are never shared across samples.

## Per-cell dose

For cell $c$ in sample $s$,

$$y_c \approx \text{native}_c + d_c\chi_s, \qquad d_c=\rho_c n_c.$$

Here $n_c$ is the cell's observed library size and $\rho_c\in[0,1]$ an operational scale. $d_c$ is the $\chi$-direction rank-1 budget: the mass allocated along $\chi_s$. It is not a calibrated contamination rate and not a cap on the cell's total UMI removal.

For a broad type $t$, AmbiDose compares the observed type mean with the ambient-only ceiling $\bar n_t\chi_s$, including a Poisson noise margin. Genes consistent with ambient-only expression form the evidence pool. Genes that look native in every type — mean above that ceiling everywhere, or a MALAT1-like collision ($r_t>0.85$ and a large library fraction in every type) — are dropped. True soup sits at or below the ceiling in every type and is kept; a cross-type fold filter is not used, because rank-1 ambient is uniform by construction. The fixed estimator uses a Poisson maximum-likelihood estimate when sufficient type-specific evidence is available and otherwise uses a conservative quantile estimate over high-$\chi$ genes. Raw log-$\rho$ values are shrunk toward the within-sample median according to the number of observed evidence genes.

The standard `denoise()` workflow also fits a two-component native-plus-ambient mixture. Disagreement is the Poisson sampling error of the two estimates, not a fitted fold or gap constant. When the estimates agree, the fixed estimate is kept. When they disagree and the fixed estimate is higher, executed $\rho$ is $\rho_{\mathrm{mix}} / (1 - \rho_{\mathrm{fixed}} + \rho_{\mathrm{mix}})$, which lies between the two. When they disagree and the mixture estimate is higher, the mixture estimate is kept. Agreement is a robustness switch, not proof that the two estimators measure the same physical contamination rate. Executed $\rho_c$ is that selected value: a sample-level rescaling $s(q)$ fitted on prior evaluation panels was removed because it did not generalize. $q=\mathrm{median}(\hat\rho)\,\bar n/\lambda_e$, where $\lambda_e$ is the mean empty-droplet UMI, is still recorded per sample as a diagnostic. Cell ranking is unchanged. For a sample with only one usable cell type, it uses the untyped $\chi$ quantile floor instead of a two-component fit. `estimate_dose()` exposes the fixed estimator used within this workflow; calling it directly is not an alternative product path. Missing $\lambda_e$ (no empty droplets recorded by `estimate_chi`) raises.

## Type-aware subtraction

The elementary rank-one removal is

$$\tilde y_{c,g}=\max(y_{c,g}-d_c\chi_{s,g},0).$$

That identity is the rank-1 channel only. Default subtraction is U-first and type-constrained with a type budget $D_t=\sum_{c\in t}d_c$:

1. **Unexpressed unowned (U) genes first**: genes that are unexpressed and unowned in type $t$ (including exclusive markers expressed $\ge 12\times$ higher in another type under $r_t \le 0.85$, or $\ge 4\times$ higher in normalized profile and $\ge 20\times$ higher in raw mean UMI/cell under $r_t \le 0.50$ to handle extreme cell-size asymmetry, provided no expressing minority of at least $\max(20, 3\%)$ non-doublet cells exceeds $\max(\bar{n}_t\chi_g, 2)$) are extra-cleared first in descending $\chi_g$ priority, capped by default at each cell's dose $d_c$. Extra-clear is skipped for a type-sample group whose unexpressed-unowned UMI mass, or estimated per-cell soup ($\rho_c n_c$), is already consistent with the empty-droplet background under a Poisson margin (`uns['ambidose']['n_empty_consistent_skip_cells']`).
2. **Non-U genes by expected ambient share**: remaining per-cell budget is applied to non-U genes via empirical expected-share subtraction,
   $$\text{take}_{cg} = Y_{cg} \cdot \frac{\lambda_{cg}}{\lambda_{cg} + \mu^{\text{eff}}_{cg}} \cdot \left(1 - p_{tg} \cdot \frac{\mu^{\text{type}}_{cg}}{\lambda_{cg} + \mu^{\text{type}}_{cg}}\right),$$
   where $\lambda_{cg} = d^{\text{eff}}_c \chi_g$, $\mu^{\text{type}}_{cg} = \max(n_c - d_c, 0)\,\hat{p}_{tg}$ with $\hat{p}_{tg} \propto \max(Y_{tg} - D_t\chi_g, 0)$, and $p_{tg}$ applies strong lineage protection (`0.85`, scaled by native confidence) to dominant-owner and multi-subtype co-owner markers (`prof >= 0.35 * max_p` and `prof >= 2.5 * median_other_p`, non-ubiquitous) and mild `native_protection` (default `0.05`) to shared/ubiquitous genes (both set to `0` in the low-soup band within $3\times$ the empty-cloud knee). An unbiased within-type heterogeneity guard shifts $\mu^{\text{eff}}_{cg}$ upward when a cell's count $Y_{cg}$ significantly exceeds $\mu^{\text{type}}_{cg} + \lambda_{cg}$ (protecting subpopulation or continuous-program outliers). Unused budget is **not** migrated onto other genes, and total integer removal per `(type, gene)` is capped at $D^{\text{eff}}_t \chi_g$ via deterministic column-wise integer allocation. All paths remain bounded by observed counts and produce deterministic nonnegative integer output.

The default cross-type protection is applied only during subtraction. A candidate gene must first show cross-cell expression structure associated with latent programs derived from confident-owner genes. The adjusted-\(R^2\) cutoff is the 99th percentile of a within-type null: candidate counts are permuted across cells while those programs stay fixed. The gene must then exceed the cross-type anchor ratio (2.5 times the anchor \(\rho\)). This two-stage rule protects broadly distributed native signal without allowing a uniformly distributed contaminant to serve as its own evidence. Dose estimation does not read this cutoff. Set `cross_type_anchor=False` only to reproduce the reference ablation used in method comparisons.

The final matrix is rounded to nonnegative `int32` counts. Removal only acts on existing sparse entries, so it cannot introduce expression at a previously zero gene and cannot write a count above raw.

## Why broad types matter

A high-$\chi$ gene can be native in one lineage and ambient in another. A single global gene list cannot distinguish those cases. Broad types supply the minimum biological structure needed for that distinction; fine annotation is not the objective and is not produced by AmbiDose. Automatic typing is label-free Leiden within each library. It does not name cell types and does not call external annotators. Groups with fewer than `MIN_TYPE_CELLS=10` cells skip type-level extra-clear and use the conservative rank-1 protected path, so results can change discontinuously at that threshold; the QC label `type_structure_risk` marks these small groups. A higher Leiden resolution is not a more accurate correction: it makes gene ownership harder to establish and can increase over-removal of housekeeping-shaped genes. Pass `type_key` only for independently established broad labels.

## Known limitation

Genes with similar expression across all broad types, including many ribosomal, mitochondrial, and housekeeping genes, may lie near the $\rho=1$ ambient ceiling even when contamination is low. Genes whose mean exceeds that ceiling in every type, or that collide with it in every type ($r_t>0.85$ and a large library fraction), are removed from the fixed estimator's evidence pool. Genes that sit on the ceiling are kept: a low native rate in every type and a fully ambient gene produce the same counts, so the pool cannot drop them without also dropping true soup. At high true contamination the same estimator can *under*-estimate $\rho$ and subtract far less than the true ambient mass; on toys the mapping from true $\rho$ to $\hat\rho$ is not monotone. An iterative estimator corrected the low-$\rho$ bias in a synthetic calibration experiment but reduced performance on real benchmark datasets and is therefore not used by `denoise()`. Later diagnostics (uniform-gene $r$ bimodality, alternative evidence-pool ranking, two-component kick of high-$r$ genes) either failed to separate soup from housekeeping on tissue or under-estimated $\rho$ the same way the iterative estimator did.

`level_risk` in `ambidose_rho_trust` compares each type's executed $\rho$ with an independent cross-type reading: exclusive markers selected by cross-type expression gap in other reference types are, to first order, ambient in this type, and the $\chi$-mass weighted median of mean$/(\bar n\chi)$ over them reads its ambient level (robust 25th percentile `q25` across at least two reference types with $\ge 60$ cells, i.e. $\ge 3$ eligible types). When a type's executed level exceeds `level_risk_cap` (default `1.1`, configurable via `level_risk_cap=` or CLI `--level-risk-cap`; disable with `clamp_level_risk=False` or `--no-clamp-level-risk`) times that reading, the guardrail monotonically caps that type's executed $\rho$ at `level_risk_cap` times the reading (trigger threshold equals cap, continuous with zero jump), labels those cells `level_capped` in `obs["ambidose_rho_trust"]`, and emits a warning. Routine minor calibrations ($\le 1.5\times$) are recorded in `uns` without triggering `WARN`; material pre-cap overestimation ($>2\times$ in any type, or $>1.5\times$ on $>20\%$ of cells), unverified samples ($<3$ eligible types with strong fixed/mixture disagreement), or unverified small/rare types ($<60$ cells exceeding $5\%$ of library cells with elevated $\rho$) mark the run verdict `WARN`. An independent `ubiquitous_over_removal` check in `uns["ambidose"]["trust"]` also flags when removal on shared/ubiquitous genes exceeds $1.5\times$ the independent cross-type ambient expectation.

A type other than the sample's largest is also fitted with one native profile per Leiden sub-group (fine resolution; ambient and the NNLS share stay at the whole type). The sub-group $\rho$ replaces the whole-type $\rho$ when its UMI-weighted level lies closer, on the log scale, to the cross-type reading of that type's ambient level used by `level_risk`; without enough reference types the whole-type fit is kept. The largest type, whose native profile dominates the ambient estimate, is never split.

Treat `ambidose_rho` as an operational scale and `ambidose_d` as the per-cell removal budget. Count monotonicity (`0 \le` corrected `\le` raw) is numerical conservatism, not a guarantee that native molecules were spared. `denoise()` writes `obs["ambidose_rho_trust"]` (`ok`, `level_capped`, `chi_low_evidence`, `low_evidence`, `ceiling_risk`, `type_structure_risk`, `level_risk`, `under_execution`, `over_removal`) and an overall `PASS`/`WARN`/`FAIL` verdict in `uns["ambidose"]["trust"]`. These are run-state labels, not a calibrated probability that the cell was correctly corrected. `under_execution` flags cells where actual removal fell below `0.5 * (1 - native_protection)` of $d_c$. `over_removal` means total removal exceeded $d_c$ by more than 5% or exceeded half of the cell total. The default operator caps U-gene extra-clear and non-U expected-share subtraction together at $d_c$, and caps every non-U `(type, gene)` at $D_t \chi_g$. Inspect the QC report and validate retention of biologically important genes for each new tissue.

## Assumptions

- Input values are raw integer UMIs.
- Empty droplets and cells come from the same library.
- Each multi-sample library has enough retained empty droplets.
- Broad labels describe populations with reasonably comparable biology.
- Ambient composition is rank-one within a sample.
