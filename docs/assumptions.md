# Modelling assumptions

Every ambiguous biological or clinical modelling decision in this project is
recorded here, alongside the `# MODELLING ASSUMPTION:` comment that marks it in
the source. Where a choice was genuinely ambiguous, the conservative option was
taken.

## Phase 0 — configuration and reproducibility

### A0.1 Severity weights are a judgement call, not a measurement

`policy.severity_weights` in `config.yaml` assigns an ordinal 1-5 clinical
severity to each adverse-outcome category (SJS/TEN 5.0, major bleeding 4.5,
thrombotic event 4.0, myopathy/rhabdomyolysis 3.5, therapeutic failure 2.5,
altered clearance 2.0). These are an explicit modelling choice reflecting
mortality and reversibility, not a measured quantity, and no literature value
exists for them.

**Mitigation:** the Priority Index (Phase 6) is accompanied by a sensitivity
analysis that re-ranks under +-25% perturbation of every weight and reports rank
stability, and the Streamlit app (Phase 8) exposes the weights as live sliders
so the subjectivity is visible rather than hidden.

### A0.2 The intermediate-metaboliser weight defaults to 0.5

`simulation.intermediate_weight` weights heterozygotes under the
`additive_intermediate` risk model. 0.5 encodes "intermediate metabolisers carry
roughly half the actionable risk of poor metabolisers". This is a dose-response
simplification; the true relationship is drug- and endpoint-specific.

**Mitigation:** configurable, never hard-coded, and reported in every manifest
via the config hash.

### A0.3 Census-derived quantities are left null rather than guessed

`cohorts.population_shares` and `policy.adult_population` are `null` in
`config.yaml`. `Config.require()` raises an error naming the key and the DOSM
source rather than assuming equal ethnic shares or a plausible denominator.
A guessed denominator would be fabricated data presented as real.

## Phase 1 — inputs, schemas and the synthetic sample dataset

### A1.1 The seed table is normalised to one row per drug–gene pair

`data/seed/seed_gene_drug_pairs.csv` holds **seven** rows for six drugs, because
warfarin acts through both `VKORC1` (pharmacodynamic sensitivity) and `CYP2C9`
(clearance). The alternative — one row per drug with a multi-valued gene column —
would have made it impossible for Phase 4 to resolve a drug to its gene(s) by a
join, which is exactly what the polypharmacy engine does when it partitions a
regimen into gene groups.

**MODELLING ASSUMPTION:** the two warfarin rows are *not* independent risks to be
multiplied. Phase 4 treats warfarin as a single multi-gene group whose risk comes
empirically from the simulated cohort.

### A1.2 CPIC spreadsheets are converted to CSV by hand

CPIC publishes allele definition and frequency tables as XLSX. `data/raw/README.md`
documents a manual export-to-CSV step rather than adding a spreadsheet reader.
The conservative reason: every input to the pipeline is then plain text, so it is
diffable, hashable and reviewable, and a silent change to a hidden sheet or a
merged cell cannot alter a result unnoticed.

### A1.3 PharmGKB column headers are assumed, and the assumption is checked

The raw-source schemas encode PharmGKB's and CPIC's own column headers as
`alias=` values. These headers are revised from time to time, and this project
cannot verify them without a download. The schemas are therefore **non-strict**
(extra columns are fine) but **fail loudly on a renamed column**, so header drift
surfaces at `mypgx check-data` rather than as silently empty results three stages
later. The README instructs the human to update the `alias=` values, never to
rename the downloaded file's headers.

### A1.4 ATC codes are transcribed; RxNorm CUIs are omitted

`data/seed/drug_synonyms.csv` carries WHO ATC codes transcribed by hand, every
row flagged `needs_verification = true` and reported by `check-data`. `rxnorm_cui`
is left empty rather than guessed: a plausible-looking identifier that resolves
to the wrong drug is worse than a missing one.

### A1.5 Nullable dtypes are used for every provenance flag

`is_imputed`, `is_primary_evidence` and the other boolean provenance flags use
pandas' nullable `BOOL` dtype rather than numpy `bool`. With `coerce = True`, a
numpy `bool` column coerces a missing value silently to `False` — which for
`is_imputed` would turn "provenance unknown" into "this is a real, non-imputed
measurement". The nullable dtype keeps the null as `pd.NA`, where the column's
`nullable=False` rejects it. This is defended by
`test_null_provenance_is_rejected`.

### A1.6 Synthetic frequencies are directionally plausible but meaningless

Sample-mode frequencies were authored so that Southeast Asian loss-of-function
burden exceeds the European reference, which makes the charts legible. **No
sample value is a measurement of any real population.** Their `source_url` is a
deliberately non-resolving `example.invalid` address so a synthetic row can never
be mistaken for a cited one, and `check-data` fails outright if a sample-mode
frequency file claims a real source.

## Phase 2 — ETL, harmonisation and the warehouse

### A2.1 Malaysian autosomal frequencies are *always* continental proxies

Only AFND supplies frequencies for named Malaysian ethnic groups, and only for
`HLA-B`. For `CYP2C19`, `CYP2C9`, `VKORC1` and `SLCO1B1` there is no
Malaysian-specific open-access source, so every Malay, Chinese and Indian
frequency at those loci is a gnomAD East Asian or South Asian proxy, flagged
`is_imputed=True` with the proxy named.

**This is not a shortcoming of the implementation — it is the open-data gap the
project exists to quantify.** The honest alternative would be to report nothing
for those loci; the dishonest alternative would be to present an East Asian
frequency as a Malay measurement. The chosen option reports the estimate and
labels it, and `v_measured_frequencies` lets any consumer drop proxies entirely.

### A2.2 PharmGKB multi-gene annotations take the first gene

A PharmGKB clinical annotation occasionally lists several genes. The project
models a variant–drug pair at a single locus, so the **first** symbol is taken.

**MODELLING ASSUMPTION:** this loses the secondary locus rather than averaging
across loci or duplicating the row. Averaging would invent a frequency that
describes no real gene; duplicating would double-count the drug in the
polypharmacy engine. Dropping is the conservative option, and the count of
affected rows is small enough to inspect.

### A2.3 CPIC-only pairs are retained with a null PharmGKB level

A gene–drug pair that CPIC assigns level A but PharmGKB has not catalogued is
kept, with `pharmgkb_level` null. A CPIC level A pair is actionable whether or
not PharmGKB has a clinical annotation for it, and dropping it would understate
the screening case. The ML layer must therefore tolerate a null evidence level.

### A2.4 Source precedence is fixed and explicit

When the same `(gene, allele, population)` appears in more than one source:
measured beats imputed, then **AFND > gnomAD > CPIC**. AFND wins because it
names an actual Malaysian sample set; CPIC loses because its biogeographic
groups are the broadest aggregate. The ordering is a deliberate choice and is
applied as a deterministic sort, not by whichever source happened to load first.

### A2.5 Population shares are not renormalised to sum to 1

Malaysia's census includes Bumiputera groups and others this project does not
model, so the three modelled cohorts legitimately sum to less than 1 (0.873 in
the sample data). Renormalising would silently redistribute unmodelled
populations into the three modelled cohorts and overstate national figures.

### A2.6 Byte-identical output requires an explicit sort key per table

Every warehouse table is sorted on a declared key before writing, and
`write_table` **raises** for a table with no declared key rather than falling
back to input order. Groupby and merge ordering are not contractual across
pandas versions, so an unsorted table would silently break the Phase 9
reproducibility proof. The DuckDB file is excluded from that proof: it carries
internal allocation state, so the guarantee is made on the Parquet files, which
hold the data.

### A2.7 Two normalisation bugs worth recording

Both were caught by tests and both would have produced plausible-looking wrong
numbers rather than errors:

- **`"malay"` is a substring of `"Malaysia"`.** Resolving an AFND sample set by
  naive substring match assigned `"Malaysia Chinese"` and `"Malaysia Indian"` to
  the Malay cohort, collapsing all three ethnic groups into one. Resolution now
  prefers the mandated filename, and the keyword fallback strips the country
  name and requires word boundaries.
- **Blanket hyphen splitting corrupts molecule names.** Splitting every hyphen
  turned `peginterferon alfa-2a` into `peginterferon alfa 2a`, where the
  bare-number filter ate the `2a` and distinct interferons merged. Hyphenated
  tokens now have only pharmaceutical-form words removed from inside them.

## Phase 3 — Hardy-Weinberg, Monte Carlo and the risk gap

### A3.1 The simulation unit is a risk *locus*, not a gene

For `CYP2C19`, `CYP2C9`, `VKORC1` and `SLCO1B1` a locus is the whole gene, with
its no-function and decreased-function alleles collapsed into one functional
class.

**For `HLA-B` each risk allele is its own locus.** HLA association is
allele-specific: a patient carrying `HLA-B*58:01` is at risk from allopurinol but
not from carbamazepine. Pooling HLA-B alleles into one gene-level frequency would
attribute carbamazepine risk to allopurinol carriers and vice versa — an error of
roughly the size of the risk itself.

### A3.2 Collapsing `*2` and `*3` loses allele-specific detail

`combined_lof_frequency` sums the no-function allele frequencies at a locus,
which is valid because star alleles are mutually exclusive on a haplotype. A
`*2/*3` compound heterozygote and a `*2/*2` homozygote are then both counted as
homozygous-variant.

**MODELLING ASSUMPTION:** correct at the phenotype level (both are poor
metabolisers), wrong at the allele level. This is standard for phenotype-level
pharmacogenomic risk and is the conservative option, since the alternative —
modelling each allele separately — would need per-genotype effect sizes that the
open sources do not provide.

`CYP2C19*17` is **excluded** from the no-function class. It is an
increased-function allele; summing it in would count rapid metabolisers as poor
metabolisers.

### A3.3 Actionable risk is binary per patient, via an explicit Bernoulli draw

Under `additive_intermediate`, `simulation.intermediate_weight` (default 0.5) is
interpreted as *the probability that an intermediate metaboliser's genotype is
clinically actionable*, realised as a seeded Bernoulli draw on the heterozygotes.

The alternative — carrying a fractional risk per patient — would make "count each
patient at most once" meaningless in Phase 4, which is the entire reason the
synthetic cohorts exist. The cohort rate converges to the analytic
`q**2 + w * 2pq`, verified to within 0.005 at n = 100,000.

An arithmetic consequence worth knowing: at `w = 0.5` the model reduces to
`q**2 + pq = q(q + p) = q`, so the risk probability **equals the allele
frequency** exactly. That is the allele-dosage reading of the model, not a
coincidence, and it is asserted as a test.

### A3.4 The headline `risk_prob` is analytic, not simulated

`risk_gap.csv` reports the analytic Hardy-Weinberg probability as `risk_prob`,
with the Monte Carlo rate alongside as `risk_prob_simulated`. The analytic value
is the population quantity being estimated and is exactly reproducible; using the
simulated value as the headline would make a published table jitter with the
number of synthetic patients drawn. A test asserts the two agree to within Monte
Carlo error.

### A3.5 Confidence intervals come from the source, not from the simulation

The bootstrap resamples the **published allele count** binomially from the
source's own sample size and maps each replicate through the gene's risk model.
Simulation noise is deliberately *not* what the interval measures: it shrinks to
nothing as more synthetic patients are drawn, so an interval built from it would
narrow towards zero while saying nothing about whether the frequency rests on 184
individuals or 30,000 chromosomes.

Two consequences are reported explicitly rather than smoothed over:

- **A frequency of exactly 0 gives the interval `(0, 0)`.** Every binomial draw
  from `p = 0` is zero. That is the honest bootstrap answer and must be read as
  "no carriers were observed in this sample", not "the frequency is zero".
- **A missing source sample size gives `(0, 1)`** and `ci_method =
  uninformative_no_source_sample_size`. We genuinely do not know the precision,
  and a narrower interval would be an invention.

**The bootstrap does not quantify proxy uncertainty.** For an imputed row it
propagates the *proxy's* sampling uncertainty, which is not the same as the
uncertainty introduced by using an East Asian frequency for a Malay cohort at
all. That additional uncertainty is unquantified; `any_imputed_input` is how a
reader is told. See [A2.1](#a21-malaysian-autosomal-frequencies-are-always-continental-proxies).

### A3.6 Each cohort gets an independent seeded stream

Cohort *i* is simulated from `default_rng([seed, i])` rather than from a shared
generator. Sharing one stream would make every cohort's draws depend on how many
loci the preceding cohort had, so adding a gene would silently change an
unrelated cohort's numbers.

### A3.7 A drug maps to one risk-gap row per locus

Warfarin yields separate `VKORC1` and `CYP2C9` rows rather than one pooled row.
Pooling would require combining the two loci's confidence intervals, and they
have different source sample sizes, so a pooled interval would misstate the
precision of both. The pooled, correlation-correct figure for a drug is what
Phase 4's empirical cohort calculation produces.

### A3.8 `risk_ratio` is `inf` when the European reference is zero

Reported as `inf` (allele absent from the guideline-derivation population — a
real finding) and as `nan` when both figures are zero. A fabricated ceiling would
hide the distinction. Consumers must filter before plotting. This is also why
`summarise_risk_gap` ranks on the **absolute gap**: the ratio is unbounded for
rare alleles and would put a vanishingly rare variant above a common one.

## Phase 4 — the polypharmacy engine

### A4.1 A shared *gene* is not a shared *locus*

This is the most consequential distinction in the phase, and getting it wrong in
either direction misstates the risk.

- **Clopidogrel and omeprazole** both depend on `CYP2C19`, which is one gene and
  one locus. A poor metaboliser is at risk for both, so the naive product
  double-counts them. Correction on sample data: **+0.23**, roughly 39% of the
  naive estimate.
- **Allopurinol and carbamazepine** both depend on `HLA-B`, which is one gene but
  **two different alleles** — `HLA-B*58:01` and `HLA-B*15:02` — modelled as
  independent loci per [A3.1](#a31-the-simulation-unit-is-a-risk-locus-not-a-gene).
  Their risks genuinely *do* multiply. Correction: **≈0**.

`PolypharmacyResult` therefore exposes both `shared_gene_groups` (informative:
"these drugs are handled by the same gene") and `shared_locus_groups`
(consequential: "these drugs' risks are correlated"). **The correction and the
app's callout are driven by shared loci only.** Conflating the two would make the
app announce that the naive estimate "overstates the risk" for the gout-plus-
epilepsy regimen, where it does not.

### A4.2 The reported figure is empirical; the closed form is a cross-check

`p_at_least_one` is counted from the simulated cohort, one patient counted once,
as the brief specifies. Two further columns exist so this is checkable rather
than asserted:

- `p_naive_independent` — the product over per-drug risks, the comparison column.
- `p_analytic_union` — `1 - prod(1 - P_l)` over the **union of loci**, which is
  exact under locus independence.

The empirical and analytic union figures agree to within 0.001 across all 36
regimen-cohort rows. Two independent routes to the same number is how the
simulation layer earns its place over pure arithmetic.

### A4.3 The confidence interval is analytic while the point estimate is empirical

The regimen interval resamples each contributing locus's allele count binomially
from its source sample size and combines across loci with the union formula — the
same source-uncertainty propagation as
[A3.5](#a35-confidence-intervals-come-from-the-source-not-from-the-simulation).
Re-simulating 100,000 patients for each of 1,000 replicates would cost a
thousandfold for an answer that agrees to within Monte Carlo error.

**MODELLING ASSUMPTION:** mixing an empirical point estimate with an analytic
interval means Monte Carlo noise can leave the estimate a hair outside the
interval. The interval is widened to contain it; the adjustment is bounded by
Monte Carlo error, which a test pins below 0.005.

A regimen's interval is `(0, 1)` if **any** contributing locus lacks a source
sample size: a regimen's precision is bounded by its least-documented input.

### A4.4 Filler drugs are deliberately included

Every canonical regimen contains drugs with no actionable pharmacogenomic
guidance — aspirin, metoprolol, amlodipine, metformin. Without them the model
would overstate how often a real Malaysian prescription triggers an actionable
interaction, and it would hide that most of a chronic-disease regimen carries no
guidance at all. They are marked `filler` in `data/seed/regimens.yaml`, appear in
`drugs_without_pgx_evidence`, and contribute exactly 0.0.

`pgx_relevant` in that file records the **curator's expectation**; the engine
resolves evidence from the warehouse's primary-evidence pair table, which is
authoritative. A test asserts the committed YAML and the built-in fallback agree,
so editing one without the other fails rather than silently diverging.

### A4.5 A drug with no evidence is listed, never dropped

A drug absent from the primary-evidence pair table — and a drug absent from the
warehouse entirely — both contribute 0.0 and both appear in
`drugs_without_pgx_evidence`. Dropping either would turn "we have no information"
into something indistinguishable from "this drug is safe", which for a screening
tool is the worst available failure mode.

---

## Phase 5 — the clinical actionability classifier

### A5.1 The label is derived from evidence level, so evidence level is LEAKAGE

`clinical_actionable` is 1 when the PharmGKB level is 1A or 1B, **or** the CPIC
level is A or B, **or** a regulator's label carries a testing or dosing flag. It
is therefore a deterministic function of three columns, and a classifier given
any of them scores near-perfectly by reading its own target. That is not a model
of pharmacogenomic actionability; it is a lookup table with a confusion matrix
attached.

The exclusion list lives in `config.yaml` as `modeling.leakage_columns`
(`pharmgkb_level`, `cpic_level`, `is_primary_evidence`, `actionability_tier`,
`clinical_actionable`), is attached to every labelled frame's `attrs`, and is
enforced by `assert_no_leakage`, which matches on prefix so a one-hot
`pharmgkb_level_1A` is caught as well.

**`n_publications` is the borderline case the build prompt names.** PharmGKB
assigns its level partly on the number and quality of supporting publications,
so a publication count is a proxy for the label without being the label. The
decision taken here is the conservative one: it is excluded from the primary
model and admitted only by a second, separately reported **leakage-audit model**,
alongside `evidence_count`, `has_fda_label_flag`, `has_cpic_guideline` and
`af_data_available`. Both tables are written to
`outputs/tables/model_comparison.csv`, distinguished by the `feature_set`
column, and `mypgx train` prints the PR-AUC the audit features buy.

On the synthetic sample set that difference is **+0.23 to +0.29 PR-AUC**
(primary ≈ 0.64-0.69, audit ≈ 0.92-0.93). A reader who saw only the audit
figure would conclude the model had learned something about biology. It had
learned to read the evidence level.

`af_data_available` is in the audit set for a related but distinct reason: it is
1 exactly when a Malaysian or European allele frequency was found, which is true
only for the five well-characterised genes in `genes:`. It therefore encodes
*how well studied the gene is*, which correlates with actionability through
study intensity rather than through mechanism. For the same reason the numeric
imputer runs with `add_indicator=False` in the primary pipeline: a
missing-value indicator would reconstruct that feature.

### A5.2 `af_malaysia` falls back to equal sub-population weights

`delta_af` is specified as `AF_malaysia_weighted - AF_european`, and
`cohorts.population_shares` ships as null on purpose so that nothing silently
assumes equal ethnic shares. Phase 6's weighted national risk **raises** on that
null, because a national prevalence estimate is simply wrong without real
demography.

The resolution order here is narrower: configured shares, then the
`population_shares` warehouse table, then equal weights. The fallback is
acceptable at this layer and not at Phase 6's because the feature's
discriminative content sits in the *difference* from Europe, which all three
weightings preserve; equal weighting degrades the feature rather than publishing
a fabricated national figure. Whichever path was taken is recorded in
`X.attrs["malaysia_weighting"]`, in the model card's `feature_matrix_attrs`, and
in a logged warning when it is `equal_weights`. On the sample set it resolves to
`warehouse:SYNTHETIC_SAMPLE`.

### A5.3 Gene-level count features cannot be neutralised by gene-grouped CV

`n_drugs_for_gene` is constant within a gene, and `n_genes_for_drug` is counted
over the whole annotation set. Grouping the folds by gene stops the model
memorising *which* gene is actionable, but it does not stop it learning "a gene
with eight annotated drugs is a well-studied gene, and well-studied genes are
actionable". That is a real association, not a circular one — unlike evidence
level, the count is not part of the label — so both features are kept, as the
build prompt specifies. The confound is recorded here, and `shap_bar.png` is
where to check how much weight the model actually put on them.

For the same reason, these two counts are the only transductive features in the
matrix: recounting them per fold would be stricter, and is the obvious change if
the dataset ever grows enough for the difference to matter.

### A5.4 Missing is not zero

A gene with no allele-frequency row gets `NaN` for every frequency feature, not
`0.0`. Zero means "this allele is absent from this population", which is a
measurement; `NaN` means "nobody has measured it", which is the data gap this
project exists to quantify. On the sample set 49 of 92 pairs are unresolved,
because only the five genes in `genes:` carry frequencies at all.

All filling happens inside the sklearn `Pipeline`, so each fold's median is
computed from that fold's training rows only. A median computed once over the
whole table and then cross-validated is a median that has seen the test fold.

### A5.5 Calibration is kept even when it does not lower the Brier score

The calibrator is chosen by **out-of-fold** Brier score between
`modeling.calibration` (isotonic) and `modeling.calibration_fallback`
(sigmoid), and the uncalibrated score is measured alongside them. Isotonic
regression needs more rows than 92 pairs comfortably supply, and for the random
forest neither calibrator beats the raw model.

The calibrator is applied regardless, because the API publishes probabilities
and an isotonic map is monotone — it cannot reorder predictions, so ranking
metrics are unaffected — but the card records
`calibration_improves_brier: false` when that is what happened, and a test
asserts the card agrees with the measured scores either way. For the model the
configuration actually selects (logistic regression, by PR-AUC), isotonic
calibration lowers the out-of-fold Brier score from 0.291 to 0.243.

### A5.6 SHAP explains the first calibration fold, in log-odds

`CalibratedClassifierCV(cv=5)` fits five clones of the pipeline and averages
their calibrated outputs. `unwrap_estimator` reaches into the **first** clone
only. Explaining all five and averaging the attributions would blur five
slightly different models together and misstate the attribution for any one of
them.

The consequence, stated on every figure: a SHAP value is in the log-odds of the
*uncalibrated* underlying model, not in calibrated probability. The calibration
map is monotone, so the sign and the ordering of the contributions carry over
unchanged; the magnitudes do not.

### A5.7 Fold count degrades rather than crashing

On a dataset where the minority class or the group count cannot fill
`modeling.cv_folds`, the count is reduced to what the data supports, the reason
is logged as a warning and printed in red by `mypgx train`, and the reduced
count goes into the model card's `cv.warnings`. The build prompt requires the
sample pipeline to run end to end; a quietly reduced fold count would be worse
than a crash, so the degradation is loud in three places.

On the committed sample set no degradation occurs: 18 genes and a 47/45 class
split support the configured 5 folds × 2 repeats.

### A5.8 `is_chronic_therapy` is derived from ATC group, not prescription duration

No open dataset in this project carries how long a drug is actually taken, so
the feature is approximated by membership of `modeling.chronic_atc_prefixes` —
the ATC groups for diabetes, antithrombotics, cardiovascular, lipid-modifying,
gout, antiepileptics, immunosuppressants, thyroid and acid-related therapy. That
is a curated clinical judgement sitting in configuration, not a measurement, and
it misclassifies short courses within those groups. It is kept because duration
plausibly modifies the clinical consequence of a pharmacogenomic mismatch, and
because the alternative was to drop the feature the build prompt specifies.

---

## Phase 6 — the National Screening Priority Index

### A6.1 The index multiplies three different kinds of quantity

`Priority Index = P_MY x W_sev x Prev_MY` combines a **measurement**
(`P_MY`, with a bootstrap interval), a **judgement** (`W_sev`, with no interval
at all) and a **published statistic** (`Prev_MY`). The product has no single
interpretable unit, which is why both the raw index and the 0-100 score are
published along with all three factors: a reader can always re-derive the score
from its parts, and a test does exactly that.

The confidence interval on the index propagates **only** `P_MY`'s bootstrap. The
severity weight contributes no interval — it is a curated opinion, and
`sensitivity_analysis` is its uncertainty analysis — and the prevalence is taken
at its published point value. The interval is therefore narrower than the true
uncertainty, and is labelled in the chart as propagating `P_MY` only.

### A6.2 Therapeutic indication and disease prevalence are different vocabularies

`seed_gene_drug_pairs.csv` records why a drug is prescribed ("antiplatelet
therapy after acute coronary syndrome or PCI"); the NCD prevalence table records
diseases ("ischaemic heart disease"). The mapping between them lives in
`policy.indication_prevalence` and is a clinical judgement, not a join key.

Where the treated population is really a **union** of conditions — warfarin's
"atrial fibrillation or venous thromboembolism", carbamazepine's "epilepsy and
neuropathic pain" — only the primary condition's prevalence is used. The
alternatives are recorded in `prevalence_note` and the index is a documented
**lower bound**. Combining them as a probabilistic union would have been
defensible arithmetic on an undefensible premise: the two patient groups
overlap by an unknown amount, and inflating a funding priority on a guessed
overlap is the worse error.

### A6.3 Equal ethnic shares are never assumed, and the stage refuses without them

`resolve_population_shares` consults `cohorts.population_shares`, then the
`population_shares` warehouse table, then **raises**, naming the config key and
the DOSM page. There is no equal-shares fallback anywhere in this module.

This is stricter than Phase 5's `af_malaysia` (A5.2), deliberately. There, equal
weighting degrades a feature whose content is a *difference* that survives any
weighting. Here it would mis-weight a number meant to direct public money:
Malaysia's distribution is roughly 58 / 23 / 7 per cent, so equal thirds would
overstate the Indian contribution more than threefold.

The national interval is combined **comonotonically** — the share-weighted sum
of the cohort bounds, not a root-sum-of-squares. The three cohorts' autosomal
frequencies are imputed from the *same* continental proxies (gnomAD EAS for
Malay and Chinese, SAS for Indian), so their sampling errors are strongly
correlated and an independence assumption would understate the national
interval.

### A6.4 The estimated patient count is NaN until a denominator is sourced

`estimated_affected_patients = P_MY x Prev_MY x adult_population` is the number
a hospital administrator actually wants, and it is the one this project most
refuses to invent. `policy.adult_population` is null, so the column is `NaN`,
`mypgx policy` prints the reason in yellow, and the null denominator is recorded
in the run manifest. The nearest available figure — the sum of
`population_shares.population_count` — is the **total** population, while the
prevalence rows are banded `adults_18plus`; multiplying one by the other would
overstate the count by the child population, silently.

A published national prevalence is preferred over a share-weighted
reconstruction from the three ethnic rows, because the published figure is age-
and sex-standardised over the real population and a weighted mean of ethnic rows
is not. `prevalence_basis` records which was used.

### A6.5 A pair is scored only when all three inputs exist

In the committed sample set 7 of 20 pairs are scored and 13 are reported in
`priority_index_missing_prevalence.csv` with a `reason`. All 13 fail for the same
reason — they are not in `seed_gene_drug_pairs.csv`, so no clinical harm
category has been curated for them, so they have no severity weight. The
prevalence gap the build prompt anticipated does not bind on this dataset; the
curation gap does, and the companion table says so pair by pair rather than
presenting a shorter table as if it were complete.

Note what is *not* done: no pair is assigned a default severity ("assume
moderate") or a default prevalence ("assume 1%"). Either would put a fabricated
number into a funding recommendation.

### A6.6 Min-max normalisation puts the lowest-ranked pair at exactly 0

That is a property of the transform, not a claim that the pair carries no risk —
its raw index is published in the adjacent column, which is why both are in the
table. When every pair ties on the raw index the range is zero and min-max is
undefined; all rows then take 100, because they are jointly top-ranked and
assigning 0 would read as "no priority" for pairs tied for first.

### A6.7 Rank stability is exhaustive, not sampled

`sensitivity_analysis` enumerates **every corner** of the weight box — each of
the six severity weights at either -25% or +25%, giving 2^6 = 64 scenarios — and
re-ranks under each. The corners are where a rank flip is most likely, and
enumerating them makes the stability figure *exact* rather than a Monte Carlo
estimate, with no seed involved. Above
`policy.max_sensitivity_scenarios` the space is sampled instead, and the output
records which method was used.

Only the severity weights are perturbed. The frequencies carry their own
bootstrap interval, already published per row.

Result on the sample set: **all five top-ranked pairs hold the top 5 in all 64
scenarios**, and no pair's rank moves by more than two places. The ranking is
therefore a property of the frequencies and prevalences rather than of the
curator's severity judgement — which is the claim the whole exercise exists to
support or refute.

### A6.8 Prevalence can outrank severity, and that is the intended behaviour

On the sample data simvastatin-SLCO1B1 ranks first with the *second-lowest*
severity weight (3.5), while carbamazepine-HLA-B — the highest-severity pair at
5.0, and the one regional screening advisories were written for — ranks sixth.
The reason is prevalence: synthetic hypercholesterolaemia sits at 38.2% of
adults against epilepsy's 0.8%, a factor of 48 that a 1.4-fold severity
difference cannot offset.

This is what a *population-level* prioritisation index is for, and it is also
its sharpest limitation. The index answers "where does a screening ringgit buy
the most expected benefit across the population", not "which single
prescription is most dangerous to the patient in front of me". A clinical
decision support tool would rank these in the opposite order, and should. Both
numbers are published so the distinction cannot be lost: `severity_weight` and
`severity_category` sit beside the index in every row and in the chart's hover
text.

---

## Phase 7 — the FastAPI service

### A7.1 The privacy boundary is `extra="forbid"`, and it is a boundary not a nicety

Every request model sets `extra="forbid"`, so a client posting `patient_id`,
`ic_number`, `nric`, `dob`, `name`, `genotype` or `mrn` receives a **422 naming
the field**. A parametrised test posts each of those eight and asserts the
rejection.

Silently ignoring an unexpected field is the failure mode that matters. A client
that sent an IC number and got a 200 back has no way to know the field was
dropped, and would reasonably conclude the service accepts identifiers. It does
not, and there is nothing it could do with one: the schema has no patient field,
request bodies are never logged, and every computation is a **population**
statistic read from pre-computed cohort tables, so an individual's data has no
path by which it could affect a result even if it arrived.

A second test reads `/openapi.json` and asserts no request schema *declares* any
of those fields and that each sets `additionalProperties: false`. Rejecting an
identifier at runtime is good; not having a field for one in the published
contract is better.

### A7.2 Failing closed on a missing disclaimer

The response models require `disclaimer` and `data_mode` as non-optional
strings, and a middleware re-checks every 2xx JSON body and returns a **500**
when either is absent or blank. The build prompt asks for a check that "fails
loudly in tests"; this fails loudly in production too, because serving a
clinical-looking probability with its qualification stripped off is worse than
serving an error. A test mounts a deliberately non-compliant endpoint and
asserts the 500.

Exempt paths are listed in `api.disclaimer_exempt_paths`: OpenAPI's own
documents are machine schemas rather than analytical results, and the disclaimer
is in the schema description instead.

### A7.3 Everything expensive is loaded once, for correctness

The lifespan context manager loads the warehouse, simulates all four cohorts
(400,000 synthetic patients) and loads the model and its SHAP attributions
before the first request. That is not only a performance choice. If a request
re-simulated, two identical requests could return different probabilities and
the service would contradict the project's reproducibility guarantee at its most
visible surface. A test posts the same body twice and asserts the responses are
equal.

The model is **optional**. A clone that has not run `mypgx train` is a valid
state: `/health` reports `model_id: null` and the ML fields come back null,
rather than the service refusing to start. Tables from later stages are optional
in the same way, and the endpoints needing them answer **503 naming the command
that would produce them** — `mypgx simulate`, `mypgx policy` — because a bare
"Service Unavailable" tells a reader nothing they can act on.

### A7.4 `national` is weighted, not simulated

There is no national cohort in the simulation. `cohort: "national"` combines the
three Malaysian cohorts by census population share, which is **exact rather than
approximate**: every person belongs to exactly one ethnic cohort, so the law of
total probability applies directly to both a single drug's risk and a regimen's
`P(at least one)`. The method string records the weighting and its provenance.

As in Phase 6, equal shares are never assumed. With no shares resolved the
national cohort answers 503 and says to ask for a specific cohort instead.

### A7.5 A drug's interval is a union of its loci's intervals

The point estimate for a drug is the **empirical** per-patient rate, so warfarin
— which depends on CYP2C9 and VKORC1 — is counted once per patient rather than
having its two locus probabilities multiplied. The interval, however, is the
closed-form union of the contributing loci's bootstrap bounds,
`1 - prod(1 - bound)`.

That is an approximation, and `method` carries it: a true empirical interval
would require re-simulating the cohort once per bootstrap replicate, the cost
Phase 3 deliberately declined (A3.4). The approximation is in the same direction
as the point estimate, and the service clamps the published bounds so the
interval always contains its estimate rather than letting a reader see an
interval that excludes the number it qualifies.

### A7.6 `risk_ratio` is null where it is infinite, not capped

The spec declares `risk_ratio: float`. It is published as `float | None`,
because JSON has no literal for infinity or NaN, and for `HLA-B*15:02` the
European reference frequency is genuinely near zero — on the sample data
carbamazepine in the Malay cohort comes out at 15.6% against a European 0.19%, a
ratio of 83, and a rarer allele would be unbounded. A large sentinel would put a
fabricated ceiling into exactly the number a reader quotes. The field's
description says what null means and points to `absolute_gap_pp` for a figure
that is always finite.

### A7.7 `include_imputed=false` suppresses rather than hides

A caller asking for measured-only figures gets the risk blanked with
`method="suppressed_imputed_input_excluded_by_request"`, not the drug omitted
from the response. The honest answer for a pair resting on a continental proxy
is "we have no Malaysian measurement", which a reader can see; a dropped row
looks like the drug has no pharmacogenomic relevance.

Because almost every Malaysian autosomal frequency *is* a proxy, this flag
suppresses nearly everything — which is itself the finding the project exists to
report rather than a defect in the endpoint.

### A7.8 The ML score reports a drug's highest-scoring pair

A drug may have several variant-drug pairs; clopidogrel has one per CYP2C19
allele. The endpoint returns the **highest-scoring** pair's probability and that
same pair's SHAP contributions. The question the score answers is "is there an
actionable pharmacogenomic consideration for this drug", and one actionable
allele is enough to make the answer yes. Reporting the maximum keeps the
probability and the explanation describing one row rather than an average over
several, which would belong to no pair at all.

---

## Phase 8 — the Streamlit dashboard

### A8.1 `render_disclaimer` is called by name on every page

`page_header()` deliberately does **not** render the disclaimer. Every page
imports `render_disclaimer` and calls it itself, because the acceptance check is
`grep -L "render_disclaimer" app/pages/*.py`, and a page satisfying that through
a helper three files away would pass the grep while making it meaningless.

The grep is reproduced as a test, together with a stronger one: each page is run
through Streamlit's own `AppTest` and asserted to emit both the warning banner
*and* the disclaimer text, so "calls it" cannot drift from "renders it".

### A8.2 The waterfall decomposition is order-dependent, and says so

A drug's marginal contribution is `P(at least one among the first k) - P(at
least one among the first k-1)`. When two drugs share a locus, the first one
listed takes the shared risk and the second appears to add almost nothing.

That is a property of any additive decomposition of a union, not an artefact. A
Shapley value averaged over all orderings would remove the dependence and would
be defensible, but it would stop matching the "add one drug at a time" mental
model the page is built around, and would make the bars no longer sum to the
total by construction. The order dependence is instead stated on the chart and
in the caption, which invites the reader to reorder the multiselect and watch the
attribution move while the total does not.

### A8.3 Two signals for an imputed frequency, not one

Every chart resting on an imputed frequency carries **both** a marker on the
affected series (`\u2731` appended to its legend label) and a caption naming the
specific proxy. The marker says *that* a proxy was used; the caption says
*which*, which is the part a reader needs in order to judge how far to trust the
figure. A footnote alone is easy to miss; a mark alone is uninterpretable.

### A8.4 Cache scope is a correctness decision

`@st.cache_data` on pure table loads, `@st.cache_resource` on the configuration,
the simulated cohorts and the model — exactly as the build prompt specifies, and
for a reason beyond speed. The cohorts are 400,000 synthetic patients drawn from
the project seed; re-drawing them per rerun would let an unrelated slider change
a probability it was not touching, which is the same reproducibility failure the
API avoids by loading in its lifespan (A7.3).

The configuration is a resource rather than data so that every page sees the same
seed, data mode and paths within one process.

### A8.5 The API toggle fails visibly rather than falling back

With `app.use_api: true` the polypharmacy page calls the FastAPI service and
renders the error if it cannot be reached. It does **not** silently fall back to
reading Parquet: the whole point of the toggle is to exercise the API, so a
failure that looks like success would make the second deliverable
undemonstrable.

### A8.6 Severity sliders bypass the config/seed cross-check

Phase 6 raises when `config.yaml` and `data/seed/severity_weights.csv` disagree
on a weight, because the seed table carries the published rationale for each.
A slider move is exactly such a disagreement, so while the sliders are off their
configured values the page passes `severity=None` and the cross-check is skipped.
The page states in a banner that the weights are the reader's, not the
project's, and that published figures use the configured ones.

### A8.7 `docs/methodology.md` was written here, not deferred

Page 5 renders it, so deferring it to Phase 10 would have shipped a page whose
main tab reads "not present yet". It covers Phases 0-8 and Phase 10 expands it
with the final results tables. `load_text()` still degrades gracefully for a
genuinely absent document, naming the file and the phase that writes it, rather
than rendering an empty tab.

---

## Phase 9 — the test suite and the reproducibility proof

### A9.1 What the reproducibility proof excludes, and why

The proof runs all six stages **twice**, into two separate temporary
directories, and compares the SHA-256 of every Parquet and CSV artifact. Three
categories are excluded, each for a stated reason rather than because it failed:

`*.joblib`
    A pickle embeds library versions, memory layout and object identity. Two
    pickles of an identically-fitted model are not byte-equal, and making them so
    would mean reimplementing serialisation. The *model card* is compared
    instead, so the out-of-fold Brier scores, the chosen calibrator, the class
    balance and the leakage-audit deltas are all proved reproducible.

`mypgx.duckdb`
    DuckDB's file format carries internal allocation state. The Parquet tables
    the database is built from are compared instead, and they are the files a
    reviewer can actually inspect.

`*.png`
    Matplotlib writes a creation date into PNG metadata. `shap_values.parquet`
    is compared instead, so the **content** of every SHAP figure is proved
    reproducible even though its bytes are not.

A test asserts the exclusion list cannot quietly grow: any new artifact suffix
must be either compared or added here *and* to the test module's explanation.

### A9.2 The two runs have different config hashes, and that is a stronger result

The harness gives each run its own output directory, and `config_hash` covers
the whole configuration including `paths`. So the two runs' hashes differ.

Rather than hide that, the proof asserts the difference is confined to exactly
that: a separate test checks the seed, cohorts, data mode, library versions and
every input digest were identical. Artifacts that are byte-identical **despite**
two different config hashes prove something the equal-hash case would not —
that the output location does not leak into the output content.

### A9.3 The proof must be able to fail

A pipeline that wrote constants would pass every digest comparison. So one test
reruns the simulation under seed 1234 and asserts the Monte Carlo column
**changes** while the analytic Hardy-Weinberg column does not. A second greps the
source for `np.random.rand` and friends, which draw from a process-global
generator no seed in this project controls.

### A9.4 Coverage gates are enforced by a command, not by assertion

`fail_under = 85` in `pyproject.toml` makes any `pytest --cov` run below the
overall gate fail. coverage.py applies `fail_under` globally, so the statistical
core's stricter 95% threshold is enforced per package by the `coverage` target in
the Makefile and `make.ps1`, which runs three filtered reports. Writing the
thresholds into a test that parses a coverage report would have been more
fragile and no more honest.

### A9.5 What the coverage gate found

Two real gaps, not cosmetic ones:

- **`simulation/risk_gap.py` had 0% coverage.** Phase 3's tests covered the
  statistics underneath it — Hardy-Weinberg, the cohorts, the bootstrap — but
  nothing exercised the table that assembles them, which is the artifact every
  downstream surface reads. `tests/test_risk_gap.py` closes it.
- **`cli.py` had 0% coverage**, 188 statements with nothing touching them.
  `tests/test_cli.py` runs every command through Typer's `CliRunner`.

Chasing the last few lines of `policy/priority_index.py` also surfaced a genuine
defect: `national_prevalence` built its result frame with
`DataFrame.from_records(records)` and then sorted on `indication`, so an input
where *no* indication could be resolved raised `KeyError` instead of returning an
empty frame. Fixed, with the records now carrying the declared columns.

### A9.6 Zero skips, including the conditional one

The build prompt requires zero skips. The one remaining
`pytest.skip` — in the API test for the ML fields, skipped when no model had been
trained — became a branch instead: with no model the three ML fields must be null
**together**, and with one loaded they must all be populated. A half-populated
response is the real defect, and asserting both states catches it where a skip
caught neither.

No test is marked `real_data`, because every test runs against the committed
synthetic sample set.

### A9.7 Uncovered lines that remain, and why

The ~5% not covered is almost entirely defensive: `# pragma: no cover` guards for
states that cannot be reached without corrupting the warehouse, the sampled
fallback in the sensitivity scan (unreachable while six severity categories give
64 corners, far below `max_sensitivity_scenarios`), and the model-agnostic SHAP
explainer branch, which only fires for an estimator class the configuration
cannot produce. Forcing those to execute would mean testing the mocks rather than
the code.

---

## Phase 10 — packaging, Docker and the README

### A10.1 The image is `python:3.13-slim`, not the specified 3.11

The build prompt specifies `python:3.11-slim`. The image is pinned to **3.13**
instead, for a reason that only appeared once the lock file existed:
`requirements.lock.txt` was frozen under Python 3.13, and several of its pins
(pandas 3.x, numpy 2.5.x) publish no wheels for 3.11. A 3.11 image would either
fail to build or — worse, because it is quieter — resolve to *different*
versions, which defeats the entire purpose of having a lock file.

The project's declared floor stays `requires-python = ">=3.10"`; what is pinned
is the **image**, to the interpreter the lock file was produced under. The
reasoning is in the Dockerfile itself, where someone changing the base image will
read it, and a test asserts the explanation is still there.

### A10.2 Compose has three services, not two

The prompt names `api` and `app`. A third, `pipeline`, runs `mypgx all` into the
shared volumes and exits before either server starts.

Without it `docker compose up` would bring up an API reporting every optional
table missing and a dashboard showing five "run `mypgx etl`" notices — technically
satisfying "both services come up", and useless. The servers then mount those
volumes **read-only**, which is not decoration: a request that could rewrite the
warehouse would make two identical requests capable of disagreeing, which is the
same reproducibility failure the API's startup loading exists to prevent (A7.3).

Both ports are published on `127.0.0.1` only. A research prototype returning
population health figures has no business listening on every interface the moment
someone types `docker compose up`.

### A10.3 README figures are written to `docs/figures/`, not linked from `outputs/`

`outputs/figures` is gitignored, and GitHub resolves relative links against the
repository, so a README linking there renders broken images for every reader but
the author. `mypgx report` therefore writes the headline figures to
`docs/figures/`, which is committed.

They come from the **same builders** the app and the API use — only the
destination differs — so a figure in the README cannot drift from the same figure
in the dashboard. A test asserts every README image lives under `docs/figures/`
and is a real file of non-trivial size.

Static export needs `kaleido`, now a declared dependency. The alternative was a
parallel matplotlib renderer for the same four charts, which would have
reintroduced exactly the drift that keeping all figures in one module prevents.

### A10.4 What Phase 10 could not verify here

`docker compose up` was **not run**: Docker is not installed on the build
machine, and nothing in this phase pretends otherwise. What *was* verified
mechanically: the compose file parses and declares the services, ports, read-only
mounts, healthchecks and dependency ordering claimed above; the Dockerfile is
multi-stage with no toolchain in the runtime layer, switches to a non-root user
before `CMD`, installs from the lock file with `--no-deps`, and healthchecks an
endpoint that exists and is served by the app its `CMD` starts; `.dockerignore`
excludes `.env` and the generated artifacts while keeping the committed inputs
that make a zero-download container possible.

What remains unverified is the build itself — that `pip install -r
requirements.lock.txt` succeeds on `python:3.13-slim`, and that the three
services come up in order. The command is in the README; a reader with Docker can
run it in under a minute. Reporting it as passing would have been the one
genuinely dishonest line available in this project.

### A10.5 `mypgx all` stops at the first failure

Each stage reads what the previous one wrote, so the order is fixed and the run
aborts rather than continuing. A later stage reading a half-written warehouse
would not crash: it would report numbers that look plausible and are wrong, which
is the worst available failure mode for this project.

`all` also refuses to start when `check-data` fails, rather than building on
unverified inputs. `--skip-checks` exists for a developer iterating on a known-
good tree and says "not recommended" in its own help text.

`all` deliberately does **not** run `mypgx report`. The README figures are
committed artifacts, and regenerating them on every pipeline run would churn the
repository on every `make all`.

### A10.6 The disclaimer chain is tested as a mechanism, not as a string

Four surfaces must carry byte-identical text: `docs/disclaimer.md`, the README,
`/disclaimer`, and every app page. Asserting that each *contains* the words would
pass for a hard-coded copy that drifts the moment the source file changes, so the
tests check the mechanism instead — the app component must reference
`cfg.disclaimer` and must **not** contain the literal text, and no `.py` file in
the repository may contain it. Documents may quote it, but a test normalises
whitespace and requires the quote to be exact.

---

*The build is complete. Any further assumption belongs to whatever comes next.*
