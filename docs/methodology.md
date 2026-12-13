# Methodology

> **Research Disclaimer:** MyPGx Risk Predictor is an independent bioinformatics and data science research prototype developed strictly for educational, public health awareness, and methodological exploration purposes. All risk scores and simulations are experimental statistical estimates and do not constitute medical advice. Patients must never alter or discontinue prescribed medications without consulting a licensed physician or pharmacist.

This document states what each layer computes and why. The judgement calls behind
each choice are in [`assumptions.md`](assumptions.md); the licences and retrieval
dates of every input are in [`data_provenance.md`](data_provenance.md).

*Written while Phases 0–8 are complete; Phase 10 expands it with the final
results tables.*

---

## 0. The question

Pharmacogenomic dosing guidelines — CPIC's above all — were derived largely from
European-ancestry cohorts. Several of the alleles they turn on occur at very
different frequencies in Southeast Asian populations. This project quantifies,
at population level, how far Malaysia's three largest ethnic groups diverge from
the population the guidelines assume, and what that divergence is worth to a
national screening programme.

Everything it produces is a **population statistic**. It never produces, implies
or stores an individual genetic diagnosis, and there is no patient identifier
anywhere in its schema.

---

## 1. Inputs and provenance

Five sources, all downloaded **manually by a human** from their official
download pages — no module in this project performs an HTTP fetch of research
data:

| Source | Supplies | Licence |
|---|---|---|
| PharmGKB | clinical annotations, evidence levels, drug-label flags | CC BY-SA 4.0 |
| CPIC | gene–drug pairs, allele definitions, allele functions, frequencies | see site terms |
| AFND | named Malaysian HLA-B frequencies | see site terms |
| gnomAD | continental allele frequencies (EAS, SAS, NFE) | open |
| OpenDOSM / NHMS | disease prevalence, ethnic population shares | open |

Every frequency entering the pipeline carries `source`, `population`,
`is_imputed`, `source_url` and `retrieved_date`. A null in any of them is
**rejected at schema validation**, not coerced: with a non-nullable boolean
dtype, a null `is_imputed` would silently become `False`, turning "provenance
unknown" into "this is a real, non-imputed measurement".

On a fresh clone the project runs in `data_mode: sample` against a committed
**synthetic** dataset, so every component is verifiable with zero downloads.
Those rows carry `source = SYNTHETIC_SAMPLE`, `is_imputed = true` and a
deliberately invalid `source_url`, and every surface that renders them says so.

### Imputation

Where a Malaysian frequency does not exist, a continental proxy stands in:
gnomAD **East Asian** for the Malay and Chinese cohorts, **South Asian** for the
Indian cohort. Harmonisation runs before imputation, so a proxy can only ever
fill a genuine gap, and each imputed row records which proxy it used.

**This is the project's central limitation.** Only AFND publishes named
Malaysian frequencies, and only for HLA-B. Every autosomal Malaysian figure here
is a proxy.

---

## 2. Layer 1 — the risk gap

### Hardy–Weinberg

For a locus with risk-allele frequency *q* and *p = 1 − q*:

```
P(wildtype)    = p²
P(heterozygote)= 2pq
P(homozygote)  = q²
```

Three risk models, assigned **per gene in `config.yaml`**, never hard-coded:

| Model | Probability | Used for |
|---|---|---|
| `recessive` | `q²` | two defective copies required |
| `dominant_carrier` | `2pq + q²` | one copy suffices — **HLA-B** |
| `additive_intermediate` | `q² + w·2pq` | dose-response — CYP2C19, CYP2C9, VKORC1, SLCO1B1 |

`w` (`simulation.intermediate_weight`, 0.5) encodes "an intermediate metaboliser
carries roughly half the actionable risk of a poor metaboliser". It is an
explicit modelling choice, not a measurement.

Where a gene has several loss-of-function alleles, their frequencies are summed
into one `q_LoF`, and the sum is **guarded**: a total above 1 means the same
variant was counted twice under two spellings, and the pipeline raises rather
than reporting a probability built on it. That guard caught a real defect on its
first execution — gnomAD spells the VKORC1 promoter variant `-1639G>A` where
CPIC writes `-1639A`, and both had survived de-duplication.

#### Derivation, and the four assumptions it rests on

Hardy-Weinberg follows from one premise: that at a biallelic locus, the two
alleles a person carries are **independent draws** from the population's allele
pool. If allele *A* has frequency *p* and *a* has frequency *q = 1 - p*, then

```
P(AA) = p x p = p^2
P(Aa) = p x q + q x p = 2pq     (two orderings, one genotype)
P(aa) = q x q = q^2
```

and these sum to `(p + q)^2 = 1`. A test asserts that sum over 1,000 random *q*.

Independence of the two draws is doing all the work, and it requires:

1. **Random mating** with respect to the locus.
2. **No selection** on any genotype at the locus.
3. **No mutation or migration** changing allele frequencies between generations.
4. **A large population**, so sampling drift is negligible.

#### Where those assumptions fail here, and what it costs

**Population structure is the big one.** Malaysia is not one randomly mating
population; it is three largely endogamous communities plus admixture. Modelling
each cohort separately is precisely the mitigation — within-cohort mating is far
closer to random than within-country mating — but residual structure remains, and
the **Wahlund effect** means that pooling structured subpopulations *deficits*
heterozygotes relative to HWE. So a national figure computed as a share-weighted
mean of cohort probabilities (Phase 6) slightly **overstates** heterozygote
frequency and therefore, under `additive_intermediate`, slightly overstates risk.
The direction is known; the magnitude is not.

**Consanguinity** raises homozygosity above `q^2` in any community where it
occurs, which for a `recessive` model understates risk and for a
`dominant_carrier` model leaves it unchanged (the carrier probability `1 - p^2`
is less sensitive to inbreeding than `q^2` is).

**Recent admixture** breaks the independence of draws directly: a first-generation
admixed individual's two alleles come from two different allele pools.

**Selection at HLA-B is not negligible.** HLA loci are under balancing selection
from pathogen pressure, which is why they are so polymorphic. HWE still describes
the genotype distribution adequately within a generation, which is all this
project needs, but the assumption of selective neutrality is formally false there
rather than merely approximate.

Where a source reports **observed genotype counts** rather than allele
frequencies, `hwe_chisq_test` checks the assumption instead of assuming it, on
one degree of freedom (three genotype classes, minus one for the estimated
allele frequency, minus one for the constraint that they sum to the total). The
test reports `is_degenerate` for a monomorphic sample, where the statistic is
undefined, and `in_equilibrium` is deliberately asymmetric: failing to reject is
not evidence of equilibrium, particularly in a small sample. No source in the
committed dataset reports genotype counts, so the test currently stands ready
rather than running — which is itself worth stating, since a reader might
otherwise assume it had been applied.

### Monte Carlo cohorts

100,000 synthetic patients per cohort, each locus drawn as `Binomial(2, q)` into
an `int8` genotype code, with a per-cohort generator seeded from
`[seed, cohort_index]` so a cohort's draw does not depend on the order cohorts
were simulated in.

The **analytic** Hardy–Weinberg probability is the published figure; the
simulated rate is reported beside it as a cross-check, and a test asserts the
two agree to within Monte Carlo error. Publishing the simulated value would make
the table jitter with the number of synthetic patients.

The simulation earns its place at the regimen level, not the locus level: only a
per-patient count can tell you how many patients carry *at least one* actionable
genotype across several drugs without double-counting.

### Confidence intervals

A percentile bootstrap over the **source allele counts** — resampling
`Binomial(sample_size_2n, q)` — not over simulation noise. The quantity being
estimated is the population frequency, and its uncertainty comes from how many
chromosomes the publisher actually typed. Where a publisher recorded no sample
size, the interval is `(0, 1)` and `ci_method` says
`uninformative_no_source_sample_size`: a locus of unknown precision is reported
as such rather than given a narrow interval it has not earned.

#### Why the bootstrap resamples source allele counts

The alternative — bootstrapping the 100,000 simulated patients — would answer the
wrong question. Monte Carlo noise is an artefact of *this run*: it shrinks as
`n_patients_per_cohort` grows and vanishes entirely in the analytic limit, so an
interval built from it would narrow by simply simulating more patients, which
tells a reader nothing about the population.

The real uncertainty is in the **input frequency**. A frequency of 0.12 measured
on 2n = 100 chromosomes and the same 0.12 measured on 2n = 10,000 are not equally
trustworthy, and resampling `Binomial(2n, q)` is what distinguishes them. A test
asserts the interval narrows as `sample_size_2n` grows, and another checks its
width tracks the binomial standard error.

This also makes the missing-sample-size case honest. A publisher who reports a
frequency without a denominator has given no basis for any interval, so the
pipeline reports `(0, 1)` and labels the method, rather than inventing a
plausible-looking width.

### Two measures of the gap

Both are published, because each misleads alone:

- **Absolute gap** `P_MY − P_EUR`, in percentage points — what drives
  population-level screening value.
- **Risk ratio** `P_MY / P_EUR` — how *unlike* the guideline-derivation
  population a Malaysian cohort is at that locus. Infinite where the allele is
  absent from the European reference, which is a finding, not a defect.

---

## 3. Layer 2 — polypharmacy

For a regimen, the naive estimate is the independent product:

```
P(at least one) = 1 − ∏(1 − pᵢ)
```

That formula **double-counts** whenever two drugs depend on the same locus. The
reported figure is instead **empirical**: each synthetic patient is counted once
if any of the regimen's loci is actionable for them. The naive product is kept
as a comparison column so the size of the correction is visible rather than
asserted, and a closed-form union over the locus set cross-checks the empirical
count.

**A shared gene is not a shared locus.** Clopidogrel and omeprazole both read
CYP2C19 — one gene, one locus — and the naive estimate overstates their joint
risk by about 0.20 on the sample data, 31% of itself. Allopurinol and
carbamazepine both read HLA-B, but at `B*58:01` and `B*15:02` respectively:
different alleles, modelled as independent loci, so their risks genuinely do
multiply and no correction is due. The engine exposes both groupings and drives
the arithmetic off loci only.

Drugs with no pharmacogenomic evidence contribute exactly `0.0` and are
**listed**, never dropped: dropping them would turn "we have no information"
into something indistinguishable from "this drug is safe".

---

## 4. Layer 3 — the actionability classifier

The unit is the **variant–drug pair**, across evidence levels 1A to 4, because
the low-evidence rows are the negative class.

`clinical_actionable = 1` when the PharmGKB level is 1A/1B, **or** the CPIC level
is A/B, **or** a regulator's label carries a testing or dosing flag.

### Leakage

The label is a deterministic function of evidence level, so **every column
encoding evidence level is the label in disguise**. `pharmgkb_level`,
`cpic_level`, `is_primary_evidence` and the derived targets are excluded from
every feature matrix, and the exclusion is enforced by an assertion that matches
on prefix, so a one-hot `pharmgkb_level_1A` is caught too.

`n_publications` is the borderline case: PharmGKB assigns its level partly on
publication count. It is excluded from the primary model and admitted only by a
separately reported **leakage-audit model**, alongside the label flags. On the
sample data those features are worth **+0.23 to +0.29 PR-AUC** (primary
0.64–0.69, audit 0.92–0.93). A reader shown only the audit figure would conclude
the model had learned biology; it had learned to read the evidence level.

### Features, folds and calibration

Features: phenotype category, pathway class, CPIC allele function and ATC group
(one-hot); `delta_af` and its derivatives; the sub-population spread; the
provenance imputation flag; HLA and CYP indicators; and per-drug/per-gene
annotation counts. A gene with no frequency row gets **`NaN`, never `0.0`** —
zero asserts the allele is absent, which is a measurement.

All imputation happens **inside** the scikit-learn `Pipeline`, so each fold's
median is computed from that fold's training rows only.

Folds are `StratifiedGroupKFold` grouped by **gene**: without that, four HLA-B
rows in training teach the model that HLA-B is actionable and the fifth is then
"predicted" correctly, making every metric a measure of gene recall.

**PR-AUC leads**, because the actionable class is the minority and ROC-AUC on an
imbalanced target flatters a model that is merely confident about easy
negatives. The calibrator is chosen by out-of-fold Brier score; where no
calibrator improves on the raw model, the model card records that rather than
implying an improvement that did not happen.

SHAP explains the first of the five calibration folds, in the **log-odds of the
uncalibrated** model. The calibration map is monotone, so the sign and ordering
of the contributions carry over; the magnitudes do not.

---

## 5. Layer 4 — the National Screening Priority Index

```
Priority Index = P_MY × W_sev × Prev_MY
```

Three different kinds of quantity, deliberately kept distinguishable:

- `P_MY` — a **measurement** (as measured as a proxy allows), carrying a
  bootstrap interval, weighted across the three cohorts by census population
  share.
- `W_sev` — a **judgement** on a 1–5 ordinal scale, with no interval at all.
- `Prev_MY` — a **published statistic**, sourced or absent, never estimated.

The interval on the index propagates `P_MY` only; the weights' uncertainty is
addressed by the stability scan instead.

### Two refusals

`weighted_national_risk` **raises** when the census shares are null. Equal ethnic
shares are not a conservative default but a fabricated demography: Malaysia's
distribution is roughly 58 / 23 / 7 per cent, so equal thirds would overstate
the Indian contribution more than threefold on an index meant to direct public
money.

`estimated_affected_patients` is **NaN** while `policy.adult_population` is
unsourced. It is the number a hospital administrator wants most, which is
exactly why it is not invented.

### Rank stability

The severity weights are the one input with no empirical backing, so the ranking
is only defensible if it survives them moving. Every corner of a ±25% box around
the six weights is enumerated — 2⁶ = 64 scenarios, **exhaustive rather than
sampled**, so the figure is exact and needs no seed. On the sample data all five
top-ranked pairs hold the top five in all 64 scenarios and no pair moves more
than two places.

### What the index is for, and is not

Prevalence routinely outranks severity. On the sample data simvastatin–SLCO1B1
ranks first on the second-lowest severity weight, while carbamazepine–HLA-B — the
highest-severity pair, and the one regional screening advisories exist for —
ranks sixth, because its indicated disease is ~48× rarer.

That is correct for a **population** index: it answers *where does a screening
ringgit buy the most expected benefit across the population*. It is wrong for a
bedside decision, where the catastrophic-but-rare pair should come first. A
clinical decision support tool would rank these in the opposite order and should.

---

## 6. Reproducibility

Global seed **42**, set in `config.yaml` and threaded explicitly through every
NumPy generator and every estimator. No module calls a module-level
`numpy.random` function. Tables are sorted before writing, Parquet compression is
pinned, and line endings are normalised, so two runs of the same command on the
same inputs produce **byte-identical** output. Every stage writes a run manifest
recording the git commit, the config hash, the seed, input SHA-256 digests and
library versions.

Model artefacts are the exception: a pickle embeds library versions and memory
layout, so the reproducibility proof covers the metrics tables and the model
card rather than the `.joblib` bytes.

---

## 7. Limitations

1. **Proxy frequencies.** Every autosomal Malaysian frequency is a continental
   proxy. The bootstrap propagates the proxy's sampling error, not the extra
   uncertainty of using a proxy at all. That extra uncertainty is unquantified.
2. **Populations with no data at all.** Orang Asli and the indigenous
   populations of Sabah and Sarawak have no pharmacogenomic frequency data in
   any public database this project can read. They are absent from every figure —
   not because their risk is low, but because nobody has measured it. Closing
   that gap needs primary sequencing, not better analysis.
3. **Severity weights are an opinion.** Mitigated by the exhaustive stability
   scan, not eliminated by it.
4. **Hardy–Weinberg assumes random mating** within each cohort, which
   consanguinity and population substructure violate to an unknown degree.
5. **Prescription patterns are modelled, not observed.** The canonical regimens
   are curated from clinical practice, not drawn from dispensing records.
6. **A missing prevalence or denominator stops a number being produced.** The
   pipeline reports the gap rather than filling it, so several cells a reader
   might want are deliberately empty.
