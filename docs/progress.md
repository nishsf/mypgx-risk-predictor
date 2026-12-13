# Build progress

> **Research Disclaimer:** MyPGx Risk Predictor is an independent bioinformatics and data science research prototype developed strictly for educational, public health awareness, and methodological exploration purposes. All risk scores and simulations are experimental statistical estimates and do not constitute medical advice. Patients must never alter or discontinue prescribed medications without consulting a licensed physician or pharmacist.

One entry per phase, written when the phase was verified and committed. Each
records what was built, what the verification command actually printed, and — the
part worth keeping — what went wrong and what that cost.

All figures below come from the committed **synthetic** sample dataset.

---

## Week 1 — Phases 0 to 2: scaffold, inputs, warehouse

**Phase 0 — scaffold and configuration.** The directory tree, `config.yaml` as
the single source of truth, a typed config loader with `require()` for values
deliberately left null, the enum module, run manifests, and the Typer CLI with
later phases exiting 2 rather than failing obscurely.
*Verified:* ruff clean, mypy clean on 41 files, 30 config tests, seed 42 and
`data/sample` resolved. Commit `ee8271d`.

A `.gitattributes` with `* text=auto eol=lf` was added here rather than later,
because CRLF would have broken both the byte-identical reproducibility proof in
Phase 9 and the byte-identical disclaimer requirement.

**Phase 1 — manual downloads, schemas, synthetic data.** `data/raw/README.md`
naming the exact page, filename, licence and columns consumed per source; 16
pandera schemas; 27 synthetic sample files mirroring `data/raw` exactly.
*Verified:* `mypgx check-data` 30/30 files present, all schemas ok, exit 0; real
mode exits 1 naming each missing file; 56 schema tests; 802 occurrences of
`SYNTHETIC_SAMPLE` under `data/sample`. Commit `f5d71a3`.

> **A genuine data-integrity hole, found and closed here.** With a numpy
> `bool` dtype and `coerce=True`, a null `is_imputed` coerces silently to
> `False` — turning "provenance unknown" into "this is a real, non-imputed
> measurement". The first fix attempt, `pandera.typing.Bool`, maps to the same
> numpy dtype and did not help. The working fix is the pandas **nullable**
> extension dtypes (`BOOL`, `INT64`), under which a null stays `pd.NA` and is
> rejected by `nullable=False`. A parametrised test now guards every provenance
> column.

Also learned here: pandera reads only attributes declared **directly** in a
model's inner `Config` body and does not walk that class's MRO, so a shared
`class Config(_RawConfig)` base inherited nothing and `coerce` never ran on seven
schemas. The settings are now repeated literally in all 11 bodies, with a comment
recording why they cannot be factored out.

**Phase 2 — ETL and the warehouse.** Drug/gene/allele normalisation, the
PharmGKB/CPIC/AFND/gnomAD loaders, harmonisation then imputation in that order,
and the DuckDB + Parquet warehouse.
*Verified:* 11 tables / 775 rows in 0.68 s; two runs into separate directories
produced identical SHA-256 for all 11 Parquet files; 1,533 primary pairs; zero
null provenance; `unmapped_drugs.csv` empty; 133 ETL tests. Commit `5cf3cef`.

> **`"malay"` is a substring of `"Malaysia"`.** The AFND cohort matcher mapped
> *every* export — "Malaysia Chinese", "Malaysia Indian" — to the **Malay**
> cohort, collapsing three ethnic groups into one. The symptom was asymmetric row
> counts (malay 28, the others 11). Fixed by preferring the mandated filename,
> then falling back to word-boundary matching on a country-stripped string.

Two smaller ones worth recording: `itertuples` renames any column whose header is
not a valid identifier, so `"Allele Frequency"` became `_3` and every lookup by
the publisher's own header silently returned `None` across all four loaders;
and blanket hyphen-splitting turned `peginterferon alfa-2a` into two tokens and
then merged distinct interferons.

---

## Week 2 — Phase 3: Hardy-Weinberg, Monte Carlo, the risk gap

Per-gene risk models from config, 100,000-patient cohorts with per-cohort seeded
streams, percentile bootstrap over source allele counts, and the risk-gap table.

*Verified:* 7 loci, 4 cohorts, 400,000 patients, 60 risk-gap rows in 0.60 s; max
|analytic − simulated| = 0.00255; CI ordering holds on all 60 rows; 124 tests.
Commit `9860142`.

> **The `combined_lof_frequency` guard caught a real bug on its first
> execution.** It raised `q_LoF = 1.781` for VKORC1, because gnomAD spells the
> promoter variant `-1639G>A` where CPIC writes `-1639A`, so Phase 2's
> de-duplication on `(gene, allele, population)` had kept **both** and the
> simulation summed them — doubling VKORC1 risk. A sum above 1 is impossible for
> mutually exclusive alleles, which is why the guard existed; without it the
> error would have propagated into every downstream deliverable looking
> plausible.

Also fixed here: the synthetic generator had taken a cross product of HLA drugs ×
HLA alleles, pairing **allopurinol with `HLA-B*15:02`** — clinically wrong, and it
made the risk-gap table look like a logic error. And a per-(drug, locus) bootstrap
gave the same locus different intervals for different drugs; each (locus, cohort)
is now bootstrapped exactly once, up front.

---

## Week 3 — Phases 4 and 6: polypharmacy and the priority index

**Phase 4 — the correlation correction.** Nine canonical Malaysian regimens,
empirical per-patient joint probabilities, the naive product kept as a comparison
column, and a closed-form union as an independent cross-check.

*Verified:* 9 regimens × 4 cohorts = 36 rows in 0.57 s; max |empirical −
analytic union| = 0.00101; all 12 shared-locus rows carry a correction ≥ 0.109;
all 24 others |correction| ≤ 0.00101; 56 tests. Commit `4e55690`.

> **A shared *gene* is not a shared *locus*.** The first implementation keyed the
> correction callout on shared genes, so it flagged `epilepsy_with_gout` —
> allopurinol plus carbamazepine — as sharing HLA-B, with a correction of
> +0.0002, and the invariant "shared-gene rows all have correction > 0" came back
> **False**. The two act at `B*58:01` and `B*15:02`: different alleles, modelled
> as independent loci, so their risks genuinely do multiply. The app would have
> announced "the naive estimate overstates the risk" where it does not. The
> result now exposes both groupings and drives the arithmetic off loci only.

**Phase 6 — the National Screening Priority Index.** `P_MY × W_sev × Prev_MY`,
the share-weighted national figure, and the rank-stability scan.

*Verified:* 7 scored pairs, 13 reported without a score, 64 exhaustive scenarios,
5 of 5 always in the top 5, in 2.33 s; `priority_index.csv` and
`priority_rank_stability.csv` byte-identical across two runs; 72 tests. Commit
`904044e`.

The two refusals here are deliberate and both are tested: the index **raises**
without census population shares, and `estimated_affected_patients` stays `NaN`
while `policy.adult_population` is unsourced.

> **Prevalence outranks severity**, and the page says so out loud.
> Simvastatin–SLCO1B1 ranks first on the second-lowest severity weight while
> carbamazepine–HLA-B\*15:02 — the highest-severity pair — ranks sixth, because
> its indicated disease is ~48× rarer. Correct for a population budget; wrong for
> a bedside decision. Both numbers stay visible so the distinction cannot be lost.

---

## Week 4 — Phase 5: the actionability classifier

Variant–drug pairs across evidence levels 1A to 4, gene-grouped
`StratifiedGroupKFold`, four models, isotonic calibration selected by out-of-fold
Brier, and SHAP.

*Verified:* 92 pairs / 47 positive / 18 features, 5 folds × 2 repeats, 12.22 s;
`model_comparison.csv` byte-identical across two runs; 8 SHAP artifacts including
all four named local waterfalls; 112 tests. Commit `f907b82`.

> **The leakage audit is the result.** The primary model scores PR-AUC
> 0.64–0.69 with ROC-AUC barely above chance. Admitting the publication count and
> the regulator label flags takes it to 0.92–0.93: **+0.23 to +0.29**. The label
> *is* a function of evidence level, and evidence level is partly a function of
> publication count, so that gain is the model reading its own target. Reporting
> only the audit figure would have been the most flattering and least honest
> thing available.

A related near-leak was excluded on the same grounds: `af_data_available` is 1
only for the five well-studied genes, so it encodes *study intensity* rather than
mechanism. For the same reason the numeric imputer runs with
`add_indicator=False` in the primary pipeline — an indicator column would have
reconstructed it.

Calibration does not always help: for the random forest neither isotonic nor
sigmoid beat the raw model on 92 rows. The calibrator is kept, because the API
publishes probabilities and a monotone map cannot reorder them, but the card
records `calibration_improves_brier: false` rather than implying otherwise.

---

## Week 5 — Phases 7 and 8: the API and the dashboard

**Phase 7 — FastAPI.** Eight endpoints, everything loaded once in the lifespan,
`extra="forbid"` on every request model, and a middleware that fails closed on a
missing disclaimer.

*Verified:* 70 tests; live `/health` returns `data_mode: "sample"` with four
cohorts and 15 warehouse tables; `/docs` returns 200; carbamazepine in the Malay
cohort returns 15.6% against a European 0.19%, a risk ratio of 83. Commit
`5f123a5`.

The privacy boundary is in the **contract**, not only the validator: one test
posts eight identifier fields and requires a 422 naming each, and a second reads
`/openapi.json` and asserts no request schema *declares* any of them. Rejecting
an identifier at runtime is good; not having a field for one in the published
contract is better.

**Phase 8 — Streamlit.** Five pages, all figures from
`mypgx.viz.charts`, live severity-weight sliders, and the synthetic-data banner
as a red error on every page.

*Verified:* `grep -L "render_disclaimer" app/pages/*.py` returns nothing; headless
startup clean; per-page warm load 0.21–0.59 s against a 3 s budget, measured with
Streamlit's own `AppTest`; 25 tests. Commit `def8778`.

> `page_header()` originally called `render_disclaimer()` for you — which made the
> acceptance grep **pass while meaning nothing**, since every page matched the
> helper's name rather than the call. They were split, and the grep is now backed
> by a test that runs each page and asserts it emits both the banner and the
> disclaimer text.

---

## Week 6 — Phases 9 and 10: proof, Docker, documentation

**Phase 9 — the test suite and the reproducibility proof.** All six stages run
twice into separate directories, with every Parquet and CSV compared by SHA-256.

*Verified at the time:* ruff clean, mypy clean, **769 passed, 0 failed, 0
skipped**; coverage 94.89% overall against an 85% gate; `simulation/` 98%, `polypharmacy/` 99%,
`policy/` 99%, all three `--fail-under=95` reports exit 0. Commit `ca526d3`.

> **The coverage gate found two real holes.** `simulation/risk_gap.py` had
> **zero** coverage — Phase 3's tests covered the statistics underneath it but
> nothing touched the table that assembles them, which is the artifact every
> downstream surface reads. `cli.py` also had zero: 188 statements with nothing
> exercising them. Chasing the last lines of `policy/priority_index.py` then
> surfaced a genuine defect, where `national_prevalence` raised `KeyError`
> instead of returning an empty frame when no indication could be resolved.

**Phase 10 — Docker, documentation, README.** Multi-stage non-root image, a
three-service compose file, the full README, and this file.

*Verified:* `mypgx all` runs the whole pipeline in **22.56 s**, well under the
five-minute budget, and exits 0; 34 packaging tests covering the disclaimer
chain, credential scan, README links and the Docker declarations; the suite
finished at **808 passed, 0 failed, 0 skipped**, 94.83% overall, with
`simulation/` 98%, `polypharmacy/` 99% and `policy/` 99%. The live `docker compose up` check could **not**
be run: Docker is not installed on the build machine. See the Phase 10 notes in
`docs/assumptions.md` (A10.4) for exactly what was and was not verified.

---

## Running totals

| | |
|---|---|
| Tests | 808 passed, 0 failed, 0 skipped |
| Coverage | 95% overall · simulation 98% · polypharmacy 99% · policy 99% |
| Full pipeline | 22.56 s on sample data |
| Lint / types | `ruff check .` and `mypy src/mypgx` clean |
| Reproducibility | every Parquet and CSV byte-identical across two runs |
