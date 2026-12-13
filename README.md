# MyPGx Risk Predictor

> **Research Disclaimer:** MyPGx Risk Predictor is an independent bioinformatics and data science research prototype developed strictly for educational, public health awareness, and methodological exploration purposes. All risk scores and simulations are experimental statistical estimates and do not constitute medical advice. Patients must never alter or discontinue prescribed medications without consulting a licensed physician or pharmacist.

Drug dosing guidelines come overwhelmingly from European-ancestry cohorts, while
allele frequencies at the genes that metabolise those drugs differ substantially
in Southeast Asian populations. MyPGx Risk Predictor quantifies that gap at
population level for Malaysia's three largest ethnic groups, prices it against
disease prevalence to produce a national screening priority ranking, and refuses
to invent any number it cannot source.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Licence](https://img.shields.io/badge/licence-MIT-green)
![Tests](https://img.shields.io/badge/tests-808%20passed-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-95%25-brightgreen)
![Statistical core](https://img.shields.io/badge/simulation%20%7C%20polypharmacy%20%7C%20policy-98%25%20%7C%2099%25%20%7C%2099%25-brightgreen)
![Reproducibility](https://img.shields.io/badge/two--run%20SHA--256-byte--identical-brightgreen)
![Docker](https://img.shields.io/badge/docker-written%2C%20not%20yet%20run-lightgrey)

> **Every figure in this README was produced from the committed *synthetic*
> sample dataset.** They demonstrate the method, not Malaysia. See
> [Using real data](#7-using-real-data).

---

## 1. The problem

Modern drug dosing guidelines come overwhelmingly from clinical trials in
European-ancestry cohorts. Allele frequencies at pharmacogenes differ
substantially in Southeast Asian populations, so guideline-default prescribing
can systematically mis-dose Malaysian patients or expose them to severe
hypersensitivity reactions. Malaysia has no routine pre-emptive pharmacogenomic
screening, so this gap is invisible in practice.

| Drug & indication | Target gene / allele | Clinical impact in variant carriers | Malaysian population context |
|---|---|---|---|
| Clopidogrel (antiplatelet / cardiac) | `CYP2C19` (\*2, \*3) | Impaired drug activation — poor or intermediate metaboliser — raising risk of recurrent heart attack or stroke | Loss-of-function allele frequencies substantially higher in Southeast Asia than in European cohorts |
| Allopurinol (gout therapy) | `HLA-B*58:01` | Severe cutaneous adverse reactions (SJS / TEN) with high mortality | Markedly elevated prevalence among Malaysian Chinese and Malay populations vs Western averages |
| Carbamazepine (epilepsy / neuropathic pain) | `HLA-B*15:02` | Life-threatening SJS / TEN requiring burn-unit care | One of the most critical pre-prescription screening markers across Southeast Asia |
| Warfarin (anticoagulant) | `VKORC1`, `CYP2C9` | Heightened dose sensitivity; Western starting doses raise internal bleeding risk | Majority of Asian patients require lower maintenance doses than European reference guidelines |
| Omeprazole / PPIs (gastric / GERD) | `CYP2C19` | Altered clearance affecting ulcer healing and *H. pylori* eradication | Widely prescribed in community clinics without metabolic profiling |

`SLCO1B1` (simvastatin, myopathy risk) is carried as a fifth gene in the
frequency and simulation layers, because statins are heavily co-prescribed in the
chronic-disease regimens the polypharmacy engine models.

The curated table lives in
[`data/seed/seed_gene_drug_pairs.csv`](data/seed/seed_gene_drug_pairs.csv), one
row per pair, with the clinical rationale for each severity weight beside it in
[`data/seed/severity_weights.csv`](data/seed/severity_weights.csv).

---

## 2. The four deliverables

### 2.1 Malaysia versus Europe risk gap

Population risk probability per drug and cohort, with percentile-bootstrap
intervals resampled from the publishers' own allele counts, against the European
reference.

![Risk gap by drug and cohort](docs/figures/risk_gap.png)

![Risk ratio forest plot](docs/figures/risk_ratio_forest.png)

### 2.2 Polypharmacy risk engine

The probability that a patient on a real chronic-disease regimen carries **at
least one** actionable gene–drug interaction — counting each synthetic patient
once, rather than multiplying per-drug probabilities that share a locus.

![Marginal contribution of each drug in the post-PCI regimen](docs/figures/polypharmacy_waterfall.png)

### 2.3 Clinical actionability classifier

Four models benchmarked under **gene-grouped** cross-validation, with a
deliberately separate leakage-audit model that admits the label-derived features
so the difference is visible rather than hidden.

![Precision-recall curves, out of fold](docs/figures/pr_curves.png)

![Mean absolute SHAP by feature](docs/figures/shap_bar.png)

### 2.4 National Screening Priority Index

`P_MY × W_sev × Prev_MY`, ranked, with every factor published beside the score
and the ranking's stability under a ±25% perturbation of every severity weight.

![Ranked National Screening Priority Index](docs/figures/priority_index.png)

---

## 3. Architecture

```mermaid
flowchart TB
    subgraph SRC["Manual downloads — no scraping, ever"]
        PGKB[PharmGKB<br/>annotations, evidence levels]
        CPIC[CPIC<br/>pairs, allele functions]
        AFND[AFND<br/>Malaysian HLA-B]
        GNOMAD[gnomAD<br/>EAS / SAS / NFE]
        DOSM[OpenDOSM / NHMS<br/>prevalence, census]
    end

    subgraph L0["Layer 0 — ETL"]
        CHECK[check-data<br/>checksums + schemas]
        NORM[normalise drugs,<br/>genes, alleles]
        HARM[harmonise + impute<br/>provenance on every row]
        WH[(DuckDB + Parquet<br/>warehouse)]
    end

    subgraph L1["Layer 1 — population genetics"]
        HWE[Hardy–Weinberg<br/>per-gene risk models]
        MC[Monte Carlo<br/>100k patients × 4 cohorts]
        BOOT[Bootstrap CIs<br/>over source allele counts]
        GAP[["Deliverable 1<br/>risk gap"]]
    end

    subgraph L2["Layer 2 — clinical reasoning"]
        POLY[Polypharmacy engine<br/>shared-locus correction]
        ML[LogReg · RF · LightGBM · XGBoost<br/>gene-grouped CV]
        SHAP[SHAP global + local]
        D2[["Deliverable 2<br/>regimen risk"]]
        D3[["Deliverable 3<br/>actionability model"]]
    end

    subgraph L3["Layer 3 — policy"]
        PRIOR[Priority index<br/>P_MY × W_sev × Prev_MY]
        SENS[Rank stability<br/>64 exhaustive corners]
        D4[["Deliverable 4<br/>screening priorities"]]
    end

    subgraph OUT["Surfaces"]
        API[FastAPI<br/>:8000 · /docs]
        APP[Streamlit<br/>:8501 · 5 pages]
    end

    PGKB & CPIC & AFND & GNOMAD & DOSM --> CHECK --> NORM --> HARM --> WH
    WH --> HWE --> MC --> BOOT --> GAP
    WH --> POLY --> D2
    WH --> ML --> SHAP --> D3
    MC --> POLY
    GAP --> PRIOR
    DOSM --> PRIOR --> SENS --> D4
    GAP & D2 & D3 & D4 --> API
    GAP & D2 & D3 & D4 --> APP
```

---

## 4. Quickstart — zero downloads

```bash
git clone <this-repo> && cd mypgx-risk-predictor

make install          # or:  .\make.ps1 install   (Windows, no GNU make needed)
make all              # the whole pipeline, end to end
make api              # FastAPI on :8000  -> http://127.0.0.1:8000/docs
make app              # Streamlit on :8501
```

**This works on a fresh clone with no downloads of any kind**, because
`data/sample/` and `data/seed/` are committed. The pipeline runs in
`data_mode: sample` and completes in well under the five-minute budget:

```
check-data: 30 input file(s) verified (mode=sample)

STAGE TIMINGS
  etl              0.75s
  simulate         0.51s
  polypharmacy     0.54s
  train           13.59s
  explain          4.81s
  policy           2.36s
  TOTAL           22.56s

all: OK in 22.56s - the warehouse and all four deliverables are built.
Every number produced by this run is SYNTHETIC.
```

**Every number that run produces is synthetic.** The sample rows carry
`source = SYNTHETIC_SAMPLE`, `is_imputed = true` and a deliberately invalid
`source_url`, so a synthetic figure can never be mistaken for a citation, and
the CLI, the API, the dashboard and every chart say so.

### Docker — written, reviewed, **not yet run**

> **This path is unverified.** Docker was not available on the machine the
> project was built on, so `docker compose up` has never been executed. The
> local path above (`make install && make all`) *is* verified, end to end, and is
> the one to use if you want a result today.

```bash
docker compose up -d --build           # or: make docker
curl -s localhost:8000/health          # expect {"status":"ok","data_mode":"sample",...}
curl -sI localhost:8501 | head -1      # expect HTTP/1.1 200 OK
docker compose down -v                 # or: make docker-down
```

Three services: `pipeline` runs `mypgx all` into two named volumes and exits,
then `api` and `app` mount those volumes **read-only** and serve. Both ports are
published on the loopback interface only. The image is multi-stage, runs as a
non-root user, and healthchecks against the API's own `/health`.

What **is** verified, by tests in
[`tests/test_packaging.py`](tests/test_packaging.py): the compose file parses and
declares those services, ports, read-only mounts, healthchecks and dependency
ordering; the Dockerfile is multi-stage with no build toolchain in the runtime
layer, switches to a non-root user before `CMD`, installs from
`requirements.lock.txt` with `--no-deps` so no pin can be lifted, and
healthchecks an endpoint that exists and is served by the app its `CMD` starts;
`.dockerignore` excludes `.env` and the generated artifacts while keeping the
committed inputs that make a zero-download container possible.

What is **not** verified: that the image builds, and that the three services come
up in order with their healthchecks passing. If you run it and it works, or
doesn't, that section of `docs/assumptions.md` (A10.4) is the place to correct.

---

## 5. Repository map

```
config.yaml                  Single source of truth — every path, parameter, weight and gene list
src/mypgx/
  config.py                  Typed config loader, seed management, env overrides
  constants.py               Enums: risk models, genotype codes, evidence levels, pathway classes
  schemas.py                 16 pandera schemas; provenance columns are non-nullable by design
  etl/                       Manual-download verification, loaders, normalisation, warehouse
  simulation/                Hardy–Weinberg, Monte Carlo cohorts, bootstrap, risk gap
  polypharmacy/              Canonical regimens and the shared-locus correction engine
  modeling/                  Labels, features, training, evaluation, SHAP
  policy/                    The National Screening Priority Index and its stability scan
  api/                       FastAPI app, pydantic contracts, routers
  viz/charts.py              Every Plotly figure, shared by the API, the app and this README
app/                         Streamlit entry point, five pages, shared components
data/
  raw/README.md              Manual download instructions — what to fetch, from where, under what licence
  seed/                      Committed curated tables: gene–drug pairs, severity weights, synonyms, regimens
  sample/                    Committed SYNTHETIC stand-ins, mirroring data/raw exactly
docs/                        Methodology, provenance, assumptions, disclaimer, progress, figures
tests/                       808 tests, including the two-run reproducibility proof
Dockerfile, docker-compose.yml
```

---

## 6. Methodology summary

Full derivations, including where each assumption fails, are in
[`docs/methodology.md`](docs/methodology.md). Every judgement call is recorded in
[`docs/assumptions.md`](docs/assumptions.md), numbered by phase.

### Hardy–Weinberg

For a locus with risk-allele frequency $q$ and $p = 1 - q$:

$$P(\text{wildtype}) = p^2 \qquad P(\text{heterozygote}) = 2pq \qquad P(\text{homozygote}) = q^2$$

Three risk models, assigned **per gene in `config.yaml`** and never hard-coded:

| Model | Probability | Applied to |
|---|---|---|
| `recessive` | $q^2$ | two defective copies required |
| `dominant_carrier` | $2pq + q^2 = 1 - p^2$ | one copy suffices — **HLA-B** |
| `additive_intermediate` | $q^2 + w \cdot 2pq$ | dose-response — CYP2C19, CYP2C9, VKORC1, SLCO1B1 |

$w = 0.5$ encodes "an intermediate metaboliser carries roughly half the
actionable risk of a poor metaboliser" — an explicit modelling choice, not a
measurement.

Where a gene has several loss-of-function alleles their frequencies are summed
into one $q_{\text{LoF}}$, and the sum is **guarded**: a total above 1 means the
same variant was counted twice under two spellings. That guard caught a real
defect on its first execution — gnomAD spells the VKORC1 promoter variant
`-1639G>A` where CPIC writes `-1639A`.

### Polypharmacy

The naive independent estimate is

$$P_{\text{naive}} = 1 - \prod_i (1 - p_i)$$

which **double-counts** whenever two drugs depend on the same locus. The reported
figure is empirical: each of 100,000 synthetic patients is counted once if any of
the regimen's loci is actionable for them. The correction is

$$\Delta = P_{\text{naive}} - P(\text{at least one})$$

A **shared gene is not a shared locus.** Clopidogrel and omeprazole both read
CYP2C19 — one locus — and $\Delta = 0.203$, 31% of the naive estimate.
Allopurinol and carbamazepine both read HLA-B but at `B*58:01` and `B*15:02`:
different alleles, modelled as independent loci, so their risks genuinely do
multiply and $\Delta \approx 0$.

### Priority index

$$\text{Priority Index} = P_{MY} \times W_{sev} \times \text{Prev}_{MY}$$

$P_{MY}$ is a measurement with a bootstrap interval, $W_{sev}$ a judgement with
no interval at all, $\text{Prev}_{MY}$ a published statistic. All three are
published beside the score so the index can be re-derived from its parts, and
the interval propagates $P_{MY}$ only.

### Three methodological choices worth stating

- **The bootstrap resamples source allele counts**, $\text{Binomial}(2n, q)$, not
  simulation draws. The quantity being estimated is a population frequency, and
  its uncertainty comes from how many chromosomes the publisher actually typed.
  Where no sample size was recorded, the interval is $(0, 1)$ and `ci_method`
  says `uninformative_no_source_sample_size`.
- **Cross-validation folds are grouped by gene.** Without that, four HLA-B rows
  in training teach the model that HLA-B is actionable and the fifth is then
  "predicted" correctly — every metric becomes a measure of gene recall.
- **PR-AUC is the primary metric**, because the actionable class is the minority
  and ROC-AUC on an imbalanced target flatters a model that is merely confident
  about the easy negatives.

---

## 7. Using real data

1. Follow [`data/raw/README.md`](data/raw/README.md): it names the exact download
   page, filename, licence and columns consumed for every source. **No module in
   this project fetches research data over HTTP** — the only automation around
   raw data is checksum verification and schema validation of files already on
   disk.
2. Record each download in `data/raw/provenance.csv` with its sample-set name,
   sample size and retrieval date.
3. Set `data_mode: real` in `config.yaml` (or `MYPGX_DATA_MODE=real`).
4. `mypgx check-data` — exits 1 and names every missing file until the set is
   complete.
5. Fill `cohorts.population_shares` and `policy.adult_population` from DOSM. Both
   ship as `null` on purpose: the priority index **raises** rather than assume
   equal ethnic shares, and the estimated patient count stays `NaN` rather than
   be invented.

---

## 8. Results summary

> **All figures below come from the committed synthetic sample dataset.** They
> demonstrate the method. They are not estimates of Malaysian population risk.

### 8.1 Risk gap — the seed pairs (synthetic sample data)

| Drug | Gene / allele | Cohort | P(actionable) | 95% CI | European | Gap (pp) | Ratio |
|---|---|---|---|---|---|---|---|
| Carbamazepine | `HLA-B*15:02` | Malay | 0.157 | 0.122 – 0.199 | 0.0018 | **+15.5** | **87.4×** |
| Carbamazepine | `HLA-B*15:02` | Chinese | 0.118 | 0.080 – 0.154 | 0.0018 | +11.6 | 65.7× |
| Allopurinol | `HLA-B*58:01` | Chinese | 0.215 | 0.168 – 0.260 | 0.022 | **+19.3** | 9.8× |
| Clopidogrel | `CYP2C19 *2/*3` | Malay | 0.372 | 0.359 – 0.388 | 0.152 | **+22.0** | 2.4× |
| Warfarin | `VKORC1 -1639A` | Malay | 0.890 | 0.882 – 0.898 | 0.390 | **+50.0** | 2.3× |
| Warfarin | `CYP2C9 *2/*3` | Malay | 0.037 | 0.027 – 0.047 | 0.202 | −16.5 | 0.18× |
| Simvastatin | `SLCO1B1 *5` | Indian | 0.035 | 0.030 – 0.040 | 0.160 | −12.5 | 0.22× |

Negative gaps are reported as prominently as positive ones. A cohort at *lower*
risk than the European reference at a locus is a finding about that locus, not a
result to be filtered out.

### 8.2 Polypharmacy — Malay cohort (synthetic sample data)

| Regimen | Drugs | P(≥1 actionable) | Naive product | Correction | Shared locus |
|---|---|---|---|---|---|
| `atrial_fibrillation_heart_failure` | 4 | 0.908 | 0.908 | +0.0001 | — |
| `post_pci_secondary_prevention` | 5 | **0.455** | 0.658 | **+0.203** | CYP2C19: clopidogrel + omeprazole |
| `t2dm_ihd_reflux` | 5 | 0.455 | 0.658 | +0.203 | CYP2C19: clopidogrel + pantoprazole |
| `gastroprotected_antiplatelet` | 3 | 0.373 | 0.607 | **+0.234** | CYP2C19: clopidogrel + omeprazole |
| `epilepsy_with_gout` | 3 | 0.224 | 0.224 | +0.0002 | — (shared *gene* HLA-B only) |
| `t2dm_hypertension_dyslipidaemia` | 4 | 0.130 | 0.130 | ~0 | — |

All 12 shared-locus rows across the four cohorts carry a correction ≥ 0.109; all
24 others have |correction| ≤ 0.001.

### 8.3 Model benchmark — gene-grouped CV, 5 folds × 2 repeats (synthetic sample data)

| Model | Feature set | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|
| Logistic regression | **primary** | 0.601 | **0.688 ± 0.103** | 0.291 |
| Random forest | primary | 0.601 | 0.680 ± 0.096 | 0.240 |
| XGBoost | primary | 0.627 | 0.666 ± 0.066 | 0.248 |
| LightGBM | primary | 0.553 | 0.643 ± 0.031 | 0.332 |
| LightGBM | *leakage audit* | 0.900 | *0.929 ± 0.035* | 0.151 |
| Random forest | *leakage audit* | 0.885 | *0.923 ± 0.033* | 0.128 |

**The audit features are worth +0.23 to +0.29 PR-AUC.** The label is derived from
evidence level, and publication counts and regulator label flags encode it, so
that gain is the model reading its own target. The primary model's honest
PR-AUC — 0.64 to 0.69, with ROC-AUC barely above chance — is the number to quote.
Calibration lowered the selected model's out-of-fold Brier score from 0.291 to
0.243.

### 8.4 Screening priorities and rank stability (synthetic sample data)

| Rank | Drug | Gene | P_MY | W_sev | Prev_MY | Index | Score | Stays in top 5 |
|---|---|---|---|---|---|---|---|---|
| 1 | Simvastatin | SLCO1B1 | 0.123 | 3.5 | 0.382 | 0.1642 | 100.0 | 64/64 |
| 2 | Omeprazole | CYP2C19 | 0.371 | 2.0 | 0.137 | 0.1017 | 61.3 | 64/64 |
| 3 | Clopidogrel | CYP2C19 | 0.371 | 4.0 | 0.062 | 0.0921 | 55.4 | 64/64 |
| 4 | Warfarin | VKORC1 | 0.833 | 4.5 | 0.013 | 0.0487 | 28.5 | 64/64 |
| 5 | Allopurinol | HLA-B | 0.116 | 5.0 | 0.029 | 0.0168 | 8.8 | 64/64 |
| 6 | Carbamazepine | HLA-B | 0.139 | 5.0 | 0.008 | 0.0056 | 1.8 | 0/64 |
| 7 | Warfarin | CYP2C9 | 0.045 | 4.5 | 0.013 | 0.0026 | 0.0 | 0/64 |

**Top-5 stability: 5 of 5.** Every corner of a ±25% box around the six severity
weights was enumerated — 2⁶ = 64 scenarios, exhaustive rather than sampled, so
the figure is exact and involves no random draws. No pair's rank moves by more
than two places, so the ranking is a property of the frequencies and prevalences
rather than of the curator's severity judgement.

Seven of twenty pairs are scored; the other thirteen are reported in
`priority_index_missing_prevalence.csv` with the reason against each. None is
assigned a default severity or a guessed prevalence.

**Prevalence outranks severity, and that is intended.** Simvastatin–SLCO1B1 ranks
first on the *second-lowest* severity weight, while carbamazepine–HLA-B\*15:02 —
the highest-severity pair, and the one regional screening advisories exist for —
ranks sixth, because its indicated disease is ~48× rarer. A population index
answers *where does a screening ringgit buy the most expected benefit*; a
clinical decision support tool would rank these in the opposite order, and
should.

---

## 9. Reproducibility

Global seed **42**, set in `config.yaml` and threaded explicitly through every
`numpy.random.Generator` and every estimator. No module calls a module-level
`numpy.random` function. Boosters run single-threaded, because multi-threaded
histogram construction reorders floating-point accumulation. Tables are sorted
before writing, Parquet compression is pinned, and line endings are normalised
via `.gitattributes`.

Every stage writes a run manifest recording the git commit, the config hash, the
seed, the SHA-256 of every input file and the version of every library, so a
figure can be traced to the parameters that produced it.

**This is proved, not asserted.** `tests/test_reproducibility.py` runs all six
stages **twice**, into two separate temporary directories, and compares the
SHA-256 of every Parquet and CSV artifact:

```
17 passed in 54.24s
```

Byte equality is a far stronger claim than "the numbers agree to six decimal
places": it rules out unsorted `groupby` output, dict-ordering dependence, an
unseeded generator and a stray timestamp, each of which would leave the numbers
identical while making the artifacts unreproducible. Model pickles, the DuckDB
file and PNG figures are excluded for reasons given in `docs/assumptions.md`
A9.1 — their *content* is compared instead. One test reruns under a different
seed and **requires the output to change**, so the proof can fail.

Dependencies are pinned exactly in
[`requirements.lock.txt`](requirements.lock.txt); `requirements.txt` carries the
direct dependencies with lower bounds.

### Test suite

```bash
ruff check . && mypy src/mypgx && pytest -q --cov=src/mypgx --cov-report=term-missing
make coverage          # or .\make.ps1 coverage — enforces the per-package gates
```

**808 tests, zero failures, zero skips.** Coverage is **95% overall** against an
85% gate, and the statistical core is held to a stricter 95%: `simulation/` 98%,
`polypharmacy/` 99%, `policy/` 99%.

---

## 10. Privacy boundary

The API returns **population statistics, never an individual genetic
diagnosis**. There is no patient identifier anywhere in the schema, and there
cannot be one: every request model sets `extra="forbid"`, so a client posting
`patient_id`, `ic_number`, `dob` or `genotype` receives a **422 naming the
field** rather than a 200 with the field quietly dropped. Request bodies are
never logged, and CORS is restricted to localhost unless `.env` says otherwise.

Every 2xx response carries the research disclaimer verbatim and the `data_mode`
the figures were computed under. A middleware re-checks each outgoing body and
**fails closed with a 500** if either is missing — serving a clinical-looking
probability with its qualification stripped off is worse than serving an error.

No file in this repository contains a credential. The project requires no API
keys of any kind, and [`.env.example`](.env.example) holds placeholders only.

---

## 11. Limitations and ethics

- **Population versus individual inference.** All outputs are population-level
  statistical probabilities derived from published allele frequencies. They are
  not individual genetic diagnoses. Definitive clinical guidance requires
  laboratory genotyping of the actual patient. The system deliberately holds no
  patient identifiers and accepts no individual genotype input.
- **Hardy-Weinberg assumptions.** HWE presumes a large, randomly mating
  population with no selection, mutation or migration at the locus. Malaysia's
  population has real structure and admixture, so HWE-derived genotype
  proportions are an approximation. Where a source reports observed genotype
  counts, the chi-square test in `hardy_weinberg.py` is used to check the
  assumption and the result is reported.
- **Underrepresented sub-populations.** Open-access allele frequency data for
  Orang Asli and indigenous communities in Sabah and Sarawak remain limited in
  global repositories. The project does not model them, and that gap is
  documented as a priority for future local genomic initiatives rather than
  papered over with a proxy.
- **Imputation.** Where a Malaysian ethnic sub-group lacks a recorded frequency,
  gnomAD East Asian (Malay, Chinese) or South Asian (Indian) proxies are
  substituted, flagged `is_imputed=True` with the proxy named, and excludable
  from every view. Proxy frequencies are approximations of convenience, not
  measurements of Malaysian populations.
- **Evidence base.** Clinical risk simulations are anchored on PharmGKB evidence
  levels 1A/1B/2A/2B and CPIC levels A/B. Lower-tier annotations are retained
  only as negative examples for the machine-learning layer.
- **Severity weights are a judgement call.** The `W_sev` values in the Priority
  Index are an explicit ordinal modelling choice, not a measured quantity. The
  sensitivity analysis showing rank stability under ±25% perturbation is part of
  the result, and the app exposes the weights as live sliders.
- **Synthetic sample mode.** On a fresh clone the pipeline runs on committed
  synthetic data so that every component is verifiable without any download.
  Those figures are illustrative only and are labelled as such everywhere they
  appear.
- **Not a medical device.** This is a research and educational prototype. It has
  no regulatory clearance, no clinical validation, and no intended clinical use.

---

## 12. Roadmap and future work

The build was delivered against this six-week plan; week-by-week notes are in
[`docs/progress.md`](docs/progress.md).

| Week | Phase | Milestones | Status |
|---|---|---|---|
| 1 | 0–2 | Scaffold, config, seed 42. Manual download instructions. Committed synthetic sample dataset. Loaders, drug-name normalisation, evidence flagging, DuckDB + Parquet warehouse. | ✅ |
| 2 | 3 | Hardy-Weinberg with per-gene risk models. 100,000-patient Monte Carlo per cohort. 1,000-iteration bootstrap CIs over source allele counts. Risk-gap tables and charts. | ✅ |
| 3 | 4 + 6 | Polypharmacy engine with empirical joint probabilities and the naive-comparison column. Prevalence integration, Screening Priority Index, severity-weight sensitivity analysis. | ✅ |
| 4 | 5 | Variant–drug feature matrix with the leakage audit. Four-model benchmark under gene-grouped CV. ROC-AUC, PR-AUC, Brier, calibration. SHAP global and local. | ✅ |
| 5 | 7–8 | FastAPI with provenance and disclaimer in every response. Five-page Streamlit dashboard with live severity sliders and the synthetic-data banner. | ✅ |
| 6 | 9–10 | Full pytest suite including the reproducibility proof, ≥85% coverage, ruff + mypy clean. Docker multi-stage build. README, methodology, provenance and assumptions docs. | ✅ |

### Future work

1. **Primary sequencing for the populations with no data.** The Orang Asli and
   Sabah/Sarawak gap cannot be closed by better analysis; it needs measurement.
2. **Observed genotype counts** where publishers report them, so the
   Hardy-Weinberg chi-square test runs on real data rather than standing ready.
3. **Quantifying proxy uncertainty.** The bootstrap propagates the proxy's own
   sampling error, not the error of using a proxy at all. A hierarchical model
   over related populations could put an interval on that second term.
4. **Dispensing-record regimens** in place of curated ones, to replace a
   clinically-plausible prescription model with an observed one.
5. **Prospective validation** against genotyped Malaysian cohorts, which is the
   only thing that would turn any of this from a method into evidence.

---

## 13. Citations and attribution

Each source is used under its own licence. Attribution is reproduced here as
each requires, and in full with retrieval dates in
[`docs/data_provenance.md`](docs/data_provenance.md).

- **PharmGKB** — Whirl-Carrillo M, Huddart R, Gong L, Sangkuhl K, Thorn CF,
  Whaley R, Klein TE. "An Evidence-Based Framework for Evaluating
  Pharmacogenomics Knowledge for Personalized Medicine." *Clinical Pharmacology
  & Therapeutics* (2021). PharmGKB data are made available under the **Creative
  Commons Attribution-ShareAlike 4.0 International licence (CC BY-SA 4.0)**;
  <https://www.pharmgkb.org>. Any redistribution of derived data must carry the
  same licence.
- **CPIC** — Clinical Pharmacogenetics Implementation Consortium guidelines and
  allele definition/frequency tables; <https://cpicpgx.org>. CPIC is funded by
  NIH and its guidelines are published in *Clinical Pharmacology & Therapeutics*;
  cite the specific gene–drug guideline used.
- **AFND** — Gonzalez-Galarza FF, McCabe A, Santos EJMD, et al. "Allele frequency
  net database (AFND) 2020 update." *Nucleic Acids Research* (2020);
  <http://www.allelefrequencies.net>. Cite the contributing study for each
  population sample set used, not AFND alone.
- **gnomAD** — Chen S, Francioli LC, Goodrich JK, et al. "A genomic mutational
  constraint map using variation in 76,156 human genomes." *Nature* (2024);
  <https://gnomad.broadinstitute.org>. Data are released under a permissive
  licence; the version and date of each extract are recorded in the provenance
  table.
- **DOSM / OpenDOSM** — Department of Statistics Malaysia, population and
  demography releases; <https://open.dosm.gov.my>.
- **NHMS** — National Health and Morbidity Survey, Institute for Public Health,
  Ministry of Health Malaysia, for disease prevalence.

> On a fresh clone **none of these sources has been contacted**. The committed
> dataset is synthetic, and the loaders read files a human placed on disk.

---

## 14. Licence

MIT for the code — see [LICENSE](LICENSE), which is the MIT text and nothing
else so that it is machine-recognisable.

Third-party **data** is a separate matter and the MIT licence does not cover it.
Several sources are **share-alike** — PharmGKB is CC BY-SA 4.0, so in
`data_mode: real` every derived table inherits it. The obligations, and what
this repository does and does not redistribute, are in [NOTICE](NOTICE), with
full citations and retrieval dates in
[`docs/data_provenance.md`](docs/data_provenance.md). Read both before
redistributing any derived table.
