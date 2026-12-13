# MyPGx Risk Predictor

> **Research Disclaimer:** MyPGx Risk Predictor is an independent bioinformatics and data science research prototype developed strictly for educational, public health awareness, and methodological exploration purposes. All risk scores and simulations are experimental statistical estimates and do not constitute medical advice. Patients must never alter or discontinue prescribed medications without consulting a licensed physician or pharmacist.

Population-level pharmacogenomic drug-incompatibility risk analytics for
Malaysia's multi-ethnic population (Malay, Chinese, Indian), benchmarked against
European reference cohorts.

> **Build status: Phase 9 of 10 complete** (scaffold and configuration; manual
> download instructions, schemas and the synthetic sample dataset; ETL and the
> DuckDB warehouse; Hardy-Weinberg, Monte Carlo cohorts and the risk gap; the
> polypharmacy engine; the actionability classifier with SHAP; the National
> Screening Priority Index; the FastAPI service; the
> Streamlit dashboard; the test suite and the reproducibility proof). The
> full README — problem statement, the four
> deliverables with figures, every formula, results, limitations and licence
> citations — is written in Phase 10. See `docs/` for the documentation that
> exists so far.

## Rank stability of the priority index

The National Screening Priority Index multiplies a measured allele frequency by
a **curated clinical severity weight** by a published disease prevalence. The
severity weights are the one input with no empirical backing, so the ranking is
only defensible if it survives them moving.

`mypgx policy` re-ranks every pair at **every corner** of a ±25% box around the
six severity weights — 2⁶ = 64 scenarios, enumerated exhaustively rather than
sampled, so the figure below is exact and involves no random draws.

> **Top-5 stability: 5 of 5.** On the committed synthetic sample set, all five
> top-ranked gene–drug pairs stay in the top five in **all 64 scenarios**
> (100% retention each), and no pair's rank moves by more than two places. The
> ranking is a property of the frequencies and prevalences, not of the
> curator's severity judgement.
>
> Per-pair stability is in `outputs/tables/priority_rank_stability.csv`. These
> numbers come from synthetic data and describe the method, not Malaysia.

## Quickstart

```bash
# Windows (no GNU make required)
.\make.ps1 install
.\make.ps1 lint
.\make.ps1 typecheck
.\make.ps1 test

# POSIX
make install && make lint && make typecheck && make test
```

Then:

```bash
mypgx info          # print the effective configuration
mypgx check-data    # verify every input file, checksums and schemas
mypgx etl           # build the Parquet + DuckDB warehouse
mypgx simulate      # Hardy-Weinberg, Monte Carlo cohorts, bootstrap, risk gap
mypgx polypharmacy  # cumulative regimen risk with the correlation correction
mypgx train         # benchmark and calibrate the actionability classifiers
mypgx explain       # SHAP global and local explanations
mypgx policy        # National Screening Priority Index and its rank stability
```

Then serve it:

```bash
uvicorn mypgx.api.main:app --reload     # read http://127.0.0.1:8000/docs
curl -s localhost:8000/health | jq .data_mode     # "sample" on a fresh clone

streamlit run app/streamlit_app.py      # the five-page dashboard on :8501
```

The dashboard reads `data/processed/` and `outputs/` directly and does **not**
need the API running. Set `app.use_api: true` to route it through the service
instead, so both deliverables are demonstrable from one codebase.

## Privacy boundary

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

## Reproducibility

Global seed **42**, set in `config.yaml` (`project.random_seed`) and threaded
explicitly through every `numpy.random.Generator` and every estimator. No module
calls `numpy.random` module-level functions. Every stage that writes artifacts
records a run manifest (git commit, config hash, seed, input SHA-256 digests,
library versions) via `mypgx.logging_utils.write_run_manifest`.

**This is proved, not asserted.** `tests/test_reproducibility.py` runs all six
pipeline stages **twice**, into two separate temporary directories, and compares
the SHA-256 of every Parquet and CSV artifact. Byte equality is a much stronger
claim than "the numbers agree to six decimal places": it rules out unsorted
`groupby` output, dict-ordering dependence, an unseeded generator and a stray
timestamp, each of which would leave the numbers the same while making the
artifacts unreproducible. Model pickles, the DuckDB file and PNG figures are
excluded for reasons stated in `docs/assumptions.md` A9.1 — their *content* is
compared instead. One test reruns under a different seed and requires the output
to change, so the proof can fail.

## Test suite

```bash
ruff check . && mypy src/mypgx && pytest -q --cov=src/mypgx --cov-report=term-missing
make coverage          # or .\make.ps1 coverage — enforces the per-package gates
```

**769 tests, zero failures, zero skips.** Coverage is **95% overall** against an
85% gate, and the statistical core is held to a stricter 95%: `simulation/` 98%,
`polypharmacy/` 99%, `policy/` 99%.

## Data

On a fresh clone the project runs in `data_mode: sample` against committed
**synthetic** data, so every component is verifiable with zero downloads — and
every number it produces is synthetic and labelled as such. Real data must be
downloaded manually by a human; see `data/raw/README.md` (Phase 1).

## Licence

MIT for the code — see [LICENSE](LICENSE). Third-party data sources carry their
own licences and attribution requirements; see `docs/data_provenance.md`.
