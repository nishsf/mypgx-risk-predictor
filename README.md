# MyPGx Risk Predictor

> **Research Disclaimer:** MyPGx Risk Predictor is an independent bioinformatics and data science research prototype developed strictly for educational, public health awareness, and methodological exploration purposes. All risk scores and simulations are experimental statistical estimates and do not constitute medical advice. Patients must never alter or discontinue prescribed medications without consulting a licensed physician or pharmacist.

Population-level pharmacogenomic drug-incompatibility risk analytics for
Malaysia's multi-ethnic population (Malay, Chinese, Indian), benchmarked against
European reference cohorts.

> **Build status: Phase 6 of 10 complete** (scaffold and configuration; manual
> download instructions, schemas and the synthetic sample dataset; ETL and the
> DuckDB warehouse; Hardy-Weinberg, Monte Carlo cohorts and the risk gap; the
> polypharmacy engine; the actionability classifier with SHAP; the National
> Screening Priority Index). The full README — problem statement, the four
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

## Reproducibility

Global seed **42**, set in `config.yaml` (`project.random_seed`) and threaded
explicitly through every `numpy.random.Generator` and every estimator. No module
calls `numpy.random` module-level functions. Every stage that writes artifacts
records a run manifest (git commit, config hash, seed, input SHA-256 digests,
library versions) via `mypgx.logging_utils.write_run_manifest`.

## Data

On a fresh clone the project runs in `data_mode: sample` against committed
**synthetic** data, so every component is verifiable with zero downloads — and
every number it produces is synthetic and labelled as such. Real data must be
downloaded manually by a human; see `data/raw/README.md` (Phase 1).

## Licence

MIT for the code — see [LICENSE](LICENSE). Third-party data sources carry their
own licences and attribution requirements; see `docs/data_provenance.md`.
