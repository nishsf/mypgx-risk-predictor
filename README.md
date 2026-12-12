# MyPGx Risk Predictor

> **Research Disclaimer:** MyPGx Risk Predictor is an independent bioinformatics and data science research prototype developed strictly for educational, public health awareness, and methodological exploration purposes. All risk scores and simulations are experimental statistical estimates and do not constitute medical advice. Patients must never alter or discontinue prescribed medications without consulting a licensed physician or pharmacist.

Population-level pharmacogenomic drug-incompatibility risk analytics for
Malaysia's multi-ethnic population (Malay, Chinese, Indian), benchmarked against
European reference cohorts.

> **Build status: Phase 0 of 10 complete** (scaffold, configuration,
> reproducibility). The full README — problem statement, the four deliverables
> with figures, every formula, results, limitations and licence citations — is
> written in Phase 10. See `docs/` for the documentation that exists so far.

## Quickstart (Phase 0)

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
