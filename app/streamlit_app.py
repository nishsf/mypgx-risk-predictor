"""MyPGx Risk Predictor — Streamlit entry point.

Run with::

    streamlit run app/streamlit_app.py

The app reads ``data/processed/`` and ``outputs/`` directly and does **not**
require the API to be running. Set ``app.use_api: true`` in ``config.yaml`` to
route the analytical pages through the FastAPI service instead, so both
deliverables are demonstrable from one codebase.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="MyPGx Risk Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from components.disclaimer import page_header, render_disclaimer
from components.loaders import (
    api_base_url,
    api_enabled,
    get_config,
    load_table,
    table_exists,
)

cfg = get_config()

page_header(
    cfg,
    "MyPGx Risk Predictor",
    "Population-level pharmacogenomic drug-incompatibility risk for Malaysia's "
    "multi-ethnic population, benchmarked against European reference cohorts.",
)
render_disclaimer(cfg)

st.markdown(
    """
### What this is

Four questions, four pages:

1. **Risk Gap** — how much more often does a Malaysian cohort carry an
   actionable genotype than the European population the dosing guidelines were
   derived from?
2. **Polypharmacy Calculator** — across a real chronic-disease regimen, what is
   the chance of *at least one* actionable interaction, once the double-counting
   in the naive product is removed?
3. **Model Explainability** — can clinical actionability be predicted from
   population genetics alone, and which features carry the signal?
4. **Screening Priority Index** — where would a national screening programme
   spend first, and does that ranking survive the severity weights it rests on?
5. **Methods and Limitations** — every assumption, every data gap, in writing.

### What it is not

It is **not** a clinical decision support tool and it produces **no individual
genetic diagnosis**. Every figure is a population statistic. There is no patient
identifier anywhere in the schema, and the API rejects one outright rather than
ignoring it.
"""
)

st.divider()
st.subheader("Pipeline state")

STAGES: list[tuple[str, str, str]] = [
    ("gene_drug_annotations", "ETL warehouse", "mypgx etl"),
    ("risk_gap", "Risk gap (Phase 3)", "mypgx simulate"),
    ("polypharmacy_regimens", "Polypharmacy (Phase 4)", "mypgx polypharmacy"),
    ("model_comparison", "Model benchmark (Phase 5)", "mypgx train"),
    ("priority_index", "Priority index (Phase 6)", "mypgx policy"),
]

columns = st.columns(len(STAGES))
for column, (table, label, command) in zip(columns, STAGES, strict=True):
    with column:
        if table_exists(cfg, table):
            rows = len(load_table(cfg, table))
            st.metric(label, f"{rows:,} rows")
        else:
            st.metric(label, "not built")
            st.caption(f"run `{command}`")

missing = [command for table, _, command in STAGES if not table_exists(cfg, table)]
if missing:
    st.info(
        "Some pages need stages that have not been run yet. In order: "
        + " → ".join(dict.fromkeys(missing))
    )
else:
    st.success("Every pipeline stage has produced its outputs.", icon="✅")

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("Reproducibility")
    st.markdown(
        f"""
- Global seed **{cfg.seed}**, set in `config.yaml` and threaded through every
  generator and estimator.
- Config hash `{cfg.hash[:16]}…` — every run manifest records it, so a figure
  can be traced to the parameters that produced it.
- Two runs of the same command on the same inputs produce byte-identical
  output.
"""
    )
with right:
    st.subheader("Data source")
    if cfg.data_mode == "sample":
        st.markdown(
            """
Running on the **committed synthetic sample dataset**, so every component is
verifiable with zero downloads — and every number on these pages is synthetic
and labelled as such.

Real data must be downloaded manually by a human; see `data/raw/README.md`.
No module in this project fetches from PharmGKB, CPIC, AFND or gnomAD.
"""
        )
    else:
        st.markdown(
            f"Running in **{cfg.data_mode}** mode against manually downloaded "
            "sources. See the Methods page for the full provenance table."
        )

st.caption(
    "Backend: "
    + (
        f"FastAPI at {api_base_url(cfg)} (app.use_api = true)"
        if api_enabled(cfg)
        else "reading data/processed directly (app.use_api = false)"
    )
)
