"""Deliverable 1: the Malaysia-versus-Europe drug-incompatibility risk gap."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Risk Gap · MyPGx", page_icon="📊", layout="wide")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from components.disclaimer import (
    page_header,
    render_disclaimer,
    render_imputation_notice,
)
from components.loaders import get_config, load_table

from mypgx.viz.charts import (
    imputation_caption,
    risk_gap_grouped_bar,
    risk_ratio_forest,
)

cfg = get_config()
page_header(
    cfg,
    "Risk Gap — Malaysia versus Europe",
    "How much more often does a Malaysian cohort carry an actionable genotype "
    "than the European population the dosing guidelines were derived from?",
)
render_disclaimer(cfg)

risk_gap = load_table(cfg, "risk_gap")
frequencies = load_table(cfg, "allele_frequencies")

if risk_gap.empty:
    st.warning("No risk-gap table yet. Run `mypgx etl && mypgx simulate`.", icon="⚠️")
    st.stop()

# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Filters")
    genes = st.multiselect(
        "Gene", sorted(risk_gap["gene"].astype(str).unique()), default=[]
    )
    drugs = st.multiselect(
        "Drug", sorted(risk_gap["drug"].astype(str).unique()), default=[]
    )
    cohorts = st.multiselect(
        "Cohort",
        sorted(risk_gap["cohort"].astype(str).unique()),
        default=sorted(risk_gap["cohort"].astype(str).unique()),
    )
    include_imputed = st.toggle(
        "Include rows resting on an imputed frequency",
        value=True,
        help=(
            "Almost every Malaysian autosomal frequency in open data is a "
            "continental proxy. Switching this off leaves very little — which is "
            "the finding this project exists to report, not a bug."
        ),
    )

filtered = risk_gap
if genes:
    filtered = filtered.loc[filtered["gene"].astype(str).isin(genes)]
if drugs:
    filtered = filtered.loc[filtered["drug"].astype(str).isin(drugs)]
if cohorts:
    filtered = filtered.loc[filtered["cohort"].astype(str).isin(cohorts)]
if not include_imputed:
    filtered = filtered.loc[~filtered["any_imputed_input"].fillna(False).astype(bool)]

if filtered.empty:
    st.warning(
        "No rows match these filters. With imputed rows excluded this is the "
        "expected result on the sample dataset: only HLA-B has named Malaysian "
        "frequencies in open data, and every autosomal figure is a continental "
        "proxy.",
        icon="⚠️",
    )
    st.stop()

# ---------------------------------------------------------------------------
# Headline numbers
# ---------------------------------------------------------------------------

widest = filtered.loc[filtered["absolute_gap"].astype(float).idxmax()]
columns = st.columns(4)
columns[0].metric("Rows shown", f"{len(filtered):,}")
columns[1].metric(
    "Largest absolute gap",
    f"{float(widest['absolute_gap_pp']):.1f} pp",
    help=f"{widest['drug']} — {widest['gene']} ({widest['cohort']})",
)
finite = filtered["risk_ratio"].astype(float)
finite = finite[finite.notna() & (finite != float("inf"))]
columns[2].metric(
    "Largest finite risk ratio",
    f"{finite.max():.1f}×" if not finite.empty else "n/a",
)
columns[3].metric(
    "Rows with an imputed input",
    f"{int(filtered['any_imputed_input'].fillna(False).sum())} / {len(filtered)}",
)

st.divider()

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

st.subheader("Risk probability by drug and cohort")
st.plotly_chart(risk_gap_grouped_bar(filtered, cfg), width="stretch")
render_imputation_notice(
    imputation_caption(frequencies, sorted(filtered["gene"].astype(str).unique()))
)

st.subheader("Risk ratio against the European reference")
st.plotly_chart(risk_ratio_forest(filtered, cfg), width="stretch")
st.caption(
    "The absolute gap and the ratio answer different questions. A 15-point gap "
    "on a commonly prescribed drug affects far more people than a 50-fold ratio "
    "on a rare one; the ratio conveys how *unlike* the guideline-derivation "
    "population a Malaysian cohort is at that locus. Both are published because "
    "quoting either alone misleads."
)

st.divider()

# ---------------------------------------------------------------------------
# Table and export
# ---------------------------------------------------------------------------

st.subheader("Full table, with provenance")
PROVENANCE_COLUMNS = [
    "gene",
    "allele_class",
    "drug",
    "indication",
    "cohort",
    "risk_model",
    "q_lof",
    "risk_prob",
    "ci_low",
    "ci_high",
    "european_risk_prob",
    "absolute_gap_pp",
    "risk_ratio",
    "any_imputed_input",
    "n_source_2n",
    "ci_method",
    "data_mode",
]
display = filtered.loc[:, [c for c in PROVENANCE_COLUMNS if c in filtered.columns]]
st.dataframe(
    display,
    width="stretch",
    hide_index=True,
    column_config={
        "risk_prob": st.column_config.NumberColumn("P(risk)", format="%.4f"),
        "absolute_gap_pp": st.column_config.NumberColumn("gap (pp)", format="%.2f"),
        "risk_ratio": st.column_config.NumberColumn("ratio", format="%.2f"),
        "any_imputed_input": st.column_config.CheckboxColumn("imputed?"),
        "n_source_2n": st.column_config.NumberColumn("source 2n"),
    },
)
st.caption(
    "`n_source_2n` is the number of chromosomes behind the frequency; a blank "
    "means the publisher recorded no sample size, which is also why that row's "
    "interval may be uninformative."
)

st.download_button(
    "Download the filtered table as CSV",
    data=display.to_csv(index=False, lineterminator="\n").encode("utf-8"),
    file_name="risk_gap_filtered.csv",
    mime="text/csv",
    help="Exactly the rows shown above, with their provenance columns.",
)
