"""Methods, provenance, assumptions and the limitations this project cannot fix."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Methods · MyPGx", page_icon="📚", layout="wide")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from components.disclaimer import page_header, render_disclaimer
from components.loaders import get_config, load_table, load_text

cfg = get_config()
page_header(
    cfg,
    "Methods and Limitations",
    "Every formula, every assumption, and every gap in the data — in writing.",
)
render_disclaimer(cfg)

st.error(
    "**The single most important limitation.** Only AFND publishes named "
    "Malaysian allele frequencies, and only for HLA-B. Every autosomal Malaysian "
    "frequency in this project is a **continental proxy** — gnomAD East Asian for "
    "the Malay and Chinese cohorts, South Asian for the Indian cohort. The "
    "bootstrap interval propagates the proxy's own sampling error, **not** the "
    "extra uncertainty of using a proxy at all. That extra uncertainty is "
    "unquantified, and the `any_imputed_input` flag is how a reader is told.",
    icon="🧭",
)

st.warning(
    "**Who is missing from these numbers.** The cohort structure is Malay, "
    "Chinese and Indian, because that is what the open data supports. **Orang "
    "Asli** (Peninsular Malaysia's indigenous peoples) and the indigenous "
    "populations of **Sabah and Sarawak** — Kadazan-Dusun, Bajau, Iban, Bidayuh "
    "and others, together a large share of East Malaysia — have **no "
    "pharmacogenomic allele-frequency data in any public database this project "
    "can read**. They are therefore absent from every figure on every page, not "
    "because their risk is low but because nobody has measured it. Applying these "
    "cohort figures to those populations would be a category error. Closing that "
    "gap needs primary sequencing, not better analysis.",
    icon="🚨",
)

st.divider()

# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

DOCUMENTS = [
    ("Methodology", "methodology.md"),
    ("Data provenance and licences", "data_provenance.md"),
    ("Assumptions and judgement calls", "assumptions.md"),
]

tabs = st.tabs([title for title, _ in DOCUMENTS])
for tab, (_title, filename) in zip(tabs, DOCUMENTS, strict=True):
    with tab:
        st.markdown(load_text(str(cfg.root / "docs" / filename)))

st.divider()

# ---------------------------------------------------------------------------
# Provenance table
# ---------------------------------------------------------------------------

st.subheader("Every frequency in the warehouse, with its retrieval date")
frequencies = load_table(cfg, "allele_frequencies")
if frequencies.empty:
    st.caption("Run `mypgx etl` to populate the warehouse.")
else:
    if cfg.data_mode == "sample":
        st.error(
            "Every row below is **synthetic**: `source = SYNTHETIC_SAMPLE`, "
            "`is_imputed = true`, and `source_url` points at an invalid domain on "
            "purpose, so a synthetic figure can never be mistaken for a citation.",
            icon="🧪",
        )
    columns = [
        "gene",
        "allele",
        "rsid",
        "population",
        "cohort_label",
        "frequency",
        "sample_size_2n",
        "source",
        "source_url",
        "retrieved_date",
        "is_imputed",
        "imputation_note",
    ]
    st.dataframe(
        frequencies.loc[:, [c for c in columns if c in frequencies.columns]],
        width="stretch",
        hide_index=True,
        column_config={
            "frequency": st.column_config.NumberColumn(format="%.4f"),
            "is_imputed": st.column_config.CheckboxColumn("imputed?"),
            "source_url": st.column_config.LinkColumn("source url"),
        },
    )
    imputed = int(frequencies["is_imputed"].fillna(False).sum())
    st.caption(
        f"{imputed} of {len(frequencies)} frequency rows are imputed. No frequency "
        "enters this pipeline without `source`, `population`, `is_imputed`, "
        "`source_url` and `retrieved_date`; a null in any of them is rejected at "
        "schema validation rather than silently coerced."
    )
    st.download_button(
        "Download the full provenance table",
        data=frequencies.to_csv(index=False, lineterminator="\n").encode("utf-8"),
        file_name="allele_frequency_provenance.csv",
        mime="text/csv",
    )

st.divider()

# ---------------------------------------------------------------------------
# Ethics and the disclaimer in full
# ---------------------------------------------------------------------------

st.subheader("Ethics and scope")
st.markdown(
    """
- **Population-level only.** Every output is a population statistical
  probability. The system never produces, implies or stores an individual
  genetic diagnosis, and there is no patient identifier anywhere in the schema.
- **No scraping.** PharmGKB, CPIC, AFND and gnomAD are downloaded manually by a
  human from their official download pages. The only automation around raw data
  is checksum verification and schema validation of files already on disk.
- **Severity weights are a judgement.** The 1–5 scale on the Priority Index page
  is a curated clinical opinion with no empirical backing, which is why the
  ranking is published together with its stability under a ±25% perturbation of
  every weight.
- **Evidence is flagged, never filtered.** Low-evidence pairs stay in the
  warehouse: they are the negative class the ML layer needs, and dropping them
  would quietly make that layer untrainable.
- **Never invented.** No allele frequency, disease prevalence or clinical
  evidence level in this project is fabricated. Where a figure is unavailable
  the pipeline reports the gap — a null index, a NaN patient count, an empty
  interval — rather than filling it in.
"""
)

st.subheader("Research disclaimer, in full")
st.markdown(f"> {cfg.disclaimer}")
st.caption(
    "Read from `docs/disclaimer.md`, the single source every copy of this text "
    "in the README, the API and this app is read from."
)
