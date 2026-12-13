"""Deliverable 2: cumulative regimen risk, with the correlation correction."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Polypharmacy · MyPGx", page_icon="💊", layout="wide")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from components.disclaimer import (
    page_header,
    render_disclaimer,
    render_imputation_notice,
)
from components.loaders import (
    api_enabled,
    get_cohorts,
    get_config,
    load_table,
    post_api,
)

from mypgx.viz.charts import imputation_caption, polypharmacy_waterfall

cfg = get_config()
page_header(
    cfg,
    "Polypharmacy Calculator",
    "Across a real chronic-disease regimen, what is the chance of at least one "
    "actionable pharmacogenomic interaction?",
)
render_disclaimer(cfg)

annotations = load_table(cfg, "gene_drug_annotations")
frequencies = load_table(cfg, "allele_frequencies")
cohorts = get_cohorts(cfg)

if annotations.empty or not cohorts:
    st.warning("Run `mypgx etl && mypgx simulate` first.", icon="⚠️")
    st.stop()

from mypgx.config import rng
from mypgx.polypharmacy.engine import (
    assess_regimen,
    joint_risk_from_cohort,
)
from mypgx.polypharmacy.regimens import canonical_regimens

AVAILABLE = sorted(annotations["drug"].astype(str).unique())
PRESETS = {regimen.name: list(regimen.drugs) for regimen in canonical_regimens()}

# ---------------------------------------------------------------------------
# Regimen selection
# ---------------------------------------------------------------------------

if "regimen" not in st.session_state:
    st.session_state["regimen"] = PRESETS["post_pci_secondary_prevention"]

st.subheader("Build a regimen")
preset_name = st.selectbox(
    "Start from a canonical Malaysian regimen",
    options=list(PRESETS),
    format_func=lambda name: name.replace("_", " ").capitalize(),
    index=0,
)
if st.button("Load this preset", icon="📋"):
    st.session_state["regimen"] = PRESETS[preset_name]

selected = st.multiselect(
    "Drugs (1–10)",
    options=AVAILABLE,
    default=[drug for drug in st.session_state["regimen"] if drug in AVAILABLE],
    max_selections=int(cfg.get("api.max_regimen_size", 10)),
    help=(
        "Canonical regimens deliberately include drugs with no pharmacogenomic "
        "guidance — aspirin, metoprolol, metformin. Without them the model would "
        "overstate how often a real prescription is actionable."
    ),
)
cohort_name = st.radio(
    "Cohort",
    options=[*cfg.get("cohorts.malaysian"), *cfg.get("cohorts.reference")],
    horizontal=True,
    format_func=str.capitalize,
)

missing_from_warehouse = [
    drug for drug in st.session_state["regimen"] if drug not in AVAILABLE
]
if missing_from_warehouse:
    st.caption(
        f"Not in the sample warehouse and therefore not selectable: "
        f"{', '.join(missing_from_warehouse)}. They would contribute 0.0 and be "
        "listed as evidence gaps."
    )

if not selected:
    st.info("Select at least one drug.")
    st.stop()

# ---------------------------------------------------------------------------
# Assessment
# ---------------------------------------------------------------------------

cohort = cohorts[str(cohort_name)]
result = assess_regimen(selected, cohort, annotations, cfg, rng(cfg.seed))

if api_enabled(cfg):
    try:
        payload = post_api(
            cfg, "/polypharmacy", {"drugs": selected, "cohort": str(cohort_name)}
        )
        st.caption(
            "Figures below were served by the FastAPI service "
            f"(`app.use_api: true`); it reported "
            f"{payload['probability_at_least_one']['value'] * 100:.1f}%."
        )
    except RuntimeError as exc:
        st.error(str(exc), icon="🔌")

st.divider()
columns = st.columns(4)
columns[0].metric(
    "P(at least one actionable interaction)",
    f"{result.p_at_least_one * 100:.1f}%",
    help=(
        f"95% interval {result.ci_low * 100:.1f}–{result.ci_high * 100:.1f}% "
        f"({result.ci_method})"
    ),
)
columns[1].metric(
    "Naive independent estimate",
    f"{result.p_naive_independent * 100:.1f}%",
    delta=f"{result.correlation_correction * 100:+.1f}pp overstated",
    delta_color="inverse",
)
columns[2].metric(
    "Expected number of interactions",
    f"{result.expected_n_interactions:.2f}",
    help=(
        "The sum of the per-drug risks. It exceeds P(at least one) whenever more "
        "than one interaction can occur in the same patient."
    ),
)
columns[3].metric(
    "Drugs with PGx evidence",
    f"{len(selected) - len(result.drugs_without_pgx_evidence)} / {len(selected)}",
)

st.caption(
    f"Interval: {result.ci_low * 100:.1f}% – {result.ci_high * 100:.1f}% "
    f"(method: `{result.ci_method}`). The closed-form cross-check over the union "
    f"of loci gives {result.p_analytic_union * 100:.1f}%, which agrees with the "
    "empirical figure to within Monte Carlo error."
)

# ---------------------------------------------------------------------------
# The shared-locus callout
# ---------------------------------------------------------------------------

explanation = result.explain_sharing()
if explanation:
    st.error(f"**Shared locus.** {explanation}", icon="🔗")
elif result.shared_gene_groups:
    shared = ", ".join(
        f"{gene} ({', '.join(members)})"
        for gene, members in result.shared_gene_groups.items()
    )
    st.info(
        f"**Shared gene, different alleles — no correction is due.** {shared}. "
        "A shared gene is not a shared locus: allopurinol acts at HLA-B\\*58:01 "
        "and carbamazepine at HLA-B\\*15:02, which are modelled as independent "
        "loci, so their risks genuinely do multiply. Claiming a correction here "
        "would be wrong.",
        icon="🧬",
    )
else:
    st.success(
        "No two drugs in this regimen depend on the same locus, so the naive "
        "product and the corrected estimate agree to within Monte Carlo error.",
        icon="✅",
    )

st.divider()

# ---------------------------------------------------------------------------
# Waterfall
# ---------------------------------------------------------------------------

st.subheader("Marginal contribution of each drug")
steps: list[tuple[str, float]] = []
running = 0.0
for index in range(len(selected)):
    cumulative = joint_risk_from_cohort(selected[: index + 1], cohort, annotations)
    steps.append((selected[index], cumulative - running))
    running = cumulative

st.plotly_chart(
    polypharmacy_waterfall(
        steps,
        result.p_at_least_one,
        result.p_naive_independent,
        cfg,
        cohort=str(cohort_name).capitalize(),
    ),
    width="stretch",
)
st.caption(
    "Each bar is P(at least one among the drugs up to and including this one) "
    "minus the same quantity without it. **The decomposition depends on the "
    "order shown**: when two drugs share a locus, the first listed takes the "
    "shared risk and the second appears to add almost nothing. Reorder the "
    "multiselect to see the attribution move — the total does not."
)
render_imputation_notice(
    imputation_caption(
        frequencies,
        sorted(
            {
                str(gene)
                for gene in annotations.loc[
                    annotations["drug"].astype(str).isin(selected), "gene"
                ]
            }
        ),
    )
)

# ---------------------------------------------------------------------------
# Evidence gaps and the per-drug table
# ---------------------------------------------------------------------------

left, right = st.columns([3, 2])
with left:
    st.subheader("Per-drug risk in this cohort")
    import pandas as pd

    st.dataframe(
        pd.DataFrame(
            {
                "drug": list(result.per_drug_risk),
                "P(actionable)": [
                    result.per_drug_risk[drug] for drug in result.per_drug_risk
                ],
                "loci": [
                    ", ".join(result.per_drug_loci.get(drug, [])) or "—"
                    for drug in result.per_drug_risk
                ],
            }
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "P(actionable)": st.column_config.NumberColumn(format="%.4f"),
        },
    )
with right:
    st.subheader("Evidence gaps")
    if result.drugs_without_pgx_evidence:
        for drug in result.drugs_without_pgx_evidence:
            st.markdown(f"- **{drug}** — no primary-evidence pharmacogenomic pair")
        st.caption(
            "These contribute exactly 0.0 and are listed rather than dropped. "
            "Dropping them would turn *we have no information* into something "
            "indistinguishable from *this drug is safe*."
        )
    else:
        st.markdown("Every drug in this regimen has a primary-evidence pair.")
