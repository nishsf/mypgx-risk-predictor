"""Deliverable 4: the National Screening Priority Index, with live weight sliders.

The sliders are the point of this page. The severity weights are the one input
to the index with no empirical backing, so letting a reader move them and watch
the ranking hold — or move — makes that subjectivity honest rather than hidden.
"""

from __future__ import annotations

import copy
import dataclasses
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Priority Index · MyPGx", page_icon="🎯", layout="wide")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from components.disclaimer import page_header, render_disclaimer
from components.loaders import get_config, load_table

from mypgx.policy.priority_index import (
    compute_priority_index,
    missing_prevalence_frame,
    rank_priorities,
    resolve_population_shares,
)
from mypgx.viz.charts import priority_bar_chart

cfg = get_config()
page_header(
    cfg,
    "National Screening Priority Index",
    "Priority Index = P_MY × W_sev × Prev_MY — where would a national screening "
    "programme spend first, and does that ranking survive its own assumptions?",
)
render_disclaimer(cfg)

risk_gap = load_table(cfg, "risk_gap")
prevalence = load_table(cfg, "ncd_prevalence")
shares_table = load_table(cfg, "population_shares")
seed_pairs = load_table(cfg, "seed_gene_drug_pairs")
severity = load_table(cfg, "severity_weights")
stability = load_table(cfg, "priority_rank_stability")

if risk_gap.empty or prevalence.empty:
    st.warning("Run `mypgx etl && mypgx simulate && mypgx policy` first.", icon="⚠️")
    st.stop()

try:
    shares, shares_source = resolve_population_shares(cfg, shares_table)
except Exception as exc:
    st.error(
        f"**The index cannot be computed.** {exc}",
        icon="🚫",
    )
    st.info(
        "This refusal is deliberate. Malaysia's ethnic distribution is roughly "
        "58 / 23 / 7 per cent, so assuming equal thirds would mis-weight every "
        "number on this page — on an index meant to direct public money.",
        icon="ℹ️",
    )
    st.stop()

# ---------------------------------------------------------------------------
# Severity-weight sliders
# ---------------------------------------------------------------------------

configured = {
    str(name): float(weight)
    for name, weight in (cfg.get("policy.severity_weights") or {}).items()
}
perturbation = float(cfg.get("policy.weight_perturbation", 0.25))

with st.sidebar:
    st.header("Severity weights")
    st.caption(
        "These are a **curated clinical judgement**, not a measurement. Move them "
        "and watch the ranking. If it barely changes, the ranking is a property "
        "of the frequencies and prevalences rather than of the curator's opinion."
    )
    rationales: dict[str, str] = (
        {
            str(row["severity_category"]): str(row.get("rationale") or "")
            for row in severity.to_dict("records")
        }
        if not severity.empty
        else {}
    )
    adjusted: dict[str, float] = {}
    for category in sorted(configured):
        adjusted[category] = st.slider(
            category.replace("_", " "),
            min_value=round(configured[category] * (1 - perturbation), 2),
            max_value=round(configured[category] * (1 + perturbation), 2),
            value=configured[category],
            step=0.05,
            help=rationales.get(category, ""),
        )
    if st.button("Reset to the configured weights", icon="↩️"):
        st.rerun()

modified = any(
    abs(adjusted[category] - configured[category]) > 1e-9 for category in configured
)

raw = copy.deepcopy(cfg.raw)
raw["policy"]["severity_weights"] = adjusted
live_cfg = dataclasses.replace(cfg, raw=raw)

index = compute_priority_index(
    risk_gap,
    prevalence,
    live_cfg,
    shares=shares,
    seed_pairs=seed_pairs,
    # The seed table holds the UNPERTURBED weights, so passing it would make the
    # config/seed cross-check reject a slider move as a divergence.
    severity=None if modified else severity,
)
missing = missing_prevalence_frame(index)

if index.empty:
    st.warning(
        "No pair could be scored. Every pair is listed below with the reason.",
        icon="⚠️",
    )

# ---------------------------------------------------------------------------
# Headline
# ---------------------------------------------------------------------------

columns = st.columns(4)
columns[0].metric("Pairs scored", f"{len(index)}")
columns[1].metric(
    "Pairs reported without a score",
    f"{len(missing)}",
    help="Listed below with the reason against each; never assigned a guess.",
)
columns[2].metric("Population shares", shares_source)
columns[3].metric(
    "Severity weights",
    "adjusted" if modified else "as configured",
    delta="live re-ranking" if modified else None,
)

if modified:
    st.warning(
        "**The weights below are yours, not the project's.** The table and chart "
        "have been re-ranked live. Published figures use the configured weights.",
        icon="🎚️",
    )

if not index.empty and index["estimated_affected_patients"].isna().all():
    st.info(
        "**`estimated_affected_patients` is unavailable.** "
        "`policy.adult_population` is null in `config.yaml`, so the patient count "
        "is not computed. It is the number a hospital administrator wants most, "
        "which is exactly why it is not invented: the nearest available figure is "
        "the *total* population, while the prevalence rows are banded "
        "`adults_18plus`, and multiplying one by the other would silently "
        "overstate the count by the child population. Source the denominator from "
        "DOSM and it appears here. See docs/assumptions.md A6.4.",
        icon="🔢",
    )

st.divider()

# ---------------------------------------------------------------------------
# Chart and table
# ---------------------------------------------------------------------------

top_n = st.slider("Rows to show", 3, max(3, len(index)), min(len(index), 20))
ranked = rank_priorities(index, top_n) if not index.empty else index

if not ranked.empty:
    st.plotly_chart(priority_bar_chart(ranked, live_cfg), width="stretch")

    st.subheader("Ranked priorities")
    display_columns = [
        "rank",
        "drug",
        "gene",
        "allele_class",
        "severity_category",
        "severity_weight",
        "p_my",
        "p_my_ci_low",
        "p_my_ci_high",
        "prevalence",
        "prevalence_indication",
        "prevalence_source",
        "priority_index",
        "priority_index_ci_low",
        "priority_index_ci_high",
        "priority_score_0_100",
        "estimated_affected_patients",
        "estimated_affected_ci_low",
        "estimated_affected_ci_high",
        "any_imputed_input",
        "prevalence_note",
    ]
    st.dataframe(
        ranked.loc[:, [c for c in display_columns if c in ranked.columns]],
        width="stretch",
        hide_index=True,
        column_config={
            "p_my": st.column_config.NumberColumn("P_MY", format="%.4f"),
            "severity_weight": st.column_config.NumberColumn("W_sev", format="%.2f"),
            "prevalence": st.column_config.NumberColumn("Prev_MY", format="%.4f"),
            "priority_index": st.column_config.NumberColumn("index", format="%.5f"),
            "priority_score_0_100": st.column_config.NumberColumn(
                "score", format="%.1f"
            ),
            "estimated_affected_patients": st.column_config.NumberColumn(
                "affected patients", format="%.0f"
            ),
            "any_imputed_input": st.column_config.CheckboxColumn("imputed?"),
        },
    )
    st.download_button(
        "Download this ranking as CSV",
        data=ranked.to_csv(index=False, lineterminator="\n").encode("utf-8"),
        file_name="priority_index_ranked.csv",
        mime="text/csv",
    )

    st.caption(
        "A pair's score of 0 is a property of min-max normalisation, not a claim "
        "that it carries no risk — its raw index is in the adjacent column, which "
        "is why both are published."
    )

# ---------------------------------------------------------------------------
# Prevalence outranks severity
# ---------------------------------------------------------------------------

if not index.empty:
    top = index.iloc[0]
    # Several pairs tie on the highest severity weight (sjs_ten is 5.0 for both
    # allopurinol and carbamazepine), so the tie is broken by the WORST rank
    # rather than by row order. That names the pair which best illustrates the
    # point, and makes the callout deterministic instead of depending on how the
    # table happened to be sorted.
    severest = index.loc[
        index["severity_weight"].astype(float)
        == index["severity_weight"].astype(float).max()
    ]
    worst_severity = severest.loc[severest["rank"].astype(int).idxmax()]
    if str(top["drug"]) != str(worst_severity["drug"]):
        st.warning(
            f"**Prevalence is outranking severity.** *{top['drug']}* ranks first on "
            f"a severity weight of {float(top['severity_weight']):.1f}, while "
            f"*{worst_severity['drug']}* — the highest-severity pair at "
            f"{float(worst_severity['severity_weight']):.1f} "
            f"({worst_severity['severity_category']}) — ranks "
            f"{int(worst_severity['rank'])}, because its indicated disease is "
            f"{float(top['prevalence']) / max(float(worst_severity['prevalence']), 1e-9):.0f}× "
            "rarer.\n\nThat is the intended behaviour of a **population** index: it "
            "answers *where does a screening ringgit buy the most expected benefit "
            "across the population*, not *which prescription is most dangerous to "
            "the patient in front of me*. A clinical decision support tool would "
            "rank these in the opposite order, and should.",
            icon="⚖️",
        )

st.divider()

# ---------------------------------------------------------------------------
# Rank stability
# ---------------------------------------------------------------------------

st.subheader("Rank stability under perturbed severity weights")
if stability.empty:
    st.caption("Run `mypgx policy` to produce the stability table.")
else:
    top_k = int(stability.iloc[0]["k"])
    scenarios = int(stability.iloc[0]["n_scenarios"])
    fully_stable = int((stability["top_k_stability"] >= 1.0).sum())
    always_top = stability.loc[stability["baseline_rank"] <= top_k]
    st.markdown(
        f"Every corner of a ±{perturbation * 100:.0f}% box around the "
        f"{len(configured)} severity weights was enumerated — **{scenarios} "
        "scenarios, exhaustive rather than sampled**, so the figures below are "
        "exact and involve no random draws."
    )
    columns = st.columns(3)
    columns[0].metric(f"Pairs always in the top {top_k}", f"{fully_stable}")
    columns[1].metric(
        f"Top-{top_k} retention",
        f"{int((always_top['top_k_stability'] >= 1.0).sum())} / {len(always_top)}",
    )
    columns[2].metric("Largest rank movement", f"{int(stability['rank_range'].max())}")
    st.dataframe(
        stability,
        width="stretch",
        hide_index=True,
        column_config={
            "top_k_stability": st.column_config.ProgressColumn(
                f"stays in top {top_k}", min_value=0.0, max_value=1.0
            ),
            "mean_rank": st.column_config.NumberColumn(format="%.2f"),
        },
    )

# ---------------------------------------------------------------------------
# Unscored pairs
# ---------------------------------------------------------------------------

st.subheader("Pairs reported without a score")
if missing.empty:
    st.markdown("Every pair had all three inputs.")
else:
    st.dataframe(missing, width="stretch", hide_index=True)
    st.caption(
        "No pair is assigned a default severity (*assume moderate*) or a default "
        "prevalence (*assume 1%*). Either would put a fabricated number into a "
        "funding recommendation, so the reason is published instead."
    )

st.caption(
    f"Severity weight rationales are curated in `data/seed/severity_weights.csv` "
    f"and cross-checked against `config.yaml` on every run: "
    f"{len(severity)} categories."
)
