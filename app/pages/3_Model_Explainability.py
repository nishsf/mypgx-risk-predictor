"""Deliverable 3: the actionability classifier, its metrics and its SHAP story."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Explainability · MyPGx", page_icon="🔍", layout="wide")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from components.disclaimer import page_header, render_disclaimer
from components.loaders import get_config, get_model, load_table

cfg = get_config()
page_header(
    cfg,
    "Model Explainability",
    "Can clinical actionability be predicted from population genetics alone — "
    "and how much of any apparent skill comes from reading the label?",
)
render_disclaimer(cfg)

comparison = load_table(cfg, "model_comparison")
bundle = get_model(cfg)

if comparison.empty and bundle["estimator"] is None:
    st.warning("No model yet. Run `mypgx train && mypgx explain`.", icon="⚠️")
    st.stop()

# ---------------------------------------------------------------------------
# Why PR-AUC leads
# ---------------------------------------------------------------------------

primary = str(cfg.get("modeling.primary_metric"))
st.info(
    f"**Primary metric: {primary.upper().replace('_', '-')}.** The actionable "
    "class is the minority, and ROC-AUC on an imbalanced target flatters a model "
    "that is merely confident about the easy negatives. Average precision answers "
    "the question a screening programme actually asks: of the pairs this model "
    "flags, how many are real? Folds are grouped by **gene**, so no gene appears "
    "in both halves of any fold — without that, the metrics would measure how "
    "well the model can recall a gene symbol.",
    icon="📐",
)

# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------

if not comparison.empty:
    st.subheader("Model comparison")
    feature_sets = sorted(comparison["feature_set"].astype(str).unique())
    chosen = st.radio(
        "Feature set",
        feature_sets,
        horizontal=True,
        format_func=lambda name: {
            "primary": "Primary (no label-derived feature)",
            "audit": "Leakage audit (label-derived features admitted)",
        }.get(name, name),
    )
    scoped = comparison.loc[comparison["feature_set"].astype(str) == chosen]
    columns = [
        "model",
        "roc_auc_mean",
        "roc_auc_std",
        "average_precision_mean",
        "average_precision_std",
        "brier_score_mean",
        "f1_mean",
        "n_folds",
        "n_repeats",
        "data_mode",
    ]
    st.dataframe(
        scoped.loc[:, [c for c in columns if c in scoped.columns]],
        width="stretch",
        hide_index=True,
        column_config={
            "average_precision_mean": st.column_config.NumberColumn(
                "PR-AUC", format="%.3f"
            ),
            "average_precision_std": st.column_config.NumberColumn("± std", format="%.3f"),
            "roc_auc_mean": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
            "roc_auc_std": st.column_config.NumberColumn("± std", format="%.3f"),
            "brier_score_mean": st.column_config.NumberColumn("Brier", format="%.3f"),
            "f1_mean": st.column_config.NumberColumn("F1", format="%.3f"),
        },
    )

    # The leakage audit, side by side.
    if {"primary", "audit"} <= set(feature_sets):
        wide = comparison.pivot_table(
            index="model", columns="feature_set", values="average_precision_mean"
        )
        wide["gain_from_label_derived_features"] = wide["audit"] - wide["primary"]
        st.error(
            "**Leakage audit.** The label is built from evidence level, so any "
            "feature encoding evidence level is the label in disguise. Admitting "
            "the publication count and the label flags buys "
            f"**+{wide['gain_from_label_derived_features'].min():.2f} to "
            f"+{wide['gain_from_label_derived_features'].max():.2f} PR-AUC** — "
            "which is the point of the audit, not a better model. The primary "
            "model's honest score is the one to quote.",
            icon="🚨",
        )
        st.dataframe(
            wide.reset_index(),
            width="stretch",
            hide_index=True,
            column_config={
                "primary": st.column_config.NumberColumn("PR-AUC primary", format="%.3f"),
                "audit": st.column_config.NumberColumn("PR-AUC audit", format="%.3f"),
                "gain_from_label_derived_features": st.column_config.NumberColumn(
                    "gain from leakage", format="%+.3f"
                ),
            },
        )

st.divider()

# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------

st.subheader("ROC, precision-recall and calibration")
figure_dir = cfg.path("figures") / "model"
curves = [
    ("roc_curves.png", "ROC — out-of-fold, gene-grouped folds"),
    ("pr_curves.png", "Precision-recall — the headline metric"),
    ("calibration_curve.png", "Reliability of the calibrated model"),
    ("confusion_matrix.png", "Confusion at the chosen operating point"),
]
present = [(figure_dir / name, label) for name, label in curves if (figure_dir / name).is_file()]
if present:
    for row_start in range(0, len(present), 2):
        columns = st.columns(2)
        for column, (path, label) in zip(columns, present[row_start : row_start + 2], strict=False):
            with column:
                st.image(str(path), caption=label, width="stretch")
else:
    st.caption("No figures found. Run `mypgx train`.")

card = bundle["card"]
if card:
    scores = card.get("calibration_brier_out_of_fold", {})
    if scores:
        chosen_method = card.get("calibration_method", "")
        improved = card.get("calibration_improves_brier")
        message = (
            f"Calibration **{chosen_method}** was selected by out-of-fold Brier "
            f"score: {scores.get(chosen_method, float('nan')):.4f} against "
            f"{scores.get('uncalibrated', float('nan')):.4f} uncalibrated."
        )
        if improved is False:
            st.warning(
                message
                + " On this dataset **no calibrator improved the Brier score** — "
                "isotonic regression needs more rows than 92 pairs supply. The "
                "calibrator is kept because the API publishes probabilities and a "
                "monotone map cannot reorder them, but the model card records "
                "`calibration_improves_brier: false` rather than implying an "
                "improvement that did not happen.",
                icon="⚖️",
            )
        else:
            st.success(message, icon="⚖️")

st.divider()

# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------

st.subheader("What the model is using")
shap_dir = cfg.path("figures") / "shap"
global_plots = [
    ("shap_beeswarm.png", "Global: feature effects on predicted actionability"),
    ("shap_bar.png", "Global: mean |SHAP| by feature"),
    ("shap_dependence_delta_af.png", "Malaysia–Europe allele frequency difference"),
]
available = [(shap_dir / name, label) for name, label in global_plots if (shap_dir / name).is_file()]
if available:
    columns = st.columns(len(available))
    for column, (path, label) in zip(columns, available, strict=True):
        with column:
            st.image(str(path), caption=label, width="stretch")
else:
    st.caption("No SHAP figures found. Run `mypgx explain`.")

st.caption(
    "SHAP values are in the **log-odds of the uncalibrated** underlying model, "
    "taken from the first of the five calibration folds. The calibration map is "
    "monotone, so the sign and ordering of the contributions carry over "
    "unchanged; the magnitudes do not. See docs/assumptions.md A5.6."
)

# ---------------------------------------------------------------------------
# Pair picker
# ---------------------------------------------------------------------------

st.subheader("Explain one variant–drug pair")
shap_path = shap_dir / "shap_values.parquet"
meta = bundle.get("meta")
predictions = bundle.get("predictions")

if shap_path.is_file():
    values = pd.read_parquet(shap_path)
    pair_ids = sorted(values["pair_id"].astype(str).unique())
    default = next(
        (i for i, pid in enumerate(pair_ids) if pid.startswith("CYP2C19|CYP2C19*2|")), 0
    )
    pair = st.selectbox("Variant–drug pair", pair_ids, index=default)
    rows = values.loc[values["pair_id"].astype(str) == pair].copy()
    rows["abs"] = rows["shap_value"].abs()
    top = rows.sort_values("abs", ascending=False).head(12)

    probability = None
    if meta is not None and predictions is not None:
        matched = meta.index[meta["pair_id"].astype(str) == pair].tolist()
        if matched:
            probability = float(predictions[matched[0]])

    left, right = st.columns([2, 3])
    with left:
        if probability is not None:
            st.metric("Predicted actionability", f"{probability:.3f}")
        st.caption(
            f"Base value (model's expected output): "
            f"{float(rows['base_value'].iloc[0]):.3f}"
        )
        gene, variant, drug = ([*pair.split("|"), "", "", ""])[:3]
        st.markdown(f"**Gene** {gene}  \n**Variant** {variant}  \n**Drug** {drug}")
    with right:
        st.dataframe(
            top.loc[:, ["feature_label", "shap_value"]].rename(
                columns={"feature_label": "feature", "shap_value": "contribution"}
            ),
            width="stretch",
            hide_index=True,
            column_config={
                "contribution": st.column_config.NumberColumn(format="%+.4f")
            },
        )

    waterfalls = sorted(shap_dir.glob("waterfall_*.png"))
    if waterfalls:
        st.caption("Pre-rendered local waterfalls for the four named pairs:")
        columns = st.columns(min(4, len(waterfalls)))
        for column, path in zip(columns, waterfalls[:4], strict=False):
            with column:
                st.image(str(path), caption=path.stem.replace("waterfall_", ""))
else:
    st.caption("No `shap_values.parquet` found. Run `mypgx explain`.")

# ---------------------------------------------------------------------------
# Model card
# ---------------------------------------------------------------------------

if card:
    with st.expander("Model card"):
        if card.get("data_mode") == "sample":
            st.error(
                card.get("synthetic_data_warning", "Metrics come from synthetic data."),
                icon="🧪",
            )
        st.json(
            {
                key: value
                for key, value in card.items()
                if key not in {"features", "model_comparison", "disclaimer"}
            },
            expanded=False,
        )
        st.caption("Features and their descriptions:")
        st.dataframe(
            pd.DataFrame(
                {
                    "feature": list(card.get("features", {})),
                    "description": list(card.get("features", {}).values()),
                }
            ),
            width="stretch",
            hide_index=True,
        )
