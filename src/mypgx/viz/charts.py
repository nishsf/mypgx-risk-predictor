"""Reusable Plotly figure builders, so every surface renders identical visuals.

The API, the Streamlit app and the written reports all call these builders
rather than each drawing their own chart, so a figure in the app and the same
figure in a report cannot drift apart.

Two rules every figure here obeys:

- **The data mode is on the figure.** A chart built from synthetic sample data
  says so in its subtitle, because a PNG travels further than the README that
  qualifies it.
- **Intervals are drawn, not implied.** Where a value carries a bootstrap
  interval, the bar carries an error bar. A point estimate drawn alone invites
  the reader to treat a proxy-derived frequency as a measurement.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from mypgx.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config

__all__ = [
    "IMPUTED_MARKER",
    "SYNTHETIC_BANNER",
    "data_mode_note",
    "export_headline_figures",
    "imputation_caption",
    "polypharmacy_waterfall",
    "priority_bar_chart",
    "risk_gap_grouped_bar",
    "risk_ratio_forest",
    "write_figure",
]

logger = get_logger(__name__)

#: Stamped on every figure built in sample mode.
SYNTHETIC_BANNER = (
    "SYNTHETIC SAMPLE DATA — illustrative only, not a population estimate"
)

#: Appended to the label of any series resting on an imputed frequency. A
#: footnote is easy to miss; a mark on the bar itself is not.
IMPUTED_MARKER = " \u2731"

#: Colour per cohort, fixed here so the same cohort is the same colour on every
#: page and in every report.
COHORT_COLOURS: dict[str, str] = {
    "malay": "#1b6ca8",
    "chinese": "#c0392b",
    "indian": "#d4870c",
    "national": "#6c3483",
    "european": "#5d6d7e",
}


def imputation_caption(frequencies: pd.DataFrame, genes: list[str] | None = None) -> str:
    """Name the proxies standing in for Malaysian measurements.

    Parameters
    ----------
    frequencies : pandas.DataFrame
        ``allele_frequencies``, carrying ``is_imputed`` and
        ``imputation_note``.
    genes : list of str, optional
        Restrict to these genes. All genes when omitted.

    Returns
    -------
    str
        A caption naming each distinct proxy, or ``""`` when nothing in scope
        was imputed.

    Notes
    -----
    Required beside every chart that uses an imputed frequency. The marker on
    the series says *that* a proxy was used; this caption says *which*, which
    is the part a reader needs to judge how far to trust the figure.
    """
    if frequencies.empty or "is_imputed" not in frequencies.columns:
        return ""
    scoped = frequencies
    if genes:
        scoped = scoped.loc[scoped["gene"].astype(str).isin(genes)]
    imputed = scoped.loc[scoped["is_imputed"].fillna(False).astype(bool)]
    if imputed.empty:
        return ""
    notes = sorted(
        {
            str(note).strip()
            for note in imputed.get("imputation_note", pd.Series(dtype=str))
            if str(note).strip() and str(note).strip().lower() != "nan"
        }
    )
    genes_used = sorted({str(g) for g in imputed["gene"]})
    detail = "; ".join(notes) if notes else "no per-row note recorded"
    return (
        f"{IMPUTED_MARKER.strip()} Marked series rest on an IMPUTED frequency: "
        f"{detail}. Affected gene(s): {', '.join(genes_used)}. The bootstrap "
        "interval propagates the proxy's own sampling error, not the extra "
        "uncertainty of using a proxy at all - see docs/assumptions.md A3.5."
    )


def data_mode_note(cfg: Config) -> str:
    """One line naming the provenance of everything in a figure.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    str
        The synthetic-data banner in sample mode, otherwise the data mode.
    """
    return SYNTHETIC_BANNER if cfg.data_mode == "sample" else f"data_mode={cfg.data_mode}"


def priority_bar_chart(ranked: pd.DataFrame, cfg: Config) -> Any:
    """Build the ranked National Screening Priority Index bar chart.

    Parameters
    ----------
    ranked : pandas.DataFrame
        Output of :func:`~mypgx.policy.priority_index.rank_priorities`.
    cfg : Config
        Active configuration.

    Returns
    -------
    plotly.graph_objects.Figure
        A horizontal bar chart of ``priority_score_0_100``, highest at the top,
        with the raw index interval drawn as an error bar and the severity
        category, prevalence and provenance in the hover text.

    Notes
    -----
    The bars are the normalised 0-100 score because that is what a ranking
    communicates, but the error bars are computed from the *raw* index interval
    rescaled by the same min-max transform, so the visual width of an interval
    is comparable between bars. Both the raw index and the score are in the
    hover text, so nobody has to infer one from the other.

    An empty frame still produces a figure, annotated with why it is empty. A
    missing chart file would look like a pipeline failure; an empty chart that
    explains itself does not.
    """
    import plotly.graph_objects as go

    note = data_mode_note(cfg)
    figure = go.Figure()

    if ranked.empty:
        figure.add_annotation(
            text=(
                "No gene-drug pair could be scored.<br>"
                "See outputs/tables/priority_index_missing_prevalence.csv "
                "for the reason against each pair."
            ),
            showarrow=False,
            font={"size": 14},
        )
        figure.update_layout(
            title={
                "text": "National Screening Priority Index<br>"
                f"<sub>{note}</sub>"
            },
            template="plotly_white",
        )
        return figure

    frame = ranked.iloc[::-1]  # plotly draws the first category at the bottom
    labels = [
        f"{row['drug']} — {row['gene']}" for row in frame.to_dict("records")
    ]

    raw = frame["priority_index"].astype(float)
    score = frame["priority_score_0_100"].astype(float)
    span = float(raw.max() - raw.min())
    scale = (100.0 / span) if span > 0 else 0.0
    error_plus = (frame["priority_index_ci_high"].astype(float) - raw) * scale
    error_minus = (raw - frame["priority_index_ci_low"].astype(float)) * scale

    hover = [
        (
            f"<b>{row['drug']} — {row['gene']} {row['allele_class']}</b><br>"
            f"rank {int(row['rank'])} · score {float(row['priority_score_0_100']):.1f}"
            "/100<br>"
            f"raw index {float(row['priority_index']):.5f} "
            f"({float(row['priority_index_ci_low']):.5f}–"
            f"{float(row['priority_index_ci_high']):.5f})<br>"
            f"P_MY {float(row['p_my']):.4f} × W_sev "
            f"{float(row['severity_weight']):.1f} ({row['severity_category']}) × "
            f"prevalence {float(row['prevalence']):.4f}<br>"
            f"prevalence source: {row['prevalence_source']}<br>"
            f"{'frequency or prevalence imputed from a proxy' if row['any_imputed_input'] else 'all inputs measured'}"
            + (f"<br>{row['prevalence_note']}" if row["prevalence_note"] else "")
        )
        for row in frame.to_dict("records")
    ]

    figure.add_trace(
        go.Bar(
            x=score,
            y=labels,
            orientation="h",
            marker={
                "color": score,
                "colorscale": "Reds",
                "cmin": 0,
                "cmax": 100,
                "line": {"color": "rgba(0,0,0,0.3)", "width": 0.5},
            },
            error_x={
                "type": "data",
                "symmetric": False,
                "array": error_plus,
                "arrayminus": error_minus,
                "color": "rgba(0,0,0,0.45)",
                "thickness": 1.2,
            },
            hovertext=hover,
            hoverinfo="text",
            name="priority score",
        )
    )

    top_k = int(cfg.get("policy.sensitivity_top_k", 5))
    figure.update_layout(
        title={
            "text": (
                "National Screening Priority Index"
                "<br><sub>P_MY × W_sev × Prev_MY, min-max scaled to 0–100 · "
                f"error bars propagate the Phase 3 bootstrap interval on P_MY only"
                f"<br>{note}</sub>"
            )
        },
        xaxis={"title": "Priority score (0–100)", "range": [0, 105]},
        yaxis={"title": ""},
        template="plotly_white",
        height=max(320, 42 * len(frame) + 170),
        margin={"l": 220, "r": 40, "t": 110, "b": 90},
        showlegend=False,
    )
    figure.add_annotation(
        text=(
            "Severity weights are an explicit clinical judgement, not a measurement. "
            f"Rank stability under ±25% perturbation is in priority_rank_stability.csv "
            f"(top-{top_k} retention)."
        ),
        xref="paper",
        yref="paper",
        x=0,
        y=-0.14,
        showarrow=False,
        align="left",
        font={"size": 10, "color": "dimgray"},
    )
    return figure


def risk_gap_grouped_bar(
    risk_gap: pd.DataFrame, cfg: Config, *, max_drugs: int = 12
) -> Any:
    """Risk probability by drug and cohort, with the European reference marked.

    Parameters
    ----------
    risk_gap : pandas.DataFrame
        Phase 3's ``risk_gap`` table, one row per (drug, gene, cohort).
    cfg : Config
        Active configuration.
    max_drugs : int, optional
        Keep the chart readable by showing at most this many drugs, chosen by
        largest absolute gap. The count shown is stated in the subtitle so a
        reader knows the chart is a selection.

    Returns
    -------
    plotly.graph_objects.Figure
        Grouped bars per cohort with bootstrap error bars, and the European
        reference drawn as a dashed marker on each group.

    Notes
    -----
    The reference is a dashed line rather than a fifth bar on purpose: it is
    the baseline the whole deliverable is measured against, not another cohort
    competing for attention.
    """
    import plotly.graph_objects as go

    figure = go.Figure()
    note = data_mode_note(cfg)
    if risk_gap.empty:
        figure.add_annotation(text="No risk-gap rows match the filters.", showarrow=False)
        figure.update_layout(title={"text": f"Risk gap<br><sub>{note}</sub>"})
        return figure

    frame = risk_gap.copy()
    frame["label"] = frame["drug"].astype(str) + " — " + frame["gene"].astype(str)
    ranking = (
        frame.groupby("label", sort=True)["absolute_gap"]
        .max()
        .sort_values(ascending=False)
        .head(max_drugs)
    )
    labels = list(ranking.index)
    frame = frame.loc[frame["label"].isin(labels)]

    cohorts = [str(c) for c in cfg.get("cohorts.malaysian")]
    for cohort in cohorts:
        subset = frame.loc[frame["cohort"].astype(str) == cohort].set_index("label")
        subset = subset.reindex(labels)
        imputed = subset["any_imputed_input"].fillna(False).astype(bool)
        figure.add_trace(
            go.Bar(
                name=cohort.capitalize() + (IMPUTED_MARKER if imputed.any() else ""),
                x=labels,
                y=subset["risk_prob"],
                marker_color=COHORT_COLOURS.get(cohort, "#34495e"),
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": (subset["ci_high"] - subset["risk_prob"]).fillna(0.0),
                    "arrayminus": (subset["risk_prob"] - subset["ci_low"]).fillna(0.0),
                    "color": "rgba(0,0,0,0.45)",
                    "thickness": 1.1,
                },
                hovertemplate=(
                    f"<b>%{{x}}</b><br>{cohort}: %{{y:.4f}}<br>"
                    "<extra></extra>"
                ),
            )
        )

    reference = (
        frame.groupby("label", sort=True)["european_risk_prob"].first().reindex(labels)
    )
    figure.add_trace(
        go.Scatter(
            name="European reference",
            x=labels,
            y=reference,
            mode="markers",
            marker={"symbol": "line-ew", "size": 28, "line": {"width": 2.5, "color": "#111"}},
            hovertemplate="<b>%{x}</b><br>European reference: %{y:.4f}<extra></extra>",
        )
    )

    figure.update_layout(
        barmode="group",
        title={
            "text": (
                "Population risk by drug and cohort"
                f"<br><sub>Error bars: percentile bootstrap on source allele counts · "
                f"showing {len(labels)} of {risk_gap['drug'].nunique()} drug-gene pairs, "
                f"largest absolute gap first<br>{note}</sub>"
            )
        },
        xaxis={"title": "", "tickangle": -35},
        yaxis={"title": "P(actionable genotype)", "rangemode": "tozero"},
        template="plotly_white",
        height=560,
        margin={"l": 70, "r": 40, "t": 120, "b": 150},
        legend={"orientation": "h", "y": -0.35},
    )
    return figure


def risk_ratio_forest(risk_gap: pd.DataFrame, cfg: Config, *, max_rows: int = 25) -> Any:
    """Forest plot of Malaysia-versus-Europe risk ratios on a log axis.

    Parameters
    ----------
    risk_gap : pandas.DataFrame
        Phase 3's ``risk_gap`` table.
    cfg : Config
        Active configuration.
    max_rows : int, optional
        Rows to draw, largest ratio first.

    Returns
    -------
    plotly.graph_objects.Figure
        One row per (drug, gene, cohort) with its ratio and a conservative
        interval, and a reference line at 1.

    Notes
    -----
    The interval is ``(cohort_low / european_high, cohort_high / european_low)``
    — the widest ratio consistent with both intervals. It is deliberately
    conservative: the two bootstraps are independent, so a narrower interval
    would be defensible, but overstating the precision of a ratio whose
    denominator is a near-zero proxy frequency is the error worth avoiding.

    Rows whose ratio is infinite (the allele is absent from the European
    reference) or undefined (absent from both) cannot be placed on a log axis
    and are excluded; the subtitle says how many, so they are not silently
    dropped.
    """
    import numpy as np
    import plotly.graph_objects as go

    figure = go.Figure()
    note = data_mode_note(cfg)
    if risk_gap.empty:
        figure.add_annotation(text="No risk-gap rows match the filters.", showarrow=False)
        figure.update_layout(title={"text": f"Risk ratio<br><sub>{note}</sub>"})
        return figure

    frame = risk_gap.copy()
    ratio = pd.to_numeric(frame["risk_ratio"], errors="coerce")
    finite = np.isfinite(ratio) & (ratio > 0)
    excluded = int((~finite).sum())
    frame = frame.loc[finite].copy()
    frame["ratio"] = ratio.loc[finite]

    if frame.empty:
        figure.add_annotation(
            text=(
                f"All {excluded} row(s) have an infinite or undefined ratio:<br>"
                "the allele is absent from the European reference.<br>"
                "Use the absolute gap instead."
            ),
            showarrow=False,
        )
        figure.update_layout(title={"text": f"Risk ratio<br><sub>{note}</sub>"})
        return figure

    frame = frame.sort_values("ratio", ascending=True).tail(max_rows)
    labels = [
        f"{row['drug']} — {row['gene']} {row['allele_class']} ({row['cohort']})"
        for row in frame.to_dict("records")
    ]
    low = (
        frame["ci_low"].astype(float)
        / frame["eur_ci_high"].astype(float).replace(0.0, float("nan"))
    ).clip(lower=1e-3)
    high = (
        frame["ci_high"].astype(float)
        / frame["eur_ci_low"].astype(float).replace(0.0, float("nan"))
    )
    marked = frame["any_imputed_input"].fillna(False).astype(bool)

    figure.add_trace(
        go.Scatter(
            x=frame["ratio"],
            y=[
                label + (IMPUTED_MARKER if flag else "")
                for label, flag in zip(labels, marked, strict=True)
            ],
            mode="markers",
            marker={"size": 9, "color": "#1b6ca8"},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": (high - frame["ratio"]).fillna(0.0),
                "arrayminus": (frame["ratio"] - low).fillna(0.0),
                "color": "rgba(0,0,0,0.4)",
                "thickness": 1.1,
            },
            hovertemplate="<b>%{y}</b><br>risk ratio %{x:.2f}<extra></extra>",
            name="risk ratio",
        )
    )
    figure.add_vline(x=1.0, line={"dash": "dash", "color": "#444", "width": 1})
    figure.update_layout(
        title={
            "text": (
                "Risk ratio versus the European reference"
                "<br><sub>Log axis; interval is the widest consistent with both "
                "bootstraps"
                + (
                    f" · {excluded} row(s) excluded: ratio infinite or undefined "
                    "because the allele is absent from the European reference"
                    if excluded
                    else ""
                )
                + f"<br>{note}</sub>"
            )
        },
        xaxis={"title": "P(Malaysia) / P(Europe)", "type": "log"},
        yaxis={"title": ""},
        template="plotly_white",
        height=max(340, 26 * len(frame) + 170),
        margin={"l": 300, "r": 40, "t": 120, "b": 70},
        showlegend=False,
    )
    return figure


def polypharmacy_waterfall(
    steps: list[tuple[str, float]],
    total: float,
    naive: float,
    cfg: Config,
    *,
    cohort: str = "",
) -> Any:
    """Waterfall of each drug's marginal contribution to the cumulative risk.

    Parameters
    ----------
    steps : list of tuple
        ``(drug, marginal_contribution)`` in the order the drugs were added.
    total : float
        The correlation-corrected cumulative probability.
    naive : float
        The naive independent product, drawn as a reference line.
    cfg : Config
        Active configuration.
    cohort : str, optional
        Cohort name, for the subtitle.

    Returns
    -------
    plotly.graph_objects.Figure
        An increasing waterfall ending at ``total``.

    Notes
    -----
    **The decomposition is order-dependent, and the chart says so.** A drug's
    marginal contribution is ``P(at least one among the first k) - P(at least
    one among the first k-1)``, so when two drugs share a locus the first one
    listed takes the shared risk and the second appears to add almost nothing.
    That is a property of any additive decomposition of a union, not an
    artefact: the alternative, a Shapley value over all orderings, would be
    defensible but would stop matching the "add one drug at a time" mental
    model the page is built around. The order used is the order shown.
    """
    import plotly.graph_objects as go

    note = data_mode_note(cfg)
    figure = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=["relative"] * len(steps) + ["total"],
            x=[drug.capitalize() for drug, _ in steps] + ["Cumulative"],
            y=[value for _, value in steps] + [total],
            text=[f"+{value * 100:.1f}pp" for _, value in steps]
            + [f"{total * 100:.1f}%"],
            textposition="outside",
            connector={"line": {"color": "rgba(0,0,0,0.3)"}},
            increasing={"marker": {"color": "#1b6ca8"}},
            totals={"marker": {"color": "#154360"}},
        )
    )
    if naive > total:
        figure.add_hline(
            y=naive,
            line={"dash": "dot", "color": "#c0392b", "width": 1.5},
            annotation_text=f"naive independent estimate {naive * 100:.1f}%",
            annotation_position="top left",
        )
    figure.update_layout(
        title={
            "text": (
                "Marginal contribution of each drug"
                f"<br><sub>{cohort or 'cohort'} · contributions are ORDER-DEPENDENT: "
                "a drug sharing a locus with an earlier one adds little, because the "
                f"earlier drug already counted those patients<br>{note}</sub>"
            )
        },
        yaxis={"title": "P(at least one actionable interaction)", "rangemode": "tozero"},
        xaxis={"title": ""},
        template="plotly_white",
        height=480,
        margin={"l": 70, "r": 40, "t": 120, "b": 60},
        showlegend=False,
    )
    return figure


def write_figure(
    figure: Any,
    path: Path,
    *,
    inline_js: bool = True,
    width: int = 1200,
    height: int = 600,
) -> Path:
    """Write a Plotly figure to disk.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        Figure to write.
    path : pathlib.Path
        Destination. ``.html`` writes an interactive figure; any other suffix is
        passed to Plotly's static image writer, which needs ``kaleido``.
    inline_js : bool, optional
        Embed plotly.js in the HTML rather than linking a CDN. Default True: the
        project is specified to run on a laptop with no cloud, and a chart that
        renders only with a network connection would break that.
    width, height : int, optional
        Pixel size for a static export. Ignored for HTML, which is responsive.

    Returns
    -------
    pathlib.Path
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".html":
        figure.write_html(
            path,
            include_plotlyjs=True if inline_js else "cdn",
            full_html=True,
            config={"displaylogo": False},
        )
    else:
        figure.write_image(path, width=width, height=height)
    logger.info("Wrote figure %s (%d bytes)", path.name, path.stat().st_size)
    return path


def export_headline_figures(cfg: Config) -> dict[str, Path]:
    """Render one headline figure per deliverable into the committed docs tree.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    dict of str to pathlib.Path
        Deliverable name to the written PNG.

    Notes
    -----
    ``outputs/figures`` is gitignored, and GitHub cannot render an image a clone
    does not carry, so the README's figures are written to ``docs/figures``
    instead. They come from the **same builders** the app and the API use, so a
    figure in the README and the same figure in the dashboard cannot drift; only
    the destination differs.

    The polypharmacy waterfall needs per-drug marginals, which the published
    regimen table does not carry, so one cohort is simulated here. Everything
    else is read from what the pipeline already wrote.
    """
    from mypgx.etl.build_warehouse import read_table

    out_dir = cfg.path("docs_figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    risk_gap = read_table(cfg, "risk_gap")
    written["risk_gap"] = write_figure(
        risk_gap_grouped_bar(risk_gap, cfg), out_dir / "risk_gap.png", width=1300, height=640
    )
    written["risk_ratio_forest"] = write_figure(
        risk_ratio_forest(risk_gap, cfg, max_rows=15),
        out_dir / "risk_ratio_forest.png",
        width=1300,
        height=620,
    )

    written["polypharmacy"] = write_figure(
        _regimen_waterfall(cfg), out_dir / "polypharmacy_waterfall.png", width=1200, height=560
    )

    priority = read_table(cfg, "priority_index")
    written["priority_index"] = write_figure(
        priority_bar_chart(priority, cfg), out_dir / "priority_index.png", width=1300, height=560
    )

    # Deliverable 3's figures are matplotlib, already rendered by `mypgx train`
    # and `mypgx explain`; they are copied rather than redrawn.
    import shutil

    for key, source in (
        ("model_pr_curves", cfg.path("figures") / "model" / "pr_curves.png"),
        ("model_shap_bar", cfg.path("figures") / "shap" / "shap_bar.png"),
    ):
        if source.is_file():
            target = out_dir / source.name
            shutil.copy2(source, target)
            written[key] = target
        else:
            logger.warning(
                "%s is absent; run 'mypgx train' and 'mypgx explain' before "
                "'mypgx report' to include it in the README.",
                source.name,
            )

    logger.info("Wrote %d headline figures to %s", len(written), out_dir)
    return written


def _regimen_waterfall(cfg: Config) -> Any:
    """Build the README's polypharmacy waterfall for the post-PCI regimen.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    plotly.graph_objects.Figure
        The waterfall for the first canonical regimen in the first Malaysian
        cohort, which is the example the README's narrative uses.
    """
    from mypgx.config import rng
    from mypgx.etl.build_warehouse import read_table
    from mypgx.polypharmacy.engine import assess_regimen, joint_risk_from_cohort
    from mypgx.polypharmacy.regimens import canonical_regimens
    from mypgx.simulation.monte_carlo import simulate_cohort

    annotations = read_table(cfg, "gene_drug_annotations")
    loci = read_table(cfg, "risk_loci")
    cohort_name = str(cfg.get("cohorts.malaysian")[0])
    cohort = simulate_cohort(
        loci,
        cohort_name,
        int(cfg.get("simulation.n_patients_per_cohort")),
        cfg.gene_risk_models,
        rng(cfg.seed),
        intermediate_weight=float(cfg.get("simulation.intermediate_weight")),
        seed=cfg.seed,
    )
    regimen = canonical_regimens()[0]
    drugs = [drug for drug in regimen.drugs if drug in set(annotations["drug"].astype(str))]
    result = assess_regimen(drugs, cohort, annotations, cfg, rng(cfg.seed))

    steps: list[tuple[str, float]] = []
    running = 0.0
    for index in range(len(drugs)):
        cumulative = joint_risk_from_cohort(drugs[: index + 1], cohort, annotations)
        steps.append((drugs[index], cumulative - running))
        running = cumulative

    return polypharmacy_waterfall(
        steps,
        result.p_at_least_one,
        result.p_naive_independent,
        cfg,
        cohort=cohort_name.capitalize(),
    )
