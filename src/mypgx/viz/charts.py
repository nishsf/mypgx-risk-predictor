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

__all__ = ["SYNTHETIC_BANNER", "data_mode_note", "priority_bar_chart", "write_figure"]

logger = get_logger(__name__)

#: Stamped on every figure built in sample mode.
SYNTHETIC_BANNER = (
    "SYNTHETIC SAMPLE DATA — illustrative only, not a population estimate"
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


def write_figure(figure: Any, path: Path, *, inline_js: bool = True) -> Path:
    """Write a Plotly figure to disk.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        Figure to write.
    path : pathlib.Path
        Destination. ``.html`` writes an interactive figure; any other suffix is
        passed to Plotly's static image writer.
    inline_js : bool, optional
        Embed plotly.js in the HTML rather than linking a CDN. Default True: the
        project is specified to run on a laptop with no cloud, and a chart that
        renders only with a network connection would break that.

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
    else:  # pragma: no cover - needs the optional kaleido backend
        figure.write_image(path)
    logger.info("Wrote figure %s (%d bytes)", path.name, path.stat().st_size)
    return path
