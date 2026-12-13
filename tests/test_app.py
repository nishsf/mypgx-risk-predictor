"""Tests for Phase 8: the Streamlit dashboard.

Streamlit's own ``AppTest`` runs each page script in-process and reports any
exception it raised, so "starts with no exceptions on a fresh clone" and "every
page loads in under 3 seconds after first cache warm" are *measured* here rather
than asserted by eye.

The grep in the build prompt's acceptance criteria —
``grep -L "render_disclaimer" app/pages/*.py`` returning nothing — is reproduced
as :func:`test_every_page_calls_render_disclaimer_by_name`, so a future page
cannot ship without it.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

# The pages import their own components as a top-level `components` package,
# which Streamlit makes importable by putting the app directory on sys.path.
# Tests that assert on those components need the same.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

#: Generous: the first run of a page also warms the caches, which on the
#: polypharmacy page means simulating 400,000 synthetic patients.
FIRST_RUN_TIMEOUT = 180

#: The build prompt's budget for a warm page load.
WARM_BUDGET_SECONDS = 3.0


@pytest.fixture(scope="module")
def app_dir(project_root: Path) -> Path:
    """The Streamlit app directory."""
    return project_root / "app"


@pytest.fixture(scope="module")
def page_paths(app_dir: Path) -> list[Path]:
    """Every page script, in menu order."""
    pages = sorted(app_dir.joinpath("pages").glob("*.py"))
    assert pages, "no pages found"
    return pages


def _run(path: Path, project_root: Path) -> AppTest:
    """Run one page script from the project root.

    Parameters
    ----------
    path : pathlib.Path
        Page script.
    project_root : pathlib.Path
        Repository root, so relative config and data paths resolve.

    Returns
    -------
    streamlit.testing.v1.AppTest
        The finished run.
    """
    import os

    previous = Path.cwd()
    os.chdir(project_root)
    try:
        return AppTest.from_file(str(path), default_timeout=FIRST_RUN_TIMEOUT).run()
    finally:
        os.chdir(previous)


# ---------------------------------------------------------------------------
# The mandatory disclaimer
# ---------------------------------------------------------------------------


def test_every_page_calls_render_disclaimer_by_name(page_paths: list[Path]) -> None:
    """ACCEPTANCE: `grep -L "render_disclaimer" app/pages/*.py` returns nothing.

    Reproduced as a test rather than left to a shell command, and checked by
    *name*: a page satisfying it through a helper three files away would pass
    the grep while making it meaningless.
    """
    missing = [
        path.name
        for path in page_paths
        if "render_disclaimer" not in path.read_text(encoding="utf-8")
    ]
    assert missing == []


def test_the_entry_point_also_calls_it(app_dir: Path) -> None:
    """The home page is a page too."""
    text = app_dir.joinpath("streamlit_app.py").read_text(encoding="utf-8")
    assert "render_disclaimer" in text


def test_every_page_actually_renders_the_disclaimer(
    page_paths: list[Path], project_root: Path
) -> None:
    """Calling it is necessary; rendering it is the point.

    Each page must emit the warning banner *and* the disclaimer text itself, so
    no page can be screenshotted without its qualification.
    """
    from mypgx.config import load_config

    expected = load_config(project_root / "config.yaml").disclaimer
    fragment = expected.split(".")[0]

    for path in page_paths:
        run = _run(path, project_root)
        assert run.exception == [], f"{path.name}: {run.exception}"
        warnings = " ".join(str(w.value) for w in run.warning)
        assert "not medical advice" in warnings.lower(), path.name
        rendered = " ".join(str(m.value) for m in run.markdown)
        assert fragment in rendered, path.name


def test_the_sample_mode_badge_is_an_error_banner(
    page_paths: list[Path], project_root: Path
) -> None:
    """In sample mode the badge is red, not a grey caption.

    A reader who scrolls past the disclaimer still cannot miss that every
    number on the screen is synthetic.
    """
    from components.disclaimer import SAMPLE_BANNER

    for path in page_paths:
        run = _run(path, project_root)
        errors = " ".join(str(e.value) for e in run.error)
        assert SAMPLE_BANNER in errors, path.name


# ---------------------------------------------------------------------------
# Every page starts clean
# ---------------------------------------------------------------------------


def test_the_entry_point_starts_without_exceptions(
    app_dir: Path, project_root: Path
) -> None:
    """ACCEPTANCE: `streamlit run app/streamlit_app.py` starts clean."""
    run = _run(app_dir / "streamlit_app.py", project_root)
    assert run.exception == [], run.exception
    assert run.title[0].value == "MyPGx Risk Predictor"


def test_every_page_runs_without_exceptions(
    page_paths: list[Path], project_root: Path
) -> None:
    """ACCEPTANCE: visiting each page raises nothing on a fresh clone."""
    for path in page_paths:
        run = _run(path, project_root)
        assert run.exception == [], f"{path.name}: {run.exception}"
        assert run.title, f"{path.name} rendered no title"


def test_a_warm_page_loads_within_the_budget(
    page_paths: list[Path], project_root: Path
) -> None:
    """ACCEPTANCE: every page loads in under 3 seconds after first cache warm.

    The first run of each page is discarded: it also warms the caches, which on
    the polypharmacy page means drawing 400,000 synthetic patients. The second
    run is the one the budget applies to.
    """
    slow: list[str] = []
    for path in page_paths:
        _run(path, project_root)  # warm
        started = time.perf_counter()
        run = _run(path, project_root)
        elapsed = time.perf_counter() - started
        assert run.exception == [], f"{path.name}: {run.exception}"
        if elapsed > WARM_BUDGET_SECONDS:
            slow.append(f"{path.name} took {elapsed:.2f}s")
    assert slow == []


# ---------------------------------------------------------------------------
# Page behaviour
# ---------------------------------------------------------------------------


def test_risk_gap_page_offers_a_csv_export(page_paths: list[Path], project_root: Path) -> None:
    """Page 1 exports exactly the filtered rows."""
    page = next(p for p in page_paths if p.name.startswith("1_"))
    run = _run(page, project_root)
    assert any("CSV" in str(button.label) for button in run.download_button)
    assert run.dataframe, "no table rendered"


def test_risk_gap_page_filters_by_gene(page_paths: list[Path], project_root: Path) -> None:
    """Selecting a gene narrows the table rather than reloading everything."""
    page = next(p for p in page_paths if p.name.startswith("1_"))
    run = _run(page, project_root)
    before = len(run.dataframe[0].value)
    run.multiselect[0].set_value(["HLA-B"]).run(timeout=FIRST_RUN_TIMEOUT)
    assert run.exception == []
    after = run.dataframe[0].value
    assert len(after) < before
    assert set(after["gene"].astype(str)) == {"HLA-B"}


def test_polypharmacy_page_shows_the_shared_locus_callout(
    page_paths: list[Path], project_root: Path
) -> None:
    """Page 2's default regimen shares CYP2C19, so the callout must fire."""
    page = next(p for p in page_paths if p.name.startswith("2_"))
    run = _run(page, project_root)
    assert run.exception == []
    errors = " ".join(str(e.value) for e in run.error)
    assert "Shared locus" in errors
    assert "CYP2C19" in errors
    assert "overstates the risk" in errors


def test_polypharmacy_metrics_show_the_correction(
    page_paths: list[Path], project_root: Path
) -> None:
    """The corrected and naive figures are both on screen, not just the first."""
    page = next(p for p in page_paths if p.name.startswith("2_"))
    run = _run(page, project_root)
    labels = {str(metric.label) for metric in run.metric}
    assert "P(at least one actionable interaction)" in labels
    assert "Naive independent estimate" in labels


def test_explainability_page_reports_the_leakage_audit(
    page_paths: list[Path], project_root: Path
) -> None:
    """Page 3 must state what the label-derived features bought."""
    page = next(p for p in page_paths if p.name.startswith("3_"))
    run = _run(page, project_root)
    assert run.exception == []
    errors = " ".join(str(e.value) for e in run.error)
    assert "Leakage audit" in errors
    assert "PR-AUC" in errors


def test_explainability_page_states_the_primary_metric(
    page_paths: list[Path], project_root: Path
) -> None:
    """And why PR-AUC leads, not merely that it does."""
    page = next(p for p in page_paths if p.name.startswith("3_"))
    run = _run(page, project_root)
    info = " ".join(str(i.value) for i in run.info)
    assert "PR-AUC" in info
    assert "minority" in info


def test_priority_page_explains_the_missing_patient_count(
    page_paths: list[Path], project_root: Path
) -> None:
    """Page 4 must say why the headline count is absent, not just omit it."""
    page = next(p for p in page_paths if p.name.startswith("4_"))
    run = _run(page, project_root)
    assert run.exception == []
    info = " ".join(str(i.value) for i in run.info)
    assert "adult_population" in info
    assert "not invented" in info


def test_moving_a_severity_slider_re_ranks_the_index(
    page_paths: list[Path], project_root: Path
) -> None:
    """ACCEPTANCE: changing a severity-weight slider re-ranks the index live.

    The slider is the honest part of this page: the severity weights are the one
    input with no empirical backing, so a reader must be able to move them and
    watch what happens. Here the raw indices are compared before and after.
    """
    page = next(p for p in page_paths if p.name.startswith("4_"))
    run = _run(page, project_root)
    assert run.exception == []
    assert run.slider, "no severity sliders rendered"

    baseline = run.dataframe[0].value.copy()
    sliders = {str(slider.label): slider for slider in run.slider}
    assert "sjs ten" in sliders, sorted(sliders)

    target = sliders["sjs ten"]
    target.set_value(float(target.max)).run(timeout=FIRST_RUN_TIMEOUT)
    assert run.exception == []

    adjusted = run.dataframe[0].value
    sjs_before = baseline.loc[baseline["severity_category"] == "sjs_ten"]
    sjs_after = adjusted.loc[adjusted["severity_category"] == "sjs_ten"]
    assert not sjs_before.empty and not sjs_after.empty
    assert (
        float(sjs_after["priority_index"].max())
        > float(sjs_before["priority_index"].max())
    ), "raising the sjs_ten weight did not raise its priority index"

    warnings = " ".join(str(w.value) for w in run.warning)
    assert "weights below are yours" in warnings


def test_the_priority_page_warns_when_prevalence_outranks_severity(
    page_paths: list[Path], project_root: Path
) -> None:
    """The index's sharpest limitation is surfaced, not buried in the docs."""
    page = next(p for p in page_paths if p.name.startswith("4_"))
    run = _run(page, project_root)
    warnings = " ".join(str(w.value) for w in run.warning)
    assert "Prevalence is outranking severity" in warnings
    assert "clinical decision support tool would rank these in the opposite" in warnings


def test_methods_page_states_the_data_gap(
    page_paths: list[Path], project_root: Path
) -> None:
    """Page 5 must name the populations that are absent from every figure."""
    page = next(p for p in page_paths if p.name.startswith("5_"))
    run = _run(page, project_root)
    assert run.exception == []
    warnings = " ".join(str(w.value) for w in run.warning)
    assert "Orang Asli" in warnings
    assert "Sabah and Sarawak" in warnings
    assert "nobody has measured it" in warnings


def test_methods_page_renders_the_documents(
    page_paths: list[Path], project_root: Path
) -> None:
    """Methodology, provenance and assumptions are rendered, not linked."""
    page = next(p for p in page_paths if p.name.startswith("5_"))
    run = _run(page, project_root)
    rendered = " ".join(str(m.value) for m in run.markdown)
    assert "Hardy" in rendered
    assert "A6.3" in rendered or "assumptions" in rendered.lower()


# ---------------------------------------------------------------------------
# Shared figure builders
# ---------------------------------------------------------------------------


def test_all_figures_come_from_the_shared_module(page_paths: list[Path]) -> None:
    """No page draws its own chart: the app, the API and the report share one set.

    A page constructing a ``plotly.graph_objects.Figure`` inline would be able to
    drift from the same figure elsewhere, which is the thing
    ``mypgx.viz.charts`` exists to prevent. Reading a pre-rendered PNG is fine —
    those come from the pipeline.
    """
    offenders = [
        path.name
        for path in page_paths
        if "plotly.graph_objects" in path.read_text(encoding="utf-8")
        or "import plotly.express" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_charts_module_supplies_every_app_figure() -> None:
    """The builders the pages import all exist and are exported."""
    from mypgx.viz import charts

    for name in (
        "risk_gap_grouped_bar",
        "risk_ratio_forest",
        "polypharmacy_waterfall",
        "priority_bar_chart",
        "imputation_caption",
    ):
        assert name in charts.__all__
        assert callable(getattr(charts, name))


def test_imputation_caption_names_the_proxy(project_root: Path) -> None:
    """The marker says a proxy was used; the caption must say which one."""
    from mypgx.config import load_config
    from mypgx.etl.build_warehouse import read_table
    from mypgx.viz.charts import imputation_caption

    cfg = load_config(project_root / "config.yaml")
    frequencies = read_table(cfg, "allele_frequencies")
    caption = imputation_caption(frequencies, ["CYP2C19"])
    assert "IMPUTED" in caption
    assert "proxy" in caption
    assert "CYP2C19" in caption


def test_imputation_caption_is_empty_when_nothing_is_imputed() -> None:
    """No caption where there is nothing to disclose."""
    import pandas as pd

    from mypgx.viz.charts import imputation_caption

    frame = pd.DataFrame(
        {"gene": ["G"], "is_imputed": [False], "imputation_note": [""]}
    )
    assert imputation_caption(frame) == ""


def test_charts_carry_the_data_mode(project_root: Path) -> None:
    """Every figure says what it was built from; a chart outlives its caption."""
    from mypgx.config import load_config
    from mypgx.etl.build_warehouse import read_table
    from mypgx.viz.charts import (
        SYNTHETIC_BANNER,
        risk_gap_grouped_bar,
        risk_ratio_forest,
    )

    cfg = load_config(project_root / "config.yaml")
    risk_gap = read_table(cfg, "risk_gap")
    for figure in (risk_gap_grouped_bar(risk_gap, cfg), risk_ratio_forest(risk_gap, cfg)):
        assert SYNTHETIC_BANNER in figure.layout.title.text


def test_the_forest_plot_reports_how_many_rows_it_excluded(
    project_root: Path,
) -> None:
    """An infinite ratio cannot go on a log axis, and must not vanish silently."""
    from mypgx.config import load_config
    from mypgx.etl.build_warehouse import read_table
    from mypgx.viz.charts import risk_ratio_forest

    cfg = load_config(project_root / "config.yaml")
    risk_gap = read_table(cfg, "risk_gap")
    title = risk_ratio_forest(risk_gap, cfg).layout.title.text
    excluded = int((~risk_gap["risk_ratio"].astype(float).between(0, 1e308)).sum())
    if excluded:
        assert "excluded" in title


def test_empty_inputs_still_produce_an_explained_figure(project_root: Path) -> None:
    """A missing chart looks like a crash; an empty one that explains itself does not."""
    import pandas as pd

    from mypgx.config import load_config
    from mypgx.viz.charts import (
        priority_bar_chart,
        risk_gap_grouped_bar,
        risk_ratio_forest,
    )

    cfg = load_config(project_root / "config.yaml")
    empty = pd.DataFrame()
    for figure in (
        risk_gap_grouped_bar(empty, cfg),
        risk_ratio_forest(empty, cfg),
        priority_bar_chart(empty, cfg),
    ):
        assert figure.layout.annotations
        assert str(figure.layout.annotations[0].text).strip()
