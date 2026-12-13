"""Tests for the Typer command-line interface.

The CLI is the surface a reviewer actually touches, and until Phase 9 it had no
test at all — the coverage gate exposed 188 statements with nothing exercising
them. These tests run every command through Typer's ``CliRunner``, against the
committed sample data, with every output redirected into a temporary tree so the
repository's own ``data/processed`` and ``outputs`` are untouched.

What is asserted is the *contract*: exit codes, the counts printed, and the
specific warnings a reader must not miss — the synthetic-data banner, the null
adult-population denominator, the leakage-audit delta.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mypgx.cli import app

#: The full pipeline runs inside one module-scoped fixture; training alone takes
#: a dozen seconds.
runner = CliRunner()


@pytest.fixture(scope="module")
def staging(
    project_root: Path, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Path]:
    """A config.yaml whose outputs all land in a temporary tree.

    Yields
    ------
    pathlib.Path
        Path to the rewritten config file, to pass as ``--config``.

    Notes
    -----
    ``data/sample`` and ``data/seed`` are left where they are, so the commands
    read the same committed inputs a user would.
    """
    import yaml

    out = tmp_path_factory.mktemp("cli")
    raw = yaml.safe_load((project_root / "config.yaml").read_text(encoding="utf-8"))
    raw["paths"] = {
        **raw["paths"],
        "data_processed": str(out / "processed"),
        "duckdb": str(out / "processed" / "mypgx.duckdb"),
        "outputs": str(out / "outputs"),
        "figures": str(out / "outputs" / "figures"),
        "tables": str(out / "outputs" / "tables"),
        "models": str(out / "outputs" / "models"),
        "reports": str(out / "outputs" / "reports"),
    }
    config_path = project_root / "config.cli-test.yaml"
    config_path.write_text(
        yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    previous = Path.cwd()
    os.chdir(project_root)
    try:
        yield config_path
    finally:
        os.chdir(previous)
        config_path.unlink(missing_ok=True)


def _invoke(args: list[str], config_path: Path) -> object:
    """Run one CLI command against the staged configuration.

    Parameters
    ----------
    args : list of str
        Command and its options, without ``--config``.
    config_path : pathlib.Path
        The staged config file.

    Returns
    -------
    click.testing.Result
        The finished invocation.
    """
    return runner.invoke(app, [*args, "--config", str(config_path)])


# ---------------------------------------------------------------------------
# info and check-data
# ---------------------------------------------------------------------------


def test_info_prints_the_effective_configuration(staging: Path) -> None:
    """`mypgx info` must show the seed, the mode and the config hash."""
    result = _invoke(["info"], staging)
    assert result.exit_code == 0, result.output
    assert "random seed    : 42" in result.output
    assert "data mode      : sample" in result.output
    assert "config hash" in result.output


def test_info_shouts_about_synthetic_data(staging: Path) -> None:
    """Nobody should be able to run this and miss that the figures are synthetic."""
    result = _invoke(["info"], staging)
    assert "SYNTHETIC SAMPLE DATA" in result.output
    assert "illustrative, not a real population estimate" in result.output


def test_check_data_passes_on_the_committed_sample_set(staging: Path) -> None:
    """A fresh clone must verify with zero downloads."""
    result = _invoke(["check-data"], staging)
    assert result.exit_code == 0, result.output
    assert "check-data: OK" in result.output
    assert "mode=sample" in result.output


def test_check_data_verbose_shows_full_digests(staging: Path) -> None:
    """`--verbose` prints the whole SHA-256, not a prefix."""
    result = _invoke(["check-data", "--verbose"], staging)
    assert result.exit_code == 0
    digests = [
        token
        for line in result.output.splitlines()
        for token in line.split()
        if len(token) == 64 and all(c in "0123456789abcdef" for c in token)
    ]
    assert digests


def test_check_data_fails_in_real_mode_without_the_downloads(
    staging: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real mode must refuse rather than silently fall back to the sample set."""
    monkeypatch.setenv("MYPGX_DATA_MODE", "real")
    result = _invoke(["check-data"], staging)
    assert result.exit_code == 1
    assert "check-data: FAILED" in result.output
    assert "data" in result.output and "README.md" in result.output


# ---------------------------------------------------------------------------
# The pipeline, in order
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def after_etl(staging: Path) -> object:
    """Run ``mypgx etl`` once for the module."""
    result = _invoke(["etl"], staging)
    assert result.exit_code == 0, result.output
    return result


def test_etl_builds_the_warehouse(after_etl: object, staging: Path) -> None:
    """Row counts per table, a total, and the two output locations."""
    output = after_etl.output  # type: ignore[attr-defined]
    assert "etl: OK" in output
    assert "gene_drug_annotations" in output
    assert "TOTAL" in output
    assert "Warehouse:" in output


@pytest.fixture(scope="module")
def after_simulate(after_etl: object, staging: Path) -> object:
    """Run ``mypgx simulate`` once for the module."""
    result = _invoke(["simulate"], staging)
    assert result.exit_code == 0, result.output
    return result


def test_simulate_reports_the_cohorts_and_the_gap(after_simulate: object) -> None:
    """400,000 synthetic patients across four cohorts."""
    output = after_simulate.output  # type: ignore[attr-defined]
    assert "simulate: OK" in output
    assert "400,000" in output
    assert "risk_gap_rows" in output


@pytest.fixture(scope="module")
def after_polypharmacy(after_simulate: object, staging: Path) -> object:
    """Run ``mypgx polypharmacy`` once for the module."""
    result = _invoke(["polypharmacy"], staging)
    assert result.exit_code == 0, result.output
    return result


def test_polypharmacy_reports_the_shared_locus_rows(
    after_polypharmacy: object,
) -> None:
    """The count of rows carrying a correlation correction is the headline."""
    output = after_polypharmacy.output  # type: ignore[attr-defined]
    assert "polypharmacy: OK" in output
    assert "rows_with_shared_locus" in output


@pytest.fixture(scope="module")
def after_train(after_simulate: object, staging: Path) -> object:
    """Run ``mypgx train`` once for the module."""
    result = _invoke(["train"], staging)
    assert result.exit_code == 0, result.output
    return result


def test_train_prints_the_model_comparison(after_train: object) -> None:
    """Mean and standard deviation per model, and a named winner."""
    output = after_train.output  # type: ignore[attr-defined]
    assert "train: OK" in output
    assert "MODEL COMPARISON" in output
    assert "ROC-AUC" in output and "PR-AUC" in output and "BRIER" in output
    assert "winner by pr_auc" in output
    for model in ("logistic_regression", "random_forest", "lightgbm", "xgboost"):
        assert model in output


def test_train_prints_the_leakage_audit(after_train: object) -> None:
    """The gain from label-derived features is stated, with what it means.

    A reader must not be able to see the audit model's score without being told
    that it comes from reading the label.
    """
    output = after_train.output  # type: ignore[attr-defined]
    assert "LEAKAGE AUDIT" in output
    assert "those features encode the label" in output


@pytest.fixture(scope="module")
def after_explain(after_train: object, staging: Path) -> object:
    """Run ``mypgx explain`` once for the module."""
    result = _invoke(["explain"], staging)
    assert result.exit_code == 0, result.output
    return result


def test_explain_lists_the_figures_it_wrote(after_explain: object) -> None:
    """Including the four named local waterfalls."""
    output = after_explain.output  # type: ignore[attr-defined]
    assert "explain: OK" in output
    assert "shap_beeswarm.png" in output
    assert "waterfall_CYP2C19_clopidogrel.png" in output


@pytest.fixture(scope="module")
def after_policy(after_simulate: object, staging: Path) -> object:
    """Run ``mypgx policy`` once for the module."""
    result = _invoke(["policy"], staging)
    assert result.exit_code == 0, result.output
    return result


def test_policy_prints_the_ranked_index(after_policy: object) -> None:
    """Rank, the three factors, the index and the score, per pair."""
    output = after_policy.output  # type: ignore[attr-defined]
    assert "policy: OK" in output
    assert "NATIONAL SCREENING PRIORITY INDEX" in output
    assert "P_MY" in output and "W_SEV" in output and "PREV" in output
    assert "simvastatin" in output


def test_policy_explains_the_missing_patient_count(after_policy: object) -> None:
    """The headline count is absent, and the reason must be printed."""
    output = after_policy.output  # type: ignore[attr-defined]
    assert "n/a" in output
    assert "adult_population is null" in output
    assert "no guessed" in output.lower()


def test_policy_prints_the_rank_stability_panel(after_policy: object) -> None:
    """The exhaustive scan and its result, not just the ranking."""
    output = after_policy.output  # type: ignore[attr-defined]
    assert "RANK STABILITY" in output
    assert "exhaustive_corners" in output
    assert "always_top_5" in output


def test_policy_names_the_share_provenance(after_policy: object) -> None:
    """A national figure must say whose demography it used."""
    assert "population shares:" in after_policy.output  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Failure modes
# ---------------------------------------------------------------------------


def test_explain_before_train_names_the_fix(
    project_root: Path, tmp_path: Path
) -> None:
    """A 'no model' failure must name ``mypgx train``, not just fail."""
    import yaml

    raw = yaml.safe_load((project_root / "config.yaml").read_text(encoding="utf-8"))
    raw["paths"] = {**raw["paths"], "models": str(tmp_path / "empty-models")}
    config_path = project_root / "config.cli-nomodel.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    previous = Path.cwd()
    os.chdir(project_root)
    try:
        result = runner.invoke(app, ["explain", "--config", str(config_path)])
    finally:
        os.chdir(previous)
        config_path.unlink(missing_ok=True)

    assert result.exit_code != 0
    assert "mypgx train" in str(result.exception) or "mypgx train" in result.output


def test_an_unknown_command_exits_non_zero() -> None:
    """A typo must not silently do nothing."""
    result = runner.invoke(app, ["simulatte"])
    assert result.exit_code != 0


def test_no_arguments_prints_the_help(staging: Path) -> None:
    """`no_args_is_help` keeps a bare `mypgx` from being a no-op."""
    result = runner.invoke(app, [])
    assert "check-data" in result.output
    assert "polypharmacy" in result.output


def test_all_refuses_to_build_on_unverified_inputs(
    staging: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`mypgx all` runs check-data first and stops when it fails.

    Building on inputs that failed verification is how a pipeline produces
    numbers that look plausible and are wrong. The refusal is cheap to test in
    real mode, where the manual downloads are absent by design.
    """
    monkeypatch.setenv("MYPGX_DATA_MODE", "real")
    result = _invoke(["all"], staging)
    assert result.exit_code == 1
    assert "refusing to build on unverified inputs" in result.output


@pytest.fixture(scope="module")
def after_all(
    project_root: Path, tmp_path_factory: pytest.TempPathFactory
) -> object:
    """Run `mypgx all` once, into its own tree.

    Definition of done #1 is that this command runs the whole pipeline end to
    end and exits 0, so the suite runs it rather than inspecting it. A separate
    staging tree keeps it from racing the per-stage fixtures above.
    """
    import os

    import yaml

    out = tmp_path_factory.mktemp("cli-all")
    raw = yaml.safe_load((project_root / "config.yaml").read_text(encoding="utf-8"))
    raw["paths"] = {
        **raw["paths"],
        "data_processed": str(out / "processed"),
        "duckdb": str(out / "processed" / "mypgx.duckdb"),
        "outputs": str(out / "outputs"),
        "figures": str(out / "outputs" / "figures"),
        "tables": str(out / "outputs" / "tables"),
        "models": str(out / "outputs" / "models"),
        "reports": str(out / "outputs" / "reports"),
    }
    config_path = project_root / "config.cli-all.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    previous = Path.cwd()
    os.chdir(project_root)
    try:
        return runner.invoke(app, ["all", "--config", str(config_path)])
    finally:
        os.chdir(previous)
        config_path.unlink(missing_ok=True)


def test_all_runs_the_whole_pipeline_and_exits_zero(after_all: object) -> None:
    """DEFINITION OF DONE #1: end to end, under five minutes, exit 0."""
    result = after_all
    assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
    output = result.output  # type: ignore[attr-defined]
    assert "all: OK" in output
    for stage in ("etl", "simulate", "polypharmacy", "train", "explain", "policy"):
        assert f"=== {stage} ===" in output, stage
    assert "STAGE TIMINGS" in output
    assert "TOTAL" in output


def test_all_shouts_that_the_output_is_synthetic(after_all: object) -> None:
    """A pipeline run must not end quietly in sample mode."""
    output = after_all.output  # type: ignore[attr-defined]
    assert "SYNTHETIC" in output
    assert "data/raw/README.md" in output


def test_all_completes_within_the_five_minute_budget(after_all: object) -> None:
    """The project targets five minutes on the sample dataset; it reports its own."""
    import re

    output = after_all.output  # type: ignore[attr-defined]
    match = re.search(r"all: OK in ([\d.]+)s", output)
    assert match, output
    assert float(match.group(1)) < 300.0, match.group(1)


def test_all_wires_every_stage_in_dependency_order(staging: Path) -> None:
    """The stage list and the implemented builders must not drift apart.

    The pipeline itself is executed end to end by the reproducibility proof,
    which runs all six builders twice; this asserts the CLI calls the same six,
    in the order each stage's inputs require.
    """
    import inspect

    from mypgx.cli import run_all

    source = inspect.getsource(run_all)
    order = [
        source.index(f'("{name}"')
        for name in (
            "etl",
            "simulate",
            "polypharmacy",
            "train",
            "explain",
            "policy",
        )
    ]
    assert order == sorted(order), "stages are not wired in dependency order"
    assert "--skip-checks" in source


def test_report_writes_the_readme_figures(staging: Path, project_root: Path) -> None:
    """`mypgx report` refreshes the committed figures the README links to."""
    result = _invoke(["report"], staging)
    assert result.exit_code == 0, result.output
    assert "report: OK" in result.output
    assert "risk_gap.png" in result.output
    assert (project_root / "docs" / "figures" / "risk_gap.png").is_file()


def test_every_command_is_registered(staging: Path) -> None:
    """The help text and the implemented commands must not drift apart."""
    result = runner.invoke(app, ["--help"])
    for command in (
        "info",
        "check-data",
        "etl",
        "simulate",
        "polypharmacy",
        "train",
        "explain",
        "policy",
        "all",
    ):
        assert command in result.output
