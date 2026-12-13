"""Typer command-line interface.

Each command is a thin wrapper over a module; no analysis logic lives here.
Commands belonging to phases that are not yet implemented exit with a clear
message naming the phase, rather than failing with an import error.

Examples
--------
::

    mypgx info
    mypgx check-data
    mypgx etl
    mypgx all
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Annotated, cast

import pandas as pd
import typer

from mypgx.config import Config, load_config, set_global_seed
from mypgx.etl.build_warehouse import build as build_warehouse
from mypgx.etl.download_check import check_inputs
from mypgx.logging_utils import get_logger
from mypgx.modeling.explain import build as build_explanations
from mypgx.modeling.train import build as build_training
from mypgx.policy.priority_index import build as build_policy
from mypgx.polypharmacy.engine import build as build_polypharmacy
from mypgx.simulation.risk_gap import build as build_simulation

__all__ = ["app", "main"]

app = typer.Typer(
    name="mypgx",
    help=(
        "MyPGx Risk Predictor — population pharmacogenomic risk analytics for "
        "Malaysia's multi-ethnic population. Outputs are population-level "
        "statistical estimates, never individual genetic diagnoses."
    ),
    no_args_is_help=True,
    add_completion=False,
)

logger = get_logger("mypgx.cli")

#: Shared ``--config`` option, so every command resolves the same file.
ConfigOption = Annotated[
    str,
    typer.Option("--config", "-c", help="Path to config.yaml.", show_default=True),
]


def _bootstrap(config_path: str) -> Config:
    """Load configuration and seed the process-wide generators.

    Parameters
    ----------
    config_path : str
        Path passed on the command line.

    Returns
    -------
    Config
        The loaded configuration.
    """
    cfg = load_config(config_path)
    set_global_seed(cfg.seed)
    logger.debug(
        "Loaded config: seed=%s data_mode=%s input_dir=%s",
        cfg.seed,
        cfg.data_mode,
        cfg.input_dir,
    )
    return cfg


def _not_yet(stage: str, phase: int) -> None:
    """Abort with a message naming the phase that implements ``stage``.

    Parameters
    ----------
    stage : str
        Command name the user invoked.
    phase : int
        Build phase that implements it.

    Raises
    ------
    typer.Exit
        Always, with exit code 2.
    """
    typer.secho(
        f"'mypgx {stage}' is implemented in Phase {phase}, which has not been "
        "built yet. Run 'mypgx info' to see the current scaffold state.",
        fg=typer.colors.YELLOW,
        err=True,
    )
    raise typer.Exit(code=2)


@app.command()
def info(config: ConfigOption = "config.yaml") -> None:
    """Print the effective configuration summary and exit."""
    cfg = _bootstrap(config)
    typer.echo(f"project        : {cfg.get('project.name')} v{cfg.version}")
    typer.echo(f"project root   : {cfg.root}")
    typer.echo(f"random seed    : {cfg.seed}")
    typer.echo(f"data mode      : {cfg.data_mode}")
    typer.echo(f"input dir      : {cfg.input_dir}")
    typer.echo(f"warehouse      : {cfg.path('duckdb')}")
    typer.echo(f"genes          : {', '.join(cfg.genes)}")
    typer.echo(f"cohorts        : {', '.join(cfg.cohorts)}")
    typer.echo(f"config hash    : {cfg.hash[:16]}...")
    if cfg.data_mode == "sample":
        typer.secho(
            "\nSYNTHETIC SAMPLE DATA — every figure produced in this mode is "
            "illustrative, not a real population estimate.",
            fg=typer.colors.RED,
            bold=True,
        )


@app.command(name="check-data")
def check_data(
    config: ConfigOption = "config.yaml",
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Show full SHA-256 digests.")
    ] = False,
) -> None:
    """Verify presence, checksums and schemas of every expected input file.

    Downloads nothing. Exits 0 when every required file is present and valid,
    and 1 with a pointer to ``data/raw/README.md`` otherwise.
    """
    cfg = _bootstrap(config)
    report = check_inputs(cfg)

    name_width = max(len(c.expected.relative_path) for c in report.checks) + 2
    typer.echo(
        f"{'FILE':<{name_width}}{'ROOT':<10}{'PRESENT':<9}{'ROWS':>7}  "
        f"{'SCHEMA':<8}{'SHA-256':<18}NOTE"
    )
    typer.echo("-" * (name_width + 60))
    for check in report.checks:
        if not check.present:
            present, colour = "no", typer.colors.RED
        else:
            present, colour = "yes", typer.colors.GREEN
        schema = {True: "ok", False: "FAIL", None: "-"}[check.schema_ok]
        digest = check.sha256 if verbose else check.sha256[:16]
        rows = "-" if check.row_count is None else str(check.row_count)
        typer.secho(
            f"{check.expected.relative_path:<{name_width}}"
            f"{check.expected.root:<10}{present:<9}{rows:>7}  "
            f"{schema:<8}{digest:<18}{check.message}",
            fg=colour if not check.ok else None,
        )

    present_count = sum(1 for c in report.checks if c.present)
    typer.echo(
        f"\n{present_count}/{len(report.checks)} files present | mode={report.data_mode} "
        f"| input_dir={report.input_dir}"
    )
    for note in report.notes:
        typer.secho(f"NOTE: {note}", fg=typer.colors.YELLOW)

    if report.ok:
        typer.secho("\ncheck-data: OK", fg=typer.colors.GREEN, bold=True)
        raise typer.Exit(code=0)

    for check in report.missing_required:
        typer.secho(f"MISSING: {check.path}", fg=typer.colors.RED, err=True)
    for check in report.schema_failures:
        typer.secho(
            f"INVALID: {check.expected.relative_path}: {check.message}",
            fg=typer.colors.RED,
            err=True,
        )
    typer.secho(
        f"\ncheck-data: FAILED. Follow the manual download instructions in "
        f"{cfg.root / 'data' / 'raw' / 'README.md'}, or set data_mode: sample in "
        "config.yaml to run on the committed synthetic dataset.",
        fg=typer.colors.RED,
        bold=True,
        err=True,
    )
    raise typer.Exit(code=1)


@app.command()
def etl(config: ConfigOption = "config.yaml") -> None:
    """Build the Parquet + DuckDB warehouse from the input files.

    Idempotent: re-running on unchanged inputs rewrites byte-identical Parquet.
    """
    cfg = _bootstrap(config)
    counts = build_warehouse(cfg)
    elapsed = counts.pop("_elapsed_ms", 0)

    width = max(len(name) for name in counts) + 2
    typer.echo(f"{'TABLE':<{width}}{'ROWS':>10}")
    typer.echo("-" * (width + 10))
    for name, rows in counts.items():
        typer.echo(f"{name:<{width}}{rows:>10,}")
    typer.echo(f"{'TOTAL':<{width}}{sum(counts.values()):>10,}")
    typer.echo(f"\nWarehouse: {cfg.path('duckdb')}")
    typer.echo(f"Parquet:   {cfg.path('data_processed')}")
    typer.secho(f"etl: OK in {elapsed / 1000:.2f}s", fg=typer.colors.GREEN, bold=True)


@app.command()
def simulate(config: ConfigOption = "config.yaml") -> None:
    """Simulate cohorts, bootstrap confidence intervals and build the risk gap."""
    cfg = _bootstrap(config)
    summary = build_simulation(cfg)
    elapsed = float(str(summary.pop("_elapsed_ms", 0)))

    width = max(len(name) for name in summary) + 2
    for name, value in summary.items():
        typer.echo(f"{name:<{width}}{value:>12,}")
    typer.echo(f"\nRisk gap:  {cfg.path('tables') / 'risk_gap.csv'}")
    typer.echo(f"Cohorts:   {cfg.path('data_processed') / 'cohort_risk.parquet'}")
    typer.secho(
        f"simulate: OK in {elapsed / 1000:.2f}s", fg=typer.colors.GREEN, bold=True
    )


@app.command()
def polypharmacy(config: ConfigOption = "config.yaml") -> None:
    """Assess cumulative risk across the canonical drug regimens."""
    cfg = _bootstrap(config)
    summary = build_polypharmacy(cfg)
    elapsed = float(str(summary.pop("_elapsed_ms", 0)))

    width = max(len(name) for name in summary) + 2
    for name, value in summary.items():
        typer.echo(f"{name:<{width}}{value:>12,}")
    typer.echo(f"\nRegimens:  {cfg.path('tables') / 'polypharmacy_regimens.csv'}")
    typer.secho(
        f"polypharmacy: OK in {elapsed / 1000:.2f}s", fg=typer.colors.GREEN, bold=True
    )


@app.command()
def train(config: ConfigOption = "config.yaml") -> None:
    """Benchmark and calibrate the actionability classifiers.

    Folds are grouped by gene, so no gene appears in both the train and the
    test half of any fold. The primary model carries no evidence-level
    feature; the leakage-audit model is reported separately.
    """
    cfg = _bootstrap(config)
    summary = build_training(cfg)
    elapsed = float(str(summary.pop("_elapsed_ms", 0)))
    comparison = cast("pd.DataFrame", summary.pop("_comparison"))
    best = str(summary.pop("_best_model", ""))
    calibration = str(summary.pop("_calibration", ""))
    audit_delta = cast("dict[str, float]", summary.pop("_audit_delta", {}))
    warnings = cast("list[str]", summary.pop("_warnings", []))

    for message in warnings:
        typer.secho(f"WARNING: {message}", fg=typer.colors.YELLOW, bold=True, err=True)

    width = max(len(name) for name in summary) + 2
    for name, value in summary.items():
        typer.echo(f"{name:<{width}}{value:>12,}")

    typer.echo("\nMODEL COMPARISON (mean +/- std over gene-grouped folds)")
    header = (
        f"{'MODEL':<22}{'ROC-AUC':>18}{'PR-AUC':>18}{'BRIER':>18}{'F1':>18}"
    )
    typer.echo(header)
    typer.echo("-" * len(header))
    for row in comparison.to_dict("records"):
        typer.echo(
            f"{row['model']:<22}"
            f"{row['roc_auc_mean']:>11.3f} +-{row['roc_auc_std']:<6.3f}"
            f"{row['average_precision_mean']:>11.3f} +-{row['average_precision_std']:<6.3f}"
            f"{row['brier_score_mean']:>11.3f} +-{row['brier_score_std']:<6.3f}"
            f"{row['f1_mean']:>11.3f} +-{row['f1_std']:<6.3f}"
        )
    typer.secho(
        f"\nwinner by {cfg.get('modeling.primary_metric')}: {best} "
        f"(calibration: {calibration})",
        fg=typer.colors.GREEN,
        bold=True,
    )
    if audit_delta:
        typer.echo("\nLEAKAGE AUDIT: PR-AUC gained by admitting label-derived features")
        for name, delta in sorted(audit_delta.items()):
            typer.echo(f"  {name:<20}{delta:+.3f}")
        typer.secho(
            "  A large positive delta is the point of the audit, not a better "
            "model: those features encode the label.",
            fg=typer.colors.YELLOW,
        )

    typer.echo(f"\nComparison: {cfg.path('tables') / 'model_comparison.csv'}")
    typer.echo(f"Model card: {cfg.path('models') / 'model_card.json'}")
    typer.secho(f"train: OK in {elapsed / 1000:.2f}s", fg=typer.colors.GREEN, bold=True)


@app.command()
def explain(config: ConfigOption = "config.yaml") -> None:
    """Produce SHAP global and local explanations for the calibrated model."""
    cfg = _bootstrap(config)
    summary = build_explanations(cfg)
    elapsed = float(str(summary.pop("_elapsed_ms", 0)))
    figures = cast("list[str]", summary.pop("_figures", []))

    width = max(len(name) for name in summary) + 2
    for name, value in summary.items():
        typer.echo(f"{name:<{width}}{value:>12,}")
    for name in figures:
        typer.echo(f"  figure: {name}")
    typer.echo(f"\nFigures: {cfg.path('figures') / 'shap'}")
    typer.secho(f"explain: OK in {elapsed / 1000:.2f}s", fg=typer.colors.GREEN, bold=True)


@app.command()
def policy(config: ConfigOption = "config.yaml") -> None:
    """Compute the National Screening Priority Index and its rank stability.

    Refuses to run without census population shares: equal ethnic shares are a
    fabricated demography, not a conservative default.
    """
    cfg = _bootstrap(config)
    summary = build_policy(cfg)
    elapsed = float(str(summary.pop("_elapsed_ms", 0)))
    index = cast("pd.DataFrame", summary.pop("_index"))
    stability = cast("pd.DataFrame", summary.pop("_stability"))
    shares_source = str(summary.pop("_shares_source", ""))
    chart = str(summary.pop("_chart", ""))

    width = max(len(name) for name in summary) + 2
    for name, value in summary.items():
        typer.echo(f"{name:<{width}}{value:>12,}")
    typer.echo(f"\npopulation shares: {shares_source}")

    if index.empty:
        typer.secho(
            "No pair could be scored; see priority_index_missing_prevalence.csv.",
            fg=typer.colors.YELLOW,
            bold=True,
        )
    else:
        typer.echo("\nNATIONAL SCREENING PRIORITY INDEX")
        header = (
            f"{'RANK':<6}{'DRUG':<16}{'GENE':<10}{'P_MY':>9}{'W_SEV':>7}"
            f"{'PREV':>9}{'INDEX':>11}{'SCORE':>8}{'PATIENTS':>12}"
        )
        typer.echo(header)
        typer.echo("-" * len(header))
        for row in index.to_dict("records"):
            patients = row["estimated_affected_patients"]
            shown = "n/a" if pd.isna(patients) else f"{patients:,.0f}"
            typer.echo(
                f"{int(row['rank']):<6}{row['drug']:<16}{row['gene']:<10}"
                f"{row['p_my']:>9.4f}{row['severity_weight']:>7.1f}"
                f"{row['prevalence']:>9.4f}{row['priority_index']:>11.5f}"
                f"{row['priority_score_0_100']:>8.1f}{shown:>12}"
            )

    no_denominator = (
        not index.empty and bool(index["estimated_affected_patients"].isna().all())
    )
    if no_denominator:
        typer.secho(
            "\nestimated_affected_patients is n/a: policy.adult_population is null "
            "in config.yaml. Source the adult denominator from DOSM; no guessed "
            "denominator is substituted.",
            fg=typer.colors.YELLOW,
        )

    if not stability.empty:
        top_k = int(stability.iloc[0]["k"])
        scenarios = int(stability.iloc[0]["n_scenarios"])
        typer.echo(
            f"\nRANK STABILITY under +/-"
            f"{100 * float(cfg.get('policy.weight_perturbation')):.0f}% on every "
            f"severity weight ({scenarios} {stability.attrs.get('method', '')} "
            f"scenarios)"
        )
        typer.echo(
            f"{'DRUG':<16}{'GENE':<10}{'BASE':>6}{'BEST':>6}{'WORST':>7}"
            f"{'TOP-' + str(top_k):>9}"
        )
        for row in stability.to_dict("records"):
            typer.echo(
                f"{row['drug']:<16}{row['gene']:<10}{int(row['baseline_rank']):>6}"
                f"{int(row['best_rank']):>6}{int(row['worst_rank']):>7}"
                f"{100 * float(row['top_k_stability']):>8.0f}%"
            )

    typer.echo(f"\nIndex:     {cfg.path('tables') / 'priority_index.csv'}")
    typer.echo(f"Stability: {cfg.path('tables') / 'priority_rank_stability.csv'}")
    typer.echo(f"Chart:     {chart}")
    typer.secho(f"policy: OK in {elapsed / 1000:.2f}s", fg=typer.colors.GREEN, bold=True)


@app.command()
def report(config: ConfigOption = "config.yaml") -> None:
    """Render the README's headline figures into the committed docs tree.

    ``outputs/figures`` is gitignored and GitHub cannot render an image a clone
    does not carry, so the four deliverables' figures are written to
    ``docs/figures`` as well. They come from the same builders the app and the
    API use, so the README and the dashboard cannot show different charts.
    """
    cfg = _bootstrap(config)
    from mypgx.viz.charts import export_headline_figures

    started = time.perf_counter()
    written = export_headline_figures(cfg)
    for name, path in sorted(written.items()):
        typer.echo(f"  {name:<20}{path.name}")
    typer.echo(f"\nFigures: {cfg.path('docs_figures')}")
    typer.secho(
        f"report: OK in {time.perf_counter() - started:.2f}s",
        fg=typer.colors.GREEN,
        bold=True,
    )


@app.command(name="all")
def run_all(
    config: ConfigOption = "config.yaml",
    skip_checks: Annotated[
        bool,
        typer.Option(
            "--skip-checks",
            help="Skip the input verification step. Not recommended.",
        ),
    ] = False,
) -> None:
    """Run the full pipeline: check-data, etl, simulate, polypharmacy, train, explain, policy.

    Each stage reads what the previous one wrote, so the order is fixed. The
    run stops at the first failure rather than carrying on with a half-built
    warehouse: a later stage reading a partial table would report numbers that
    look plausible and are not.
    """
    cfg = _bootstrap(config)

    if not skip_checks:
        report_ = check_inputs(cfg)
        if not report_.ok:
            typer.secho(
                "check-data failed; refusing to build on unverified inputs. Run "
                "'mypgx check-data' for the detail.",
                fg=typer.colors.RED,
                bold=True,
                err=True,
            )
            raise typer.Exit(code=1)
        typer.secho(
            f"check-data: {len(report_.checks)} input file(s) verified "
            f"(mode={report_.data_mode})",
            fg=typer.colors.GREEN,
        )

    stages: list[tuple[str, Callable[[Config], dict[str, object]]]] = [
        ("etl", build_warehouse),  # type: ignore[list-item]
        ("simulate", build_simulation),
        ("polypharmacy", build_polypharmacy),
        ("train", build_training),
        ("explain", build_explanations),
        ("policy", build_policy),
    ]

    started = time.perf_counter()
    timings: list[tuple[str, float, str]] = []
    for name, stage in stages:
        stage_started = time.perf_counter()
        typer.secho(f"\n=== {name} ===", bold=True)
        summary = stage(cfg)
        elapsed = time.perf_counter() - stage_started
        headline = ", ".join(
            f"{key}={value:,}" if isinstance(value, int) else f"{key}={value}"
            for key, value in list(summary.items())[:4]
            if not key.startswith("_")
        )
        timings.append((name, elapsed, headline))
        typer.echo(f"{name}: {headline}")

    total = time.perf_counter() - started
    typer.echo("\nSTAGE TIMINGS")
    width = max(len(name) for name, _, _ in timings) + 2
    for name, elapsed, _ in timings:
        typer.echo(f"  {name:<{width}}{elapsed:>7.2f}s")
    typer.echo(f"  {'TOTAL':<{width}}{total:>7.2f}s")

    budget = 300.0
    if total > budget:
        typer.secho(
            f"\nThe pipeline took {total:.0f}s, over the {budget:.0f}s budget the "
            "project targets for the sample dataset.",
            fg=typer.colors.YELLOW,
            err=True,
        )
    typer.secho(
        f"\nall: OK in {total:.2f}s - the warehouse and all four deliverables "
        "are built. Run 'mypgx report' to refresh the README figures.",
        fg=typer.colors.GREEN,
        bold=True,
    )
    if cfg.data_mode == "sample":
        typer.secho(
            "Every number produced by this run is SYNTHETIC. See "
            "data/raw/README.md to run on real sourced data.",
            fg=typer.colors.RED,
            bold=True,
        )


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
