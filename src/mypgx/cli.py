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

from typing import Annotated

import typer

from mypgx.config import Config, load_config, set_global_seed
from mypgx.etl.build_warehouse import build as build_warehouse
from mypgx.etl.download_check import check_inputs
from mypgx.logging_utils import get_logger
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
    """Benchmark and calibrate the actionability classifiers (Phase 5)."""
    _bootstrap(config)
    _not_yet("train", 5)


@app.command()
def explain(config: ConfigOption = "config.yaml") -> None:
    """Produce SHAP global and local explanations (Phase 5)."""
    _bootstrap(config)
    _not_yet("explain", 5)


@app.command()
def policy(config: ConfigOption = "config.yaml") -> None:
    """Compute the National Screening Priority Index (Phase 6)."""
    _bootstrap(config)
    _not_yet("policy", 6)


@app.command(name="all")
def run_all(config: ConfigOption = "config.yaml") -> None:
    """Run the full pipeline: check-data, etl, simulate, polypharmacy, train, explain, policy."""
    _bootstrap(config)
    _not_yet("all", 2)


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
