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
from mypgx.logging_utils import get_logger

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
def check_data(config: ConfigOption = "config.yaml") -> None:
    """Verify presence, checksums and schemas of input files (Phase 1)."""
    _bootstrap(config)
    _not_yet("check-data", 1)


@app.command()
def etl(config: ConfigOption = "config.yaml") -> None:
    """Build the Parquet + DuckDB warehouse from the input files (Phase 2)."""
    _bootstrap(config)
    _not_yet("etl", 2)


@app.command()
def simulate(config: ConfigOption = "config.yaml") -> None:
    """Run Hardy-Weinberg Monte Carlo cohorts and the risk-gap tables (Phase 3)."""
    _bootstrap(config)
    _not_yet("simulate", 3)


@app.command()
def polypharmacy(config: ConfigOption = "config.yaml") -> None:
    """Assess cumulative risk across canonical drug regimens (Phase 4)."""
    _bootstrap(config)
    _not_yet("polypharmacy", 4)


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
