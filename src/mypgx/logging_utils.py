"""Structured logging and run manifests.

Every phase that writes artifacts calls :func:`write_run_manifest`, so that each
file under ``outputs/`` and ``data/processed/`` can be traced back to a git
commit, a configuration hash, a seed and the SHA-256 of every input it consumed.
This is what makes the reproducibility claim checkable rather than asserted.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - import cycle guard, typing only
    from mypgx.config import Config

__all__ = [
    "file_sha256",
    "get_logger",
    "git_commit",
    "library_versions",
    "write_run_manifest",
]

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"

#: Libraries whose versions are recorded in every manifest. A metric that moves
#: between runs is usually explained by one of these changing.
_TRACKED_LIBRARIES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "polars",
    "pyarrow",
    "scipy",
    "statsmodels",
    "scikit-learn",
    "lightgbm",
    "xgboost",
    "shap",
    "duckdb",
    "pandera",
    "fastapi",
    "pydantic",
    "streamlit",
    "plotly",
)


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger writing to stderr.

    The level comes from ``MYPGX_LOG_LEVEL`` (default ``INFO``). Handlers are
    attached once per logger so repeated calls do not duplicate output.

    Parameters
    ----------
    name : str
        Logger name, conventionally ``__name__`` of the calling module.

    Returns
    -------
    logging.Logger
        Logger with a single stderr handler and propagation disabled.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)
        logger.propagate = False
    level_name = os.environ.get("MYPGX_LOG_LEVEL", "INFO").upper()
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    return logger


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute the SHA-256 digest of a file on disk.

    Parameters
    ----------
    path : Path
        File to hash.
    chunk_size : int, optional
        Read buffer size in bytes. Default 1 MiB, so large Parquet files are
        hashed without being held in memory.

    Returns
    -------
    str
        Hexadecimal SHA-256 digest, or the literal ``"MISSING"`` if the file
        does not exist — a manifest records absence rather than crashing.
    """
    if not path.is_file():
        return "MISSING"
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(root: Path) -> str:
    """Return the current git commit SHA, with a dirty-tree marker.

    Parameters
    ----------
    root : Path
        Repository root.

    Returns
    -------
    str
        Full commit SHA, suffixed ``"-dirty"`` when the working tree has
        uncommitted changes, or ``"UNKNOWN"`` when git is unavailable or the
        directory is not a repository.
    """
    def _run(args: list[str]) -> str | None:
        try:
            completed = subprocess.run(  # fixed argv, no shell
                args,
                cwd=root,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if completed.returncode != 0:
            return None
        return completed.stdout.strip()

    sha = _run(["git", "rev-parse", "HEAD"])
    if not sha:
        return "UNKNOWN"
    status = _run(["git", "status", "--porcelain"])
    return f"{sha}-dirty" if status else sha


def library_versions() -> dict[str, str]:
    """Return installed versions of the libraries that affect numeric output.

    Returns
    -------
    dict of str to str
        Mapping of distribution name to version string. Libraries that are not
        installed map to ``"not installed"``.
    """
    versions: dict[str, str] = {"python": platform.python_version()}
    for name in _TRACKED_LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def write_run_manifest(
    output_dir: Path,
    *,
    stage: str,
    config: Config,
    inputs: dict[str, str],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write ``<stage>_manifest.json`` describing one pipeline stage's run.

    Records the git commit, configuration hash, seed, data mode, the SHA-256 of
    every input file, library versions and a UTC timestamp. Every phase that
    writes artifacts must call this.

    Parameters
    ----------
    output_dir : Path
        Directory the manifest is written into. Created if absent.
    stage : str
        Stage name, e.g. ``"etl"``, ``"simulate"``, ``"train"``. Used as the
        filename prefix.
    config : Config
        Active configuration, for its hash, seed and data mode.
    inputs : dict of str to str
        Mapping of logical input name to file path. Each path is hashed; paths
        are recorded relative to the project root where possible so manifests
        from different checkouts stay comparable.
    extra : dict, optional
        Stage-specific detail to embed, e.g. ``{"row_counts": {...}}``.

    Returns
    -------
    Path
        Path to the written manifest.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    hashed_inputs: dict[str, dict[str, Any]] = {}
    for name, raw_path in inputs.items():
        path = Path(raw_path)
        if not path.is_absolute():
            path = (config.root / path).resolve()
        try:
            relative = str(path.relative_to(config.root)).replace("\\", "/")
        except ValueError:
            relative = str(path)
        hashed_inputs[name] = {
            "path": relative,
            "sha256": file_sha256(path),
            "size_bytes": path.stat().st_size if path.is_file() else None,
        }

    manifest: dict[str, Any] = {
        "stage": stage,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project_version": config.version,
        "git_commit": git_commit(config.root),
        "config_hash": config.hash,
        "random_seed": config.seed,
        "data_mode": config.data_mode,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "library_versions": library_versions(),
        "inputs": hashed_inputs,
        "extra": extra or {},
    }

    target = output_dir / f"{stage}_manifest.json"
    target.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    get_logger(__name__).info("Wrote run manifest: %s", target)
    return target
