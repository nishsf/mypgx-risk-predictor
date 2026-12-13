"""Typed configuration loading and reproducibility seed management.

This module is the single entry point for every parameter in the project.
Nothing downstream may read ``config.yaml`` directly, and nothing downstream
may call ``numpy.random`` module-level functions: stochastic code takes an
explicit :class:`numpy.random.Generator` obtained from :func:`rng`.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

__all__ = [
    "Config",
    "ConfigError",
    "config_hash",
    "find_project_root",
    "load_config",
    "rng",
    "set_global_seed",
]

#: Sentinel distinguishing "no default supplied" from an explicit ``None``
#: default, so that ``get("missing.key")`` can raise while
#: ``get("missing.key", None)`` returns ``None``.
_MISSING: Any = object()

#: Environment variable overrides applied after the YAML is parsed.
#: Maps environment variable name -> dotted config key.
_ENV_OVERRIDES: dict[str, str] = {
    "MYPGX_DATA_MODE": "data_mode",
    "MYPGX_API_HOST": "api.host",
    "MYPGX_API_PORT": "api.port",
    "MYPGX_APP_PORT": "app.port",
    # Comma-separated in .env, a list in config.yaml. Split explicitly rather
    # than left to YAML, which would parse "a,b" as the single string "a,b" and
    # hand CORS one nonsense origin instead of two real ones.
    "MYPGX_CORS_ORIGINS": "api.cors_origins",
    "MYPGX_APP_USE_API": "app.use_api",
}

#: Env overrides whose value is a comma-separated list rather than a scalar.
_ENV_LIST_KEYS: frozenset[str] = frozenset({"MYPGX_CORS_ORIGINS"})


class ConfigError(RuntimeError):
    """Raised when the configuration file is absent, malformed or inconsistent."""


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root by walking up for a ``config.yaml`` marker.

    Parameters
    ----------
    start : Path, optional
        Directory to start searching from. Defaults to the current working
        directory. The search also considers this module's own ancestors so
        that the package works when imported from an arbitrary cwd.

    Returns
    -------
    Path
        Absolute path to the directory containing ``config.yaml``.

    Raises
    ------
    ConfigError
        If no ancestor directory contains ``config.yaml``.
    """
    candidates: list[Path] = []
    first = (start or Path.cwd()).resolve()
    candidates.extend([first, *first.parents])
    here = Path(__file__).resolve()
    candidates.extend(here.parents)

    for candidate in candidates:
        if (candidate / "config.yaml").is_file():
            return candidate
    raise ConfigError(
        "Could not locate config.yaml in any parent of "
        f"{first} or of {here}. Run commands from the repository root, or set "
        "MYPGX_CONFIG to an explicit path."
    )


def _coerce_env_value(text: str) -> Any:
    """Parse an environment-variable string into a YAML scalar.

    Parameters
    ----------
    text : str
        Raw environment variable value.

    Returns
    -------
    Any
        ``int``, ``float``, ``bool``, ``None`` or ``str`` as YAML would parse it.
    """
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def _set_dotted(mapping: dict[str, Any], dotted_key: str, value: Any) -> None:
    """Assign ``value`` at ``dotted_key`` inside a nested mapping, in place.

    Parameters
    ----------
    mapping : dict
        Nested mapping to mutate.
    dotted_key : str
        Dotted path, e.g. ``"api.port"``. Intermediate dicts must already exist.
    value : Any
        Value to assign.
    """
    parts = dotted_key.split(".")
    cursor: dict[str, Any] = mapping
    for part in parts[:-1]:
        nxt = cursor.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cursor[part] = nxt
        cursor = nxt
    cursor[parts[-1]] = value


def config_hash(raw: dict[str, Any]) -> str:
    """Return a stable SHA-256 hash of a configuration mapping.

    The mapping is serialised with sorted keys so that the hash depends on
    content only, never on insertion order. Recorded in every run manifest so a
    reviewer can tell whether two artifacts came from the same configuration.

    Parameters
    ----------
    raw : dict
        Parsed configuration mapping.

    Returns
    -------
    str
        Hexadecimal SHA-256 digest (64 characters).
    """
    payload = json.dumps(raw, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class Config:
    """Immutable view over the parsed ``config.yaml``.

    Attributes
    ----------
    raw : dict
        The parsed YAML mapping, after environment-variable overrides.
    root : Path
        Absolute path to the repository root (the directory holding
        ``config.yaml``). All relative paths resolve against it.
    """

    raw: dict[str, Any]
    root: Path

    # -- lookup ------------------------------------------------------------
    def get(self, dotted_key: str, default: Any = _MISSING) -> Any:
        """Fetch a config value by dotted path, e.g. ``'simulation.n_bootstrap'``.

        Parameters
        ----------
        dotted_key : str
            Dotted path into the nested configuration mapping.
        default : Any, optional
            Returned when the key is absent. When omitted, a missing key is an
            error — configuration typos must fail loudly, not silently default.

        Returns
        -------
        Any
            The configured value.

        Raises
        ------
        KeyError
            If the key is absent and no ``default`` was supplied.
        """
        cursor: Any = self.raw
        for part in dotted_key.split("."):
            if isinstance(cursor, dict) and part in cursor:
                cursor = cursor[part]
            else:
                if default is _MISSING:
                    raise KeyError(
                        f"Missing configuration key {dotted_key!r}. "
                        f"Add it to {self.root / 'config.yaml'}."
                    )
                return default
        return cursor

    def require(self, dotted_key: str, source_hint: str = "") -> Any:
        """Fetch a value that must be present *and* non-null.

        Used for values deliberately left ``null`` in ``config.yaml`` pending a
        real citation (census population shares, adult population denominator).
        Refusing to proceed is the point: a guessed denominator would be
        fabricated data.

        Parameters
        ----------
        dotted_key : str
            Dotted path into the configuration.
        source_hint : str, optional
            Human-readable pointer to where the value should be sourced from,
            included in the error message.

        Returns
        -------
        Any
            The configured non-null value.

        Raises
        ------
        ConfigError
            If the value is missing or ``None``.
        """
        value = self.get(dotted_key, None)
        if value is None:
            hint = f" Source it from {source_hint}." if source_hint else ""
            raise ConfigError(
                f"Configuration key {dotted_key!r} is null in "
                f"{self.root / 'config.yaml'} and has no defensible default, so "
                f"it must be filled in before this computation can run.{hint}"
            )
        return value

    # -- paths -------------------------------------------------------------
    def path(self, key: str) -> Path:
        """Resolve a key under ``paths:`` to an absolute Path, creating parents.

        Parameters
        ----------
        key : str
            Key under the ``paths`` section, e.g. ``"figures"`` or ``"duckdb"``.

        Returns
        -------
        Path
            Absolute path. Its parent directory is created if missing; keys that
            name a directory (no suffix) are created as directories themselves.

        Raises
        ------
        KeyError
            If ``key`` is not present under ``paths:``.
        """
        relative = self.get(f"paths.{key}")
        resolved = (self.root / str(relative)).resolve()
        if resolved.suffix:
            resolved.parent.mkdir(parents=True, exist_ok=True)
        else:
            resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    # -- derived properties -------------------------------------------------
    @property
    def seed(self) -> int:
        """Global reproducibility seed (``project.random_seed``)."""
        return int(self.get("project.random_seed"))

    @property
    def version(self) -> str:
        """Project version string from ``project.version``."""
        return str(self.get("project.version"))

    @property
    def data_mode(self) -> str:
        """Either ``"sample"`` or ``"real"``.

        Raises
        ------
        ConfigError
            If the configured value is neither.
        """
        mode = str(self.get("data_mode")).strip().lower()
        if mode not in {"sample", "real"}:
            raise ConfigError(
                f"data_mode must be 'sample' or 'real', got {mode!r}."
            )
        return mode

    @property
    def input_dir(self) -> Path:
        """``data/raw`` when ``data_mode == 'real'``, ``data/sample`` otherwise."""
        return self.path("data_raw") if self.data_mode == "real" else self.path("data_sample")

    @property
    def external_dir(self) -> Path:
        """Directory holding NCD prevalence and demography tables.

        ``data/external`` in real mode (these are small, public, citable tables
        that are committed once sourced); ``data/sample/external`` in sample
        mode, where they are synthetic.
        """
        if self.data_mode == "real":
            return self.path("data_external")
        external = self.input_dir / "external"
        external.mkdir(parents=True, exist_ok=True)
        return external

    @property
    def seed_dir(self) -> Path:
        """Directory holding the committed curated seed tables, in both modes."""
        return self.path("data_seed")

    @property
    def genes(self) -> list[str]:
        """Pharmacogenes carried through the frequency and simulation layers."""
        return [str(gene) for gene in self.get("genes")]

    @property
    def cohorts(self) -> list[str]:
        """Malaysian cohorts followed by the reference cohorts, in order."""
        malaysian = [str(c) for c in self.get("cohorts.malaysian")]
        reference = [str(c) for c in self.get("cohorts.reference")]
        return malaysian + reference

    @property
    def gene_risk_models(self) -> dict[str, str]:
        """Mapping of gene symbol to genetic risk model name."""
        return {str(k): str(v) for k, v in self.get("simulation.risk_models").items()}

    @property
    def hash(self) -> str:
        """Stable SHA-256 digest of the effective configuration."""
        return config_hash(self.raw)

    @property
    def disclaimer(self) -> str:
        """The mandatory clinical disclaimer, read from its single source file.

        Returns
        -------
        str
            Contents of the file named by ``disclaimer_path``.

        Raises
        ------
        ConfigError
            If the disclaimer file is missing. It is mandatory in every API
            response and on every app page, so its absence is fatal rather than
            something to paper over with an inline copy.
        """
        target = (self.root / str(self.get("disclaimer_path"))).resolve()
        if not target.is_file():
            raise ConfigError(
                f"Disclaimer file {target} is missing. It is the single source of "
                "the mandatory clinical disclaimer and must never be inlined."
            )
        return target.read_text(encoding="utf-8").strip()


def load_config(path: str | Path = "config.yaml") -> Config:
    """Load and validate ``config.yaml`` into a :class:`Config`.

    The file is located relative to the repository root, which is found by
    walking up from the current working directory, so commands work from any
    subdirectory. ``MYPGX_CONFIG`` overrides the path; the environment variables
    listed in ``_ENV_OVERRIDES`` override individual values.

    Parameters
    ----------
    path : str or Path, optional
        Config file path, absolute or relative to the project root.

    Returns
    -------
    Config
        Frozen configuration object.

    Raises
    ------
    ConfigError
        If the file is absent, is not a YAML mapping, or omits a required
        top-level section.
    """
    env_path = os.environ.get("MYPGX_CONFIG")
    if env_path and str(path) == "config.yaml":
        path = env_path

    candidate = Path(path)
    if candidate.is_absolute():
        if not candidate.is_file():
            raise ConfigError(f"Config file not found: {candidate}")
        root = candidate.parent
        config_path = candidate
    else:
        root = find_project_root()
        config_path = (root / candidate).resolve()
        if not config_path.is_file():
            raise ConfigError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        parsed = yaml.safe_load(handle)

    if not isinstance(parsed, dict):
        raise ConfigError(
            f"{config_path} must contain a YAML mapping at the top level, got "
            f"{type(parsed).__name__}."
        )

    required_sections = (
        "project",
        "paths",
        "data_mode",
        "cohorts",
        "simulation",
        "genes",
        "evidence",
        "polypharmacy",
        "modeling",
        "policy",
    )
    missing = [section for section in required_sections if section not in parsed]
    if missing:
        raise ConfigError(
            f"{config_path} is missing required section(s): {', '.join(missing)}."
        )

    for env_name, dotted_key in _ENV_OVERRIDES.items():
        if env_name not in os.environ:
            continue
        raw_value = os.environ[env_name]
        if env_name in _ENV_LIST_KEYS:
            value: Any = [part.strip() for part in raw_value.split(",") if part.strip()]
        else:
            value = _coerce_env_value(raw_value)
        _set_dotted(parsed, dotted_key, value)

    cfg = Config(raw=parsed, root=root.resolve())
    # Touch the validating properties so a malformed file fails at load time
    # rather than halfway through a pipeline stage.
    _ = cfg.seed, cfg.data_mode
    return cfg


def set_global_seed(seed: int) -> None:
    """Seed the process-wide generators that cannot be passed a generator.

    Seeds the standard library :mod:`random` module and NumPy's legacy global
    state, purely as a backstop for third-party libraries that reach for them.
    Library-level seeds (scikit-learn, LightGBM, XGBoost) are passed explicitly
    at construction, never set globally.

    ``PYTHONHASHSEED`` cannot be changed after interpreter start; set it in the
    environment (``PYTHONHASHSEED=0``) if a dependency is ever found to depend
    on string hash ordering. This project does not rely on dict ordering.

    Parameters
    ----------
    seed : int
        Non-negative seed value.

    Raises
    ------
    ValueError
        If ``seed`` is negative.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002  # backstop for libraries using legacy global state


def rng(seed: int | None = None) -> np.random.Generator:
    """Return a seeded NumPy :class:`~numpy.random.Generator`.

    All stochastic code in this project takes an ``rng`` argument rather than
    calling ``np.random`` module functions, so that every draw is traceable to
    an explicit seed.

    Parameters
    ----------
    seed : int, optional
        Seed to use. Defaults to ``project.random_seed`` from ``config.yaml``.

    Returns
    -------
    numpy.random.Generator
        A PCG64 generator seeded deterministically.

    Raises
    ------
    ValueError
        If ``seed`` is negative.
    """
    if seed is None:
        seed = load_config().seed
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    return np.random.default_rng(seed)
