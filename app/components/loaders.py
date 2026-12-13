"""Cached data access for the app, with the direct and API backends side by side.

The app reads ``data/processed/`` and ``outputs/`` **directly** and does not
need the API to be running. ``app.use_api: true`` in ``config.yaml`` (or
``MYPGX_APP_USE_API=true`` in ``.env``) switches the two analytical endpoints to
HTTP instead, so both deliverables are demonstrable from one codebase.

Caching follows the Phase 8 rule exactly: ``@st.cache_data`` on pure data loads,
because a DataFrame is a value and copying it per session is correct;
``@st.cache_resource`` on the configuration, the warehouse connection, the
simulated cohorts and the model, because those are singletons that must not be
copied — re-simulating 400,000 patients per session would be slow, and
re-simulating per *rerun* would let a slider change the probabilities it was not
touching.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from mypgx.config import Config, load_config

__all__ = [
    "api_base_url",
    "api_enabled",
    "get_cohorts",
    "get_config",
    "get_model",
    "load_table",
    "load_text",
    "post_api",
    "table_exists",
]


@st.cache_resource(show_spinner=False)
def get_config() -> Config:
    """Load the configuration once per process.

    Returns
    -------
    Config
        Active configuration. A resource, not data: every page must see the
        same seed, the same data mode and the same paths.
    """
    return load_config()


def api_enabled(cfg: Config) -> bool:
    """Whether the app should call the API instead of reading Parquet.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    bool
        ``app.use_api``.
    """
    return bool(cfg.get("app.use_api", False))


def api_base_url(cfg: Config) -> str:
    """Base URL of the FastAPI service.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    str
        e.g. ``http://127.0.0.1:8000``.
    """
    return f"http://{cfg.get('api.host')}:{int(cfg.get('api.port'))}"


def post_api(cfg: Config, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    """POST to the API and return the parsed body.

    Parameters
    ----------
    cfg : Config
        Active configuration.
    path : str
        Endpoint path, e.g. ``/polypharmacy``.
    payload : dict
        Request body. Contains no patient field, because no request model of
        that service accepts one.

    Returns
    -------
    dict
        The response body.

    Raises
    ------
    RuntimeError
        When the service is unreachable or answers with an error, naming the URL
        and how to start it. Falling back to the direct backend silently would
        make the toggle untestable: the point of `use_api` is to exercise the
        API, so a failure must be visible.
    """
    import httpx

    url = f"{api_base_url(cfg)}{path}"
    try:
        response = httpx.post(url, json=payload, timeout=30.0)
    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"Cannot reach the API at {url} ({exc}). Start it with "
            "'uvicorn mypgx.api.main:app --port "
            f"{int(cfg.get('api.port'))}', or set app.use_api: false in "
            "config.yaml to read data/processed directly."
        ) from exc
    if response.status_code >= 400:
        detail = response.json().get("detail", response.text)
        raise RuntimeError(f"API {response.status_code} from {url}: {detail}")
    body: dict[str, Any] = response.json()
    return body


@st.cache_data(show_spinner=False)
def load_table(_cfg: Config, name: str) -> pd.DataFrame:
    """Read one warehouse table, cached per name.

    Parameters
    ----------
    _cfg : Config
        Active configuration. Underscored so Streamlit does not try to hash it;
        the table name is the whole cache key, and the config is a singleton.
    name : str
        Logical table name, e.g. ``"risk_gap"``.

    Returns
    -------
    pandas.DataFrame
        The table, or an empty frame when the producing stage has not run.
    """
    from mypgx.etl.build_warehouse import read_table

    try:
        return read_table(_cfg, name)
    except FileNotFoundError:
        return pd.DataFrame()


def table_exists(cfg: Config, name: str) -> bool:
    """Whether a warehouse table has been written.

    Parameters
    ----------
    cfg : Config
        Active configuration.
    name : str
        Logical table name.

    Returns
    -------
    bool
        True when the Parquet file is on disk.
    """
    return (cfg.path("data_processed") / f"{name}.parquet").is_file()


@st.cache_data(show_spinner=False)
def load_text(path: str) -> str:
    """Read a text file for rendering, cached by path.

    Parameters
    ----------
    path : str
        Absolute path.

    Returns
    -------
    str
        File contents, or a message naming the missing file and the phase that
        writes it. A missing document is reported, never silently skipped.
    """
    target = Path(path)
    if not target.is_file():
        return (
            f"_`{target.name}` is not present yet._\n\n"
            "The full methodology, provenance and limitations documents are "
            "completed in Phase 10; what exists so far is in `docs/`."
        )
    return target.read_text(encoding="utf-8")


@st.cache_resource(show_spinner="Simulating cohorts…")
def get_cohorts(_cfg: Config) -> dict[str, Any]:
    """Simulate every cohort once per process.

    Parameters
    ----------
    _cfg : Config
        Active configuration, unhashed.

    Returns
    -------
    dict of str to CohortSimulationResult
        Keyed by cohort name; empty when ``mypgx simulate`` has not been run.

    Notes
    -----
    A resource rather than data, and emphatically not per rerun: these are
    400,000 synthetic patients drawn from the project seed, and the
    polypharmacy page needs the genotype arrays themselves, not a summary of
    them. Re-drawing on every slider change would be slow and would also let an
    unrelated widget move a probability.
    """
    from mypgx.simulation.monte_carlo import simulate_all_cohorts

    loci = load_table(_cfg, "risk_loci")
    if loci.empty:
        return {}
    return dict(simulate_all_cohorts(_cfg, loci))


@st.cache_resource(show_spinner="Loading the model…")
def get_model(_cfg: Config) -> dict[str, Any]:
    """Load the calibrated model, its card and its SHAP attributions.

    Parameters
    ----------
    _cfg : Config
        Active configuration, unhashed.

    Returns
    -------
    dict
        ``estimator``, ``card``, ``features``, ``meta``, ``predictions``,
        ``shap_values``, ``shap_names`` and ``base_value``. ``estimator`` is
        None when ``mypgx train`` has not been run, which the page reports
        rather than treating as an error.
    """
    import json

    path = _cfg.path("models") / "actionability_model.joblib"
    empty: dict[str, Any] = {"estimator": None, "card": {}}
    if not path.is_file():
        return empty

    import joblib

    estimator = joblib.load(path)
    card: dict[str, Any] = {}
    card_path = path.parent / "model_card.json"
    if card_path.is_file():
        card = json.loads(card_path.read_text(encoding="utf-8"))

    from mypgx.config import rng
    from mypgx.modeling.explain import compute_shap
    from mypgx.modeling.features import build_feature_matrix
    from mypgx.modeling.labels import build_actionability_label
    from mypgx.modeling.train import load_training_frames

    frames = load_training_frames(_cfg)
    labelled = build_actionability_label(frames["gene_drug_annotations"], _cfg)
    features, _, meta = build_feature_matrix(
        labelled,
        frames["allele_frequencies"],
        _cfg,
        definitions=frames["cpic_allele_definitions"],
        vocabulary=frames["drug_vocabulary"],
        shares=frames["population_shares"],
        cpic_pairs=frames["cpic_pairs"],
    )
    predictions = estimator.predict_proba(features)[:, 1]
    try:
        values, names, base = compute_shap(estimator, features, rng(_cfg.seed))
    except Exception:
        values, names, base = None, [], 0.0

    return {
        "estimator": estimator,
        "card": card,
        "features": features,
        "meta": meta,
        "predictions": predictions,
        "shap_values": values,
        "shap_names": names,
        "base_value": base,
    }
