"""Load OpenDOSM / NHMS disease prevalence and DOSM ethnic population shares.

Both tables feed the Phase 6 priority index. Neither is guessed: a gene-drug
pair whose indication has no sourced prevalence is reported with a null index
and listed in ``outputs/tables/priority_index_missing_prevalence.csv``, and the
census shares stay ``null`` in ``config.yaml`` until a human fills them.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mypgx.logging_utils import get_logger

__all__ = ["load_ncd_prevalence", "load_population_shares"]

logger = get_logger(__name__)

#: Canonical column order of the prevalence table.
_PREVALENCE_COLUMNS: tuple[str, ...] = (
    "indication", "population", "prevalence", "age_band", "source", "source_url",
    "retrieved_date", "reference_year", "is_imputed",
)

#: Canonical column order of the population share table.
_SHARE_COLUMNS: tuple[str, ...] = (
    "population", "share", "population_count", "reference_year", "source",
    "source_url", "retrieved_date", "is_imputed",
)


def _numeric_column(frame: pd.DataFrame, name: str) -> pd.Series:
    """Return a column parsed as numbers, or an all-null column when absent.

    Parameters
    ----------
    frame : pandas.DataFrame
        Source frame.
    name : str
        Column to read.

    Returns
    -------
    pandas.Series
        Numeric series aligned to ``frame``'s index. Unparseable cells become
        nulls rather than raising, so one malformed year does not fail the load.
    """
    if name not in frame.columns:
        return pd.Series([pd.NA] * len(frame), index=frame.index, dtype="Float64")
    return pd.to_numeric(frame[name], errors="coerce")


def load_ncd_prevalence(path: Path) -> pd.DataFrame:
    """Load non-communicable disease prevalence rates.

    Parameters
    ----------
    path : Path
        Path to ``ncd_prevalence.csv``.

    Returns
    -------
    pandas.DataFrame
        Columns as published, with ``indication`` and ``population``
        lowercased for joining and ``prevalence`` as a proportion in ``[0, 1]``.
        Sorted by ``(indication, population)``.

    Raises
    ------
    FileNotFoundError
        If the file is absent.
    ValueError
        If any prevalence exceeds 1.0, which means percentages were not divided
        by 100 — a mistake that would inflate every affected-patient estimate
        hundredfold.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"ncd_prevalence.csv not found at {path}. See data/raw/README.md section 5a."
        )
    frame = pd.read_csv(path, dtype=str, keep_default_na=True)
    result = pd.DataFrame(
        {
            "indication": frame["indication"].astype(str).str.strip().str.lower(),
            "population": frame["population"].astype(str).str.strip().str.lower(),
            "prevalence": pd.to_numeric(frame["prevalence"], errors="coerce"),
            "age_band": frame.get("age_band", pd.Series(dtype=str))
            .reindex(frame.index)
            .astype("string"),
            "source": frame["source"].astype(str),
            "source_url": frame["source_url"].astype(str),
            "retrieved_date": frame["retrieved_date"].astype(str),
            "reference_year": _numeric_column(frame, "reference_year").astype("Int64"),
            "is_imputed": frame["is_imputed"].astype(str).str.strip().str.lower().eq("true"),
        }
    )
    over_one = result.loc[result["prevalence"] > 1.0]
    if not over_one.empty:
        raise ValueError(
            f"{len(over_one)} prevalence value(s) in {path} exceed 1.0, e.g. "
            f"{over_one.iloc[0]['indication']}={over_one.iloc[0]['prevalence']}. "
            "Prevalence must be a proportion, not a percentage: divide by 100."
        )
    result = result.astype({"is_imputed": "boolean"})
    logger.info("Loaded %d NCD prevalence rows from %s", len(result), path.name)
    ordered: pd.DataFrame = result.loc[:, list(_PREVALENCE_COLUMNS)].sort_values(
        ["indication", "population"], kind="stable"
    ).reset_index(drop=True)
    return ordered


def load_population_shares(path: Path) -> pd.DataFrame:
    """Load DOSM ethnic population shares.

    Parameters
    ----------
    path : Path
        Path to ``population_shares.csv``.

    Returns
    -------
    pandas.DataFrame
        Columns as published, ``population`` lowercased, sorted by
        ``population``.

    Raises
    ------
    FileNotFoundError
        If the file is absent.

    Notes
    -----
    The shares are **not** renormalised to sum to 1. Malaysia's census includes
    Bumiputera groups and others that this project does not model, so the modelled
    shares legitimately sum to less than 1. Renormalising would silently
    redistribute unmodelled populations into the three modelled cohorts.
    :func:`mypgx.policy.priority_index.weighted_national_risk` reads the shares
    from ``config.yaml``, not from this table, and raises while they are null.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"population_shares.csv not found at {path}. See data/raw/README.md section 5b."
        )
    frame = pd.read_csv(path, dtype=str, keep_default_na=True)
    result = pd.DataFrame(
        {
            "population": frame["population"].astype(str).str.strip().str.lower(),
            "share": pd.to_numeric(frame["share"], errors="coerce"),
            "population_count": _numeric_column(frame, "population_count").astype("Int64"),
            "reference_year": _numeric_column(frame, "reference_year").astype("Int64"),
            "source": frame["source"].astype(str),
            "source_url": frame["source_url"].astype(str),
            "retrieved_date": frame["retrieved_date"].astype(str),
            "is_imputed": frame["is_imputed"].astype(str).str.strip().str.lower().eq("true"),
        }
    ).astype({"is_imputed": "boolean"})
    total = float(result["share"].sum())
    if total > 1.0 + 1e-9:
        raise ValueError(
            f"Population shares in {path} sum to {total:.4f}, which exceeds 1.0."
        )
    logger.info(
        "Loaded %d population share rows from %s (modelled share of total: %.3f)",
        len(result),
        path.name,
        total,
    )
    ordered: pd.DataFrame = result.loc[:, list(_SHARE_COLUMNS)].sort_values(
        "population", kind="stable"
    ).reset_index(drop=True)
    return ordered
