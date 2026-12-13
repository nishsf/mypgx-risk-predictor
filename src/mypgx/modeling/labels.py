"""Actionability target construction from evidence levels and label flags (Phase 5).

The label this module builds is **derived from evidence level**. That single
fact governs the whole of Phase 5: any feature that encodes evidence level, or
a quantity that directly determines it, is the label in disguise. A classifier
fed ``pharmgkb_level`` would score near-perfect AUC by reading its own target
and would have learned nothing about pharmacogenomics.

So the leakage list is built *here*, next to the label definition, rather than
in :mod:`mypgx.modeling.features`. It is attached to the returned frame's
``attrs`` and asserted on by :func:`assert_no_leakage`, which the feature
builder calls before it hands back a design matrix.

Two targets are produced:

``clinical_actionable``
    Binary 0/1. One when PharmGKB level is 1A or 1B, **or** CPIC level is A or
    B, **or** the drug label carries an FDA/CPIC testing or dosing
    requirement. The disjunction is deliberate: a CPIC level A pair is
    actionable whether or not PharmGKB has catalogued it, and a regulator's
    label requirement is actionable whatever either database says.

``actionability_tier``
    Ordinal 0-3 (:class:`~mypgx.constants.ActionabilityTier`), for the optional
    ordinal variant. Not used by the binary classifier, and itself listed as
    leakage so it cannot be fed back in as a feature.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from mypgx.constants import ActionabilityTier
from mypgx.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config

__all__ = [
    "LABEL_COLUMN",
    "TIER_COLUMN",
    "LabelError",
    "assert_no_leakage",
    "audit_only_features",
    "build_actionability_label",
    "class_balance",
    "label_definition",
    "leakage_columns",
]

logger = get_logger(__name__)

#: Name of the binary target column.
LABEL_COLUMN = "clinical_actionable"

#: Name of the ordinal target column.
TIER_COLUMN = "actionability_tier"

#: PharmGKB levels that on their own make a pair actionable. Deliberately
#: narrower than ``evidence.pharmgkb_levels_primary`` (which includes 2A/2B and
#: drives the *simulations*): the ML layer needs 2A-4 as its negative class, so
#: using the simulation list here would leave almost no negatives.
_ACTIONABLE_PHARMGKB = ("1A", "1B")

#: CPIC levels that on their own make a pair actionable.
_ACTIONABLE_CPIC = ("A", "B", "A/B")


class LabelError(RuntimeError):
    """Raised when the label cannot be built, or when leakage is detected."""


def leakage_columns(cfg: Config) -> tuple[str, ...]:
    """Columns that must never appear in any feature matrix.

    Parameters
    ----------
    cfg : Config
        Active configuration; read from ``modeling.leakage_columns``.

    Returns
    -------
    tuple of str
        Sorted, de-duplicated column names.
    """
    configured = cfg.get("modeling.leakage_columns", [])
    return tuple(sorted({str(name) for name in configured}))


def audit_only_features(cfg: Config) -> tuple[str, ...]:
    """Features admitted only by the leakage-audit model.

    Parameters
    ----------
    cfg : Config
        Active configuration; read from ``modeling.audit_only_features``.

    Returns
    -------
    tuple of str
        Sorted, de-duplicated feature names.
    """
    configured = cfg.get("modeling.audit_only_features", [])
    return tuple(sorted({str(name) for name in configured}))


def label_definition(cfg: Config) -> dict[str, object]:
    """The label rule, as data, for the model card and the docs.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    dict
        ``rule``, ``pharmgkb_levels``, ``cpic_levels``, ``label_flag_column``
        and ``leakage_columns``.
    """
    return {
        "rule": (
            "clinical_actionable = 1 if pharmgkb_level in {1A, 1B} OR "
            "cpic_level in {A, B, A/B} OR has_fda_label_flag"
        ),
        "pharmgkb_levels": list(_ACTIONABLE_PHARMGKB),
        "cpic_levels": list(_ACTIONABLE_CPIC),
        "label_flag_column": "has_fda_label_flag",
        "leakage_columns": list(leakage_columns(cfg)),
        "audit_only_features": list(audit_only_features(cfg)),
    }


def _tier(pharmgkb_level: str, cpic_level: str, has_label_flag: bool) -> int:
    """Map one annotation's evidence to an ordinal actionability tier.

    Parameters
    ----------
    pharmgkb_level : str
        PharmGKB level of evidence, ``""`` when absent.
    cpic_level : str
        CPIC level, ``""`` when absent.
    has_label_flag : bool
        Whether a regulator's label carries a testing or dosing flag.

    Returns
    -------
    int
        3 (``REQUIRED``) for PharmGKB 1A or CPIC A, 2 (``ADVISORY``) for
        PharmGKB 1B, CPIC B or a label flag, 1 (``INFORMATIVE``) for PharmGKB
        2A/2B, 0 otherwise.

    Notes
    -----
    The tier is **ordinal, not interval**: tier 3 is not "1.5 times" tier 2.
    Nothing in Phase 5 arithmetically averages it.
    """
    if pharmgkb_level == "1A" or cpic_level in {"A", "A/B"}:
        return int(ActionabilityTier.REQUIRED)
    if pharmgkb_level == "1B" or cpic_level == "B" or has_label_flag:
        return int(ActionabilityTier.ADVISORY)
    if pharmgkb_level in {"2A", "2B"}:
        return int(ActionabilityTier.INFORMATIVE)
    return int(ActionabilityTier.NONE)


def build_actionability_label(
    annotations: pd.DataFrame, cfg: Config | None = None
) -> pd.DataFrame:
    """Add ``clinical_actionable`` and ``actionability_tier`` to the annotations.

    Parameters
    ----------
    annotations : pandas.DataFrame
        ``gene_drug_annotations`` from the warehouse, spanning every evidence
        level from 1A to 4. The low-evidence rows *are* the negative class; a
        frame pre-filtered to primary evidence cannot be labelled.
    cfg : Config, optional
        Active configuration, used only to record the leakage list in
        ``attrs``. When omitted, the recorded list is empty and
        :func:`assert_no_leakage` has nothing to enforce.

    Returns
    -------
    pandas.DataFrame
        Copy of ``annotations`` with ``clinical_actionable`` (``int64``, 0/1)
        and ``actionability_tier`` (``int64``, 0-3) appended, sorted by
        ``(gene, drug, variant)``. ``attrs["leakage_columns"]`` holds the
        columns excluded from every feature matrix and
        ``attrs["label_definition"]`` the rule, both for the model card.

    Raises
    ------
    LabelError
        If a required evidence column is absent, or if the resulting label has
        only one class — a single-class target cannot be classified, and
        failing here names the cause instead of letting scikit-learn raise
        three stages later.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame(
    ...     {
    ...         "gene": ["CYP2C19", "CYP2C19"],
    ...         "drug": ["clopidogrel", "citalopram"],
    ...         "variant": ["CYP2C19*2", "CYP2C19*3"],
    ...         "pharmgkb_level": ["1A", "3"],
    ...         "cpic_level": ["A", "C"],
    ...         "has_fda_label_flag": [True, False],
    ...     }
    ... )
    >>> build_actionability_label(frame)["clinical_actionable"].tolist()
    [1, 0]
    """
    required = {"pharmgkb_level", "cpic_level", "has_fda_label_flag"}
    missing = sorted(required - set(annotations.columns))
    if missing:
        raise LabelError(
            f"Cannot build the actionability label: {annotations.shape[0]} rows are "
            f"missing column(s) {missing}. The label is defined by evidence level, "
            "so these columns are not optional."
        )

    frame = annotations.copy()
    pharmgkb = frame["pharmgkb_level"].astype("string").fillna("").astype(str)
    cpic = frame["cpic_level"].astype("string").fillna("").astype(str)
    label_flag = frame["has_fda_label_flag"].astype("boolean").fillna(False).astype(bool)

    actionable = (
        pharmgkb.isin(_ACTIONABLE_PHARMGKB) | cpic.isin(_ACTIONABLE_CPIC) | label_flag
    )
    frame[LABEL_COLUMN] = actionable.astype("int64")
    frame[TIER_COLUMN] = pd.Series(
        [
            _tier(p, c, bool(flag))
            for p, c, flag in zip(pharmgkb, cpic, label_flag, strict=True)
        ],
        index=frame.index,
        dtype="int64",
    )

    n_positive = int(frame[LABEL_COLUMN].sum())
    if n_positive in (0, len(frame)):
        raise LabelError(
            f"The actionability label has a single class ({n_positive} positive of "
            f"{len(frame)} rows). The annotation set must span evidence levels 1A "
            "through 4; a frame filtered to is_primary_evidence cannot supply a "
            "negative class."
        )

    excluded = leakage_columns(cfg) if cfg is not None else ()
    frame.attrs["leakage_columns"] = list(excluded)
    frame.attrs["audit_only_features"] = (
        list(audit_only_features(cfg)) if cfg is not None else []
    )
    frame.attrs["label_definition"] = label_definition(cfg) if cfg is not None else {}

    logger.info(
        "Labelled %d variant-drug pairs: %d actionable, %d not (%.1f%% positive); "
        "tier counts %s",
        len(frame),
        n_positive,
        len(frame) - n_positive,
        100.0 * n_positive / len(frame),
        frame[TIER_COLUMN].value_counts().sort_index().to_dict(),
    )

    ordered: pd.DataFrame = frame.sort_values(
        ["gene", "drug", "variant"], kind="stable"
    ).reset_index(drop=True)
    ordered.attrs = dict(frame.attrs)
    return ordered


def class_balance(labelled: pd.DataFrame) -> dict[str, float]:
    """Summarise the target's class balance for the model card.

    Parameters
    ----------
    labelled : pandas.DataFrame
        Output of :func:`build_actionability_label`.

    Returns
    -------
    dict
        ``n_rows``, ``n_positive``, ``n_negative``, ``positive_rate`` and
        ``n_groups`` (distinct genes).
    """
    n_rows = len(labelled)
    n_positive = int(labelled[LABEL_COLUMN].sum())
    return {
        "n_rows": float(n_rows),
        "n_positive": float(n_positive),
        "n_negative": float(n_rows - n_positive),
        "positive_rate": float(n_positive / n_rows) if n_rows else 0.0,
        "n_groups": float(labelled["gene"].nunique()) if "gene" in labelled else 0.0,
    }


def assert_no_leakage(
    columns: list[str] | pd.Index,
    excluded: tuple[str, ...] | list[str],
    *,
    context: str = "feature matrix",
) -> None:
    """Fail if any excluded column reached a feature matrix.

    Parameters
    ----------
    columns : list of str or pandas.Index
        Columns of the design matrix.
    excluded : tuple of str or list of str
        Columns that must not be present — the leakage list, plus the
        audit-only features when checking the primary model.
    context : str, optional
        Name of what is being checked, for the error message.

    Raises
    ------
    LabelError
        If any excluded column is present, naming every offender. A one-hot
        encoder prefixes its output, so ``pharmgkb_level_1A`` is caught too.

    Examples
    --------
    >>> assert_no_leakage(["delta_af", "is_hla"], ["pharmgkb_level"])
    >>> assert_no_leakage(["pharmgkb_level_1A"], ["pharmgkb_level"])
    Traceback (most recent call last):
    ...
    mypgx.modeling.labels.LabelError: Leakage detected in feature matrix: ...
    """
    present = sorted(
        column
        for column in map(str, columns)
        for banned in excluded
        if column == banned or column.startswith(f"{banned}_")
    )
    if present:
        raise LabelError(
            f"Leakage detected in {context}: {present}. The label is derived from "
            "evidence level, so these columns predict it by definition. Remove them "
            "or move the model to the audit set."
        )
