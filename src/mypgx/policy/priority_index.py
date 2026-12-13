"""Priority Index = P_MY x W_sev x Prev_MY, with rank-stability analysis (Phase 6).

Deliverable 4: which gene-drug pairs a national pharmacogenomic screening
programme should fund first.

.. math::

    \\mathrm{PriorityIndex} = P_{MY} \\times W_{sev} \\times \\mathrm{Prev}_{MY}

Three quantities, three different kinds of uncertainty, and the whole value of
this module lies in keeping them distinguishable rather than collapsing them
into one confident-looking number.

``P_MY``
    The ethnic-share-weighted national risk probability, from Phase 3. A
    *measured* quantity (as measured as a continental proxy allows), carrying a
    bootstrap confidence interval.

``W_sev``
    The clinical severity weight from ``config.yaml``. A **judgement**, not a
    measurement, with no interval at all. :func:`sensitivity_analysis` exists
    because of this: if the ranking moved whenever the weights moved, the index
    would be an opinion with a formula wrapped round it.

``Prev_MY``
    Local disease prevalence. *Sourced* or absent — never estimated. A pair
    whose indication has no sourced prevalence gets a null index and is listed
    in ``priority_index_missing_prevalence.csv``, because a guessed prevalence
    would propagate straight into a funding recommendation.

Two deliberate refusals, both inherited from the project's ground rules:

- :func:`weighted_national_risk` **raises** when the census population shares
  are null. Equal ethnic shares are not a conservative default; they are a
  fabricated demography that would mis-weight every national figure.
- ``estimated_affected_patients`` is ``NaN`` while ``policy.adult_population``
  is null. It is the number a hospital administrator actually wants, which is
  exactly why it must not be invented.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from mypgx.config import ConfigError
from mypgx.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config

__all__ = [
    "DOSM_HINT",
    "MISSING_PREVALENCE_COLUMNS",
    "PRIORITY_COLUMNS",
    "PriorityRow",
    "build",
    "compute_priority_index",
    "missing_prevalence_frame",
    "national_prevalence",
    "priority_index_value",
    "rank_priorities",
    "resolve_population_shares",
    "sensitivity_analysis",
    "weighted_national_risk",
]

logger = get_logger(__name__)

#: Where a human must go to fill in the census shares. Quoted in every error
#: raised for a null demographic input, so the message names the fix.
DOSM_HINT = (
    "the DOSM census population distribution at https://open.dosm.gov.my "
    "(Population & Demography -> Population by ethnicity)"
)

#: Canonical column order of the priority index table.
PRIORITY_COLUMNS: tuple[str, ...] = (
    "gene",
    "allele_class",
    "drug",
    "indication",
    "prevalence_indication",
    "p_my",
    "p_my_ci_low",
    "p_my_ci_high",
    "severity_category",
    "severity_weight",
    "prevalence",
    "prevalence_source",
    "prevalence_is_imputed",
    "prevalence_note",
    "priority_index",
    "priority_index_ci_low",
    "priority_index_ci_high",
    "priority_score_0_100",
    "rank",
    "estimated_affected_patients",
    "estimated_affected_ci_low",
    "estimated_affected_ci_high",
    "adult_population",
    "any_imputed_input",
    "shares_source",
    "data_mode",
)

#: Columns of the companion table naming every pair that could not be scored.
MISSING_PREVALENCE_COLUMNS: tuple[str, ...] = (
    "gene",
    "allele_class",
    "drug",
    "indication",
    "prevalence_indication",
    "p_my",
    "severity_category",
    "severity_weight",
    "reason",
    "data_mode",
)


@dataclass(frozen=True)
class PriorityRow:
    """One scored gene-drug pair.

    Attributes
    ----------
    gene, drug, indication : str
        The pair and the therapeutic indication it is prescribed for.
    p_my : float
        Ethnic-share-weighted national risk probability, a proportion in
        [0, 1].
    p_my_ci : tuple of float
        Percentile bootstrap interval on ``p_my``, as ``(low, high)``.
    severity_weight : float
        ``W_sev`` on the configured 1-5 ordinal scale. A judgement, not a
        measurement.
    severity_category : str
        The harm category the weight was assigned for.
    prevalence : float
        Local prevalence of the indicated disease, a proportion in [0, 1], or
        ``nan`` when none is sourced.
    prevalence_source : str
        Publisher of the prevalence figure. Never empty on a scored row.
    priority_index : float
        ``p_my * severity_weight * prevalence``. Units: expected actionable
        patients per adult, scaled by severity.
    priority_index_ci : tuple of float
        Interval propagated from ``p_my_ci`` only; the severity weight and the
        prevalence contribute no interval of their own.
    priority_score_0_100 : float
        Min-max normalised index, top-ranked pair at 100.
    estimated_affected_patients : float
        ``p_my * prevalence * adult_population``, or ``nan`` while
        ``policy.adult_population`` is null.
    estimated_affected_ci : tuple of float
        Interval on the patient count, propagated from ``p_my_ci``.
    any_imputed_input : bool
        True when any contributing frequency or prevalence was imputed rather
        than measured in the Malaysian population.
    """

    gene: str
    drug: str
    indication: str
    p_my: float
    p_my_ci: tuple[float, float]
    severity_weight: float
    severity_category: str
    prevalence: float
    prevalence_source: str
    priority_index: float
    priority_index_ci: tuple[float, float]
    priority_score_0_100: float
    estimated_affected_patients: float
    estimated_affected_ci: tuple[float, float]
    any_imputed_input: bool
    allele_class: str = ""
    prevalence_indication: str = ""
    prevalence_note: str = ""
    rank: int = 0
    extra: dict[str, object] = field(default_factory=dict)


def priority_index_value(p_my: float, severity_weight: float, prevalence: float) -> float:
    """Evaluate the index for one pair.

    Parameters
    ----------
    p_my : float
        National risk probability, a proportion in [0, 1].
    severity_weight : float
        ``W_sev`` from ``policy.severity_weights``, a positive ordinal weight.
    prevalence : float
        Disease prevalence, a proportion in [0, 1].

    Returns
    -------
    float
        ``p_my * severity_weight * prevalence``; ``nan`` if any input is
        ``nan``, so a missing prevalence propagates as "not scored" rather than
        as zero.

    Raises
    ------
    ValueError
        If a non-null probability lies outside [0, 1], or the severity weight is
        negative. A prevalence given as a percentage (``12.5`` for 12.5%) is the
        error this catches.

    Examples
    --------
    >>> priority_index_value(0.2, 5.0, 0.1)
    0.1
    """
    for name, value in (("p_my", p_my), ("prevalence", prevalence)):
        if not np.isnan(value) and not 0.0 <= value <= 1.0:
            raise ValueError(
                f"{name}={value} is outside [0, 1]. Both are proportions, not "
                "percentages; divide by 100."
            )
    if not np.isnan(severity_weight) and severity_weight < 0:
        raise ValueError(
            f"severity_weight={severity_weight} is negative; severity weights are "
            "positive ordinal values on the configured 1-5 scale."
        )
    return float(p_my * severity_weight * prevalence)


def resolve_population_shares(
    cfg: Config, shares_table: pd.DataFrame | None = None
) -> tuple[dict[str, float], str]:
    """Resolve the ethnic population shares, or refuse.

    Parameters
    ----------
    cfg : Config
        Active configuration; ``cohorts.population_shares`` is consulted first.
    shares_table : pandas.DataFrame, optional
        The ``population_shares`` warehouse table, with ``population``,
        ``share`` and its provenance columns.

    Returns
    -------
    tuple of (dict, str)
        Shares summing to 1, and a provenance string: ``"config"`` or
        ``"warehouse:<source>"``.

    Raises
    ------
    ConfigError
        When neither source supplies a share for every Malaysian cohort, naming
        the config key and the DOSM page to fill it from.

    Notes
    -----
    There is no equal-shares fallback here, and that is the point. Phase 5's
    ``af_malaysia`` may fall back to equal weights because the feature's content
    is a *difference* that survives any weighting; a national prevalence figure
    has no such protection. Malaysia's ethnic distribution is roughly 58 / 23 / 7
    per cent, so equal thirds would overstate the Indian contribution more than
    threefold and understate the Malay one — on an index meant to direct public
    money.
    """
    cohorts = [str(c) for c in cfg.get("cohorts.malaysian")]
    configured = cfg.get("cohorts.population_shares", {}) or {}
    values = {c: float(configured[c]) for c in cohorts if configured.get(c) is not None}
    if len(values) == len(cohorts):
        total = float(sum(values.values()))
        if total <= 0:
            raise ConfigError(
                f"cohorts.population_shares sum to {total}; shares must be positive."
            )
        return {c: values[c] / total for c in cohorts}, "config"

    if shares_table is not None and not shares_table.empty:
        lookup = {
            str(row["population"]): float(row["share"])
            for row in shares_table.to_dict("records")
            if row.get("share") is not None and not pd.isna(row["share"])
        }
        if all(c in lookup for c in cohorts):
            total = float(sum(lookup[c] for c in cohorts))
            if total > 0:
                source = str(shares_table.iloc[0].get("source", "warehouse"))
                logger.info(
                    "Population shares taken from the population_shares table "
                    "(source=%s): %s",
                    source,
                    {c: round(lookup[c] / total, 4) for c in cohorts},
                )
                return {c: lookup[c] / total for c in cohorts}, f"warehouse:{source}"

    missing = [c for c in cohorts if c not in values]
    raise ConfigError(
        f"Cannot compute a national figure: no population share for {missing}. "
        f"Set cohorts.population_shares in {cfg.root / 'config.yaml'}, or supply a "
        f"population_shares table with a share for every cohort. Source it from "
        f"{DOSM_HINT}. Equal shares are NOT assumed: Malaysia's distribution is "
        "roughly 58/23/7 per cent, and assuming thirds would mis-weight every "
        "number this index produces."
    )


def weighted_national_risk(
    risk_by_cohort: pd.DataFrame, shares: Mapping[str, float]
) -> pd.DataFrame:
    """Combine ethnic cohort risks into one national figure.

    Parameters
    ----------
    risk_by_cohort : pandas.DataFrame
        Phase 3's ``risk_gap`` table, or any frame with ``gene``,
        ``allele_class``, ``drug``, ``indication``, ``cohort``, ``risk_prob``,
        ``ci_low``, ``ci_high`` and ``any_imputed_input``.
    shares : Mapping of str to float
        Cohort name to census population share. Must cover every cohort present
        in ``risk_by_cohort`` and contain no nulls.

    Returns
    -------
    pandas.DataFrame
        One row per ``(gene, allele_class, drug, indication)`` with ``p_my``,
        ``p_my_ci_low``, ``p_my_ci_high``, ``any_imputed_input``,
        ``n_cohorts`` and ``cohorts_used``, sorted by the key.

    Raises
    ------
    ConfigError
        If ``shares`` is empty, holds a null, or omits a cohort that appears in
        the data. Proceeding would silently drop that cohort's population from
        the national denominator.

    Notes
    -----
    The interval is combined **comonotonically** — the weighted sum of the
    cohort bounds, not a root-sum-of-squares. That is deliberate and
    conservative: the three Malaysian cohorts' autosomal frequencies are
    imputed from the *same* continental proxies (gnomAD EAS for Malay and
    Chinese, SAS for Indian), so their sampling errors are strongly correlated
    and treating them as independent would understate the national interval.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame(
    ...     {
    ...         "gene": ["G", "G"],
    ...         "allele_class": ["a", "a"],
    ...         "drug": ["d", "d"],
    ...         "indication": ["i", "i"],
    ...         "cohort": ["malay", "chinese"],
    ...         "risk_prob": [0.2, 0.4],
    ...         "ci_low": [0.1, 0.3],
    ...         "ci_high": [0.3, 0.5],
    ...         "any_imputed_input": [False, False],
    ...     }
    ... )
    >>> float(weighted_national_risk(frame, {"malay": 0.5, "chinese": 0.5})["p_my"][0])
    0.30000000000000004
    """
    if not shares:
        raise ConfigError(
            "weighted_national_risk was given no population shares. A national "
            f"figure cannot be formed without them; source them from {DOSM_HINT}."
        )
    nulls = sorted(name for name, value in shares.items() if value is None or pd.isna(value))
    if nulls:
        raise ConfigError(
            f"Population shares for {nulls} are null. Equal shares are not assumed: "
            f"source the real distribution from {DOSM_HINT}."
        )

    if risk_by_cohort.empty:
        blank: pd.DataFrame = pd.DataFrame(
            columns=[
                "gene", "allele_class", "drug", "indication", "p_my",
                "p_my_ci_low", "p_my_ci_high", "any_imputed_input", "n_cohorts",
                "cohorts_used",
            ]
        )
        return blank

    present = sorted({str(c) for c in risk_by_cohort["cohort"]})
    unknown = [c for c in present if c not in shares]
    if unknown:
        raise ConfigError(
            f"No population share for cohort(s) {unknown}, which appear in the risk "
            f"table. Add them to cohorts.population_shares (source: {DOSM_HINT}) or "
            "filter them out before weighting; dropping a cohort silently would "
            "remove its population from the national denominator."
        )

    key = ["gene", "allele_class", "drug", "indication"]
    records: list[dict[str, object]] = []
    for group_key, group in risk_by_cohort.groupby(key, sort=True, dropna=False):
        weights = np.array(
            [float(shares[str(c)]) for c in group["cohort"]], dtype=float
        )
        total = float(weights.sum())
        if total <= 0:  # pragma: no cover - defensive
            continue
        weights = weights / total
        record: dict[str, object] = dict(zip(key, group_key, strict=True))
        record.update(
            {
                "p_my": float(np.dot(weights, group["risk_prob"].astype(float))),
                "p_my_ci_low": float(np.dot(weights, group["ci_low"].astype(float))),
                "p_my_ci_high": float(np.dot(weights, group["ci_high"].astype(float))),
                "any_imputed_input": bool(group["any_imputed_input"].any()),
                "n_cohorts": len(group),
                "cohorts_used": "|".join(sorted(str(c) for c in group["cohort"])),
            }
        )
        records.append(record)

    frame = pd.DataFrame.from_records(records)
    ordered: pd.DataFrame = frame.sort_values(key, kind="stable").reset_index(drop=True)
    logger.info(
        "Weighted %d cohort rows into %d national risk figures using shares %s",
        len(risk_by_cohort),
        len(ordered),
        {k: round(float(v), 4) for k, v in sorted(shares.items())},
    )
    return ordered


def national_prevalence(
    prevalence: pd.DataFrame, shares: Mapping[str, float], cfg: Config
) -> pd.DataFrame:
    """Resolve one national prevalence figure per indicated disease.

    Parameters
    ----------
    prevalence : pandas.DataFrame
        ``ncd_prevalence``, with ``indication``, ``population``,
        ``prevalence``, ``source``, ``source_url`` and ``is_imputed``.
    shares : Mapping of str to float
        Census population shares, for the weighted fallback.
    cfg : Config
        Active configuration.

    Returns
    -------
    pandas.DataFrame
        ``indication``, ``prevalence``, ``prevalence_source``,
        ``prevalence_is_imputed`` and ``prevalence_basis``, one row per
        indication, sorted by indication.

    Notes
    -----
    A publisher's own national figure is preferred over a share-weighted
    reconstruction from the three ethnic rows. The two can differ: the published
    national prevalence is age- and sex-standardised over the real population,
    while a weighted mean of ethnic rows is not. ``prevalence_basis`` records
    which was used, so a reader is never left guessing.
    """
    columns = [
        "indication", "prevalence", "prevalence_source",
        "prevalence_is_imputed", "prevalence_basis",
    ]
    if prevalence.empty:
        blank: pd.DataFrame = pd.DataFrame(columns=columns)
        return blank

    cohorts = [str(c) for c in cfg.get("cohorts.malaysian")]
    records: list[dict[str, object]] = []
    for indication, group in prevalence.groupby("indication", sort=True):
        rows = {str(row["population"]): row for row in group.to_dict("records")}
        national = rows.get("national")
        if national is not None and not pd.isna(national.get("prevalence")):
            records.append(
                {
                    "indication": str(indication),
                    "prevalence": float(national["prevalence"]),
                    "prevalence_source": str(national.get("source") or ""),
                    "prevalence_is_imputed": bool(national.get("is_imputed", False)),
                    "prevalence_basis": "published_national",
                }
            )
            continue
        available = [c for c in cohorts if c in rows]
        if not available:
            continue
        weights = np.array([float(shares[c]) for c in available], dtype=float)
        weights = weights / float(weights.sum())
        values = np.array([float(rows[c]["prevalence"]) for c in available], dtype=float)
        records.append(
            {
                "indication": str(indication),
                "prevalence": float(np.dot(weights, values)),
                "prevalence_source": "|".join(
                    sorted({str(rows[c].get("source") or "") for c in available})
                ),
                "prevalence_is_imputed": bool(
                    any(bool(rows[c].get("is_imputed", False)) for c in available)
                ),
                "prevalence_basis": f"share_weighted({'|'.join(available)})",
            }
        )

    # Built with the declared columns even when `records` is empty: a frame with
    # no columns would make the sort below raise KeyError, turning "no
    # indication could be resolved" into a crash rather than an empty result.
    frame: pd.DataFrame = pd.DataFrame.from_records(records, columns=columns)
    if frame.empty:
        return frame
    ordered: pd.DataFrame = frame.sort_values("indication", kind="stable").reset_index(
        drop=True
    )
    return ordered


def _severity_lookup(cfg: Config, severity: pd.DataFrame | None) -> dict[str, float]:
    """Resolve the severity weight per harm category.

    Parameters
    ----------
    cfg : Config
        Active configuration; ``policy.severity_weights`` is authoritative.
    severity : pandas.DataFrame, optional
        The ``severity_weights`` seed table. Used only to check that the two
        agree.

    Returns
    -------
    dict of str to float
        Category to weight.

    Raises
    ------
    ConfigError
        If the seed table and the configuration disagree on a weight. They are
        two copies of one judgement, and a silent divergence would make the
        published rationale describe weights the index did not use.
    """
    configured = {
        str(name): float(weight)
        for name, weight in (cfg.get("policy.severity_weights") or {}).items()
    }
    if severity is not None and not severity.empty:
        for row in severity.to_dict("records"):
            category = str(row["severity_category"])
            seeded = float(row["weight"])
            if category in configured and abs(configured[category] - seeded) > 1e-9:
                raise ConfigError(
                    f"Severity weight for '{category}' is {configured[category]} in "
                    f"config.yaml but {seeded} in data/seed/severity_weights.csv. "
                    "The seed table carries the published rationale for each weight, "
                    "so a divergence means the documented reasoning does not describe "
                    "the number actually used. Reconcile them."
                )
    return configured


def _pair_metadata(
    seed_pairs: pd.DataFrame | None,
) -> dict[tuple[str, str], dict[str, str]]:
    """Index the seed pair table by ``(drug, gene)``.

    Parameters
    ----------
    seed_pairs : pandas.DataFrame, optional
        ``seed_gene_drug_pairs``, carrying ``severity_category`` and
        ``indication``.

    Returns
    -------
    dict
        ``(drug, gene)`` to ``{"severity_category", "indication"}``.
    """
    if seed_pairs is None or seed_pairs.empty:
        return {}
    return {
        (str(row["drug"]), str(row["gene"])): {
            "severity_category": str(row.get("severity_category") or ""),
            "indication": str(row.get("indication") or ""),
        }
        for row in seed_pairs.to_dict("records")
    }


def compute_priority_index(
    risk_gap: pd.DataFrame,
    prevalence: pd.DataFrame,
    cfg: Config,
    *,
    shares: Mapping[str, float] | None = None,
    shares_table: pd.DataFrame | None = None,
    seed_pairs: pd.DataFrame | None = None,
    severity: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Score every gene-drug pair, and refuse to score the ones it cannot.

    Parameters
    ----------
    risk_gap : pandas.DataFrame
        Phase 3's per-cohort risk table.
    prevalence : pandas.DataFrame
        ``ncd_prevalence``.
    cfg : Config
        Active configuration.
    shares : Mapping of str to float, optional
        Population shares. Resolved via :func:`resolve_population_shares` when
        omitted.
    shares_table : pandas.DataFrame, optional
        ``population_shares``, for that resolution.
    seed_pairs : pandas.DataFrame, optional
        ``seed_gene_drug_pairs``, supplying each pair's severity category.
    severity : pandas.DataFrame, optional
        ``severity_weights``, cross-checked against the configuration.

    Returns
    -------
    pandas.DataFrame
        Columns :data:`PRIORITY_COLUMNS`, scored rows first in descending index
        order followed by unscored rows, with ``rank`` set only on the scored
        ones. ``attrs["missing_prevalence"]`` holds the companion table of
        unscored pairs and ``attrs["shares_source"]`` the share provenance.

    Notes
    -----
    A pair is scored only when it has all three inputs: a weighted national
    risk, a severity category with a configured weight, and a **sourced**
    prevalence for its indication. Anything else is reported with a null index
    and a ``reason``, never with a filled-in guess.

    Examples
    --------
    The acceptance case, ``P_MY = 0.2``, ``W_sev = 5.0``, ``Prev_MY = 0.1``:

    >>> priority_index_value(0.2, 5.0, 0.1)
    0.1
    """
    if shares is None:
        shares, shares_source = resolve_population_shares(cfg, shares_table)
    else:
        shares_source = "caller"

    national = weighted_national_risk(risk_gap, shares)
    prevalence_table = national_prevalence(prevalence, shares, cfg)
    prevalence_lookup = {
        str(row["indication"]): row for row in prevalence_table.to_dict("records")
    }
    weights = _severity_lookup(cfg, severity)
    metadata = _pair_metadata(seed_pairs)
    mapping: Mapping[str, Mapping[str, object]] = (
        cfg.get("policy.indication_prevalence", {}) or {}
    )

    adult_population = cfg.get("policy.adult_population", None)
    if adult_population is None:
        logger.warning(
            "policy.adult_population is null, so estimated_affected_patients cannot "
            "be computed and is reported as NaN. Source the adult denominator from "
            "%s. No guessed denominator is substituted.",
            DOSM_HINT,
        )

    scored: list[dict[str, object]] = []
    missing: list[dict[str, object]] = []

    for row in national.to_dict("records"):
        gene = str(row["gene"])
        drug = str(row["drug"])
        indication = str(row["indication"] or "")
        meta = metadata.get((drug, gene), {})
        category = meta.get("severity_category", "")
        indication = indication or meta.get("indication", "")

        entry: Mapping[str, object] = mapping.get(indication, {}) if indication else {}
        prevalence_indication = str(entry.get("primary", "") or "")
        also_raw = entry.get("also") or []
        also = [str(name) for name in (also_raw if isinstance(also_raw, list) else [])]
        note = (
            "lower bound: the treated population also includes "
            + ", ".join(also)
            if also
            else ""
        )

        base: dict[str, object] = {
            "gene": gene,
            "allele_class": str(row["allele_class"]),
            "drug": drug,
            "indication": indication,
            "prevalence_indication": prevalence_indication,
            "p_my": float(row["p_my"]),
            "severity_category": category,
            "severity_weight": float(weights.get(category, float("nan"))),
            "data_mode": cfg.data_mode,
        }

        reason = ""
        if not category:
            reason = (
                "no severity category: the pair is not in "
                "data/seed/seed_gene_drug_pairs.csv, so no clinical harm category "
                "has been curated for it"
            )
        elif category not in weights:
            reason = (
                f"no severity weight configured for category '{category}' in "
                "policy.severity_weights"
            )
        elif not indication:
            reason = "no therapeutic indication recorded for the pair"
        elif not prevalence_indication:
            reason = (
                f"no policy.indication_prevalence entry maps '{indication}' to a "
                "disease whose prevalence is published"
            )
        elif prevalence_indication not in prevalence_lookup:
            reason = (
                f"no sourced prevalence for '{prevalence_indication}' in the NCD "
                "prevalence table"
            )

        if reason:
            missing.append({**base, "reason": reason})
            continue

        found = prevalence_lookup[prevalence_indication]
        prev = float(found["prevalence"])
        weight = float(weights[category])
        index = priority_index_value(float(row["p_my"]), weight, prev)
        index_low = priority_index_value(float(row["p_my_ci_low"]), weight, prev)
        index_high = priority_index_value(float(row["p_my_ci_high"]), weight, prev)

        if adult_population is None:
            affected = affected_low = affected_high = float("nan")
        else:
            denominator = float(adult_population)
            affected = float(row["p_my"]) * prev * denominator
            affected_low = float(row["p_my_ci_low"]) * prev * denominator
            affected_high = float(row["p_my_ci_high"]) * prev * denominator

        scored.append(
            {
                **base,
                "p_my_ci_low": float(row["p_my_ci_low"]),
                "p_my_ci_high": float(row["p_my_ci_high"]),
                "prevalence": prev,
                "prevalence_source": str(found["prevalence_source"]),
                "prevalence_is_imputed": bool(found["prevalence_is_imputed"]),
                "prevalence_note": note,
                "priority_index": index,
                "priority_index_ci_low": index_low,
                "priority_index_ci_high": index_high,
                "priority_score_0_100": float("nan"),
                "rank": 0,
                "estimated_affected_patients": affected,
                "estimated_affected_ci_low": affected_low,
                "estimated_affected_ci_high": affected_high,
                "adult_population": (
                    float(adult_population) if adult_population is not None else float("nan")
                ),
                "any_imputed_input": bool(row["any_imputed_input"])
                or bool(found["prevalence_is_imputed"]),
                "shares_source": shares_source,
            }
        )

    frame: pd.DataFrame = pd.DataFrame.from_records(
        scored, columns=list(PRIORITY_COLUMNS)
    )
    if not frame.empty:
        frame = frame.sort_values(
            ["priority_index", "gene", "drug"],
            ascending=[False, True, True],
            kind="stable",
        ).reset_index(drop=True)
        frame["rank"] = np.arange(1, len(frame) + 1, dtype="int64")
        frame["priority_score_0_100"] = _normalise(
            frame["priority_index"].to_numpy(dtype=float),
            normalise=bool(cfg.get("policy.normalize_index", True)),
        )

    missing_frame = missing_prevalence_frame_from(missing)

    # Stored as plain records, not as a nested DataFrame: pandas serialises
    # attrs into Parquet metadata as JSON and compares them on every merge, and
    # a DataFrame survives neither.
    frame.attrs["missing_prevalence"] = missing_frame.to_dict("records")
    frame.attrs["shares_source"] = shares_source
    frame.attrs["shares"] = dict(shares)
    frame.attrs["adult_population"] = adult_population
    logger.info(
        "Priority index: %d pair(s) scored, %d reported without a score",
        len(frame),
        len(missing_frame),
    )
    return frame


def missing_prevalence_frame_from(
    records: list[dict[str, object]] | tuple[dict[str, object], ...],
) -> pd.DataFrame:
    """Build the companion table of pairs that could not be scored.

    Parameters
    ----------
    records : list of dict
        Unscored-pair records, each carrying a ``reason``.

    Returns
    -------
    pandas.DataFrame
        Columns :data:`MISSING_PREVALENCE_COLUMNS`, sorted by
        ``(gene, drug, allele_class)``.
    """
    frame: pd.DataFrame = pd.DataFrame.from_records(
        list(records), columns=list(MISSING_PREVALENCE_COLUMNS)
    )
    if frame.empty:
        return frame
    ordered: pd.DataFrame = frame.sort_values(
        ["gene", "drug", "allele_class"], kind="stable"
    ).reset_index(drop=True)
    return ordered


def missing_prevalence_frame(index_df: pd.DataFrame) -> pd.DataFrame:
    """Recover the unscored-pair table from a priority index frame.

    Parameters
    ----------
    index_df : pandas.DataFrame
        Output of :func:`compute_priority_index`.

    Returns
    -------
    pandas.DataFrame
        The companion table; empty when every pair was scored.
    """
    return missing_prevalence_frame_from(index_df.attrs.get("missing_prevalence", []))


def _normalise(values: np.ndarray, *, normalise: bool) -> np.ndarray:
    """Min-max scale the raw index onto 0-100.

    Parameters
    ----------
    values : numpy.ndarray
        Raw priority indices.
    normalise : bool
        When False, the raw values are returned unchanged
        (``policy.normalize_index: false``).

    Returns
    -------
    numpy.ndarray
        Scores with the top-ranked pair at exactly 100 and the lowest at 0.

    Notes
    -----
    When every pair scores the same raw index the range is zero and min-max is
    undefined; all rows then take 100, because they are jointly top-ranked and
    assigning 0 would read as "no priority" for pairs that tie for first.

    The lowest-ranked pair scoring exactly 0 is a property of min-max
    normalisation, not a claim that the pair carries no risk. Its raw index is
    in ``priority_index``, which is why both columns are published.
    """
    if not normalise or values.size == 0:
        return values
    lowest = float(np.nanmin(values))
    highest = float(np.nanmax(values))
    if highest - lowest <= 0:
        return np.full_like(values, 100.0)
    return 100.0 * (values - lowest) / (highest - lowest)


def rank_priorities(index_df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Take the top ``top_n`` pairs in index order.

    Parameters
    ----------
    index_df : pandas.DataFrame
        Output of :func:`compute_priority_index`.
    top_n : int, optional
        Number of rows to keep. Default 20.

    Returns
    -------
    pandas.DataFrame
        The highest-scoring rows, re-indexed from 0, with ``rank`` preserved
        from the full table so a row's rank does not change with ``top_n``.

    Raises
    ------
    ValueError
        If ``top_n`` is not positive.
    """
    if top_n <= 0:
        raise ValueError(f"top_n must be positive; got {top_n}.")
    if index_df.empty:
        unchanged: pd.DataFrame = index_df.copy()
        return unchanged
    ordered: pd.DataFrame = index_df.sort_values(
        ["priority_index", "gene", "drug"], ascending=[False, True, True], kind="stable"
    ).head(top_n)
    result: pd.DataFrame = ordered.reset_index(drop=True)
    result.attrs = dict(index_df.attrs)
    return result


def _weight_scenarios(
    categories: list[str], perturbation: float, cfg: Config, seed: int
) -> tuple[list[dict[str, float]], str]:
    """Enumerate the severity-weight scenarios to re-rank under.

    Parameters
    ----------
    categories : list of str
        Harm categories carrying a weight.
    perturbation : float
        Fractional perturbation, e.g. 0.25 for +-25%.
    cfg : Config
        Active configuration; ``policy.max_sensitivity_scenarios`` and
        ``policy.n_sensitivity_draws``.
    seed : int
        Seed for the sampled fallback.

    Returns
    -------
    tuple of (list, str)
        Multipliers per category per scenario, and the method used:
        ``"exhaustive_corners"`` or ``"random_draws"``.

    Notes
    -----
    The corner enumeration puts every weight at either end of its interval
    simultaneously, which is where a rank flip is most likely, and it needs no
    random draws at all — so the stability figure is exact rather than an
    estimate. Six categories give 64 scenarios. Beyond
    ``max_sensitivity_scenarios`` the space is sampled uniformly instead, with
    the reduction recorded in the output.
    """
    maximum = int(cfg.get("policy.max_sensitivity_scenarios", 4096))
    corners = 2 ** len(categories)
    if corners <= maximum:
        scenarios = [
            {
                category: 1.0 + (perturbation if sign else -perturbation)
                for category, sign in zip(categories, signs, strict=True)
            }
            for signs in itertools.product([False, True], repeat=len(categories))
        ]
        return scenarios, "exhaustive_corners"

    draws = int(cfg.get("policy.n_sensitivity_draws", 1000))  # pragma: no cover
    generator = np.random.default_rng(seed)  # pragma: no cover
    return (  # pragma: no cover
        [
            dict(
                zip(
                    categories,
                    generator.uniform(
                        1.0 - perturbation, 1.0 + perturbation, len(categories)
                    ),
                    strict=True,
                )
            )
            for _ in range(draws)
        ],
        "random_draws",
    )


def sensitivity_analysis(
    risk_gap: pd.DataFrame,
    prevalence: pd.DataFrame,
    cfg: Config,
    weight_perturbation: float = 0.25,
    *,
    shares: Mapping[str, float] | None = None,
    shares_table: pd.DataFrame | None = None,
    seed_pairs: pd.DataFrame | None = None,
    severity: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Re-rank under perturbed severity weights and report rank stability.

    Parameters
    ----------
    risk_gap, prevalence : pandas.DataFrame
        As for :func:`compute_priority_index`.
    cfg : Config
        Active configuration.
    weight_perturbation : float, optional
        Fractional perturbation applied to every severity weight. Default 0.25.
    shares, shares_table, seed_pairs, severity
        As for :func:`compute_priority_index`.

    Returns
    -------
    pandas.DataFrame
        One row per pair: ``gene``, ``drug``, ``baseline_rank``,
        ``best_rank``, ``worst_rank``, ``rank_range``, ``mean_rank``,
        ``times_in_top_k``, ``top_k_stability`` (the share of scenarios in which
        the pair stays in the top *k*), ``k`` and ``n_scenarios``, sorted by
        baseline rank. ``attrs["method"]`` names the scan used.

    Raises
    ------
    ValueError
        If ``weight_perturbation`` is negative or at least 1 — a perturbation of
        1 would allow a weight of zero, which deletes a harm category rather
        than varying it.

    Notes
    -----
    The severity weights are the one input to the index with no empirical
    backing, so this is not an optional robustness appendix: it is what
    distinguishes a defensible policy index from an arbitrary one. If a pair's
    rank survives every corner of a +-25% box around the weights, the ranking
    is a property of the frequencies and prevalences, not of the curator's
    opinion.

    Only the *severity weights* are perturbed here. The frequencies carry their
    own bootstrap interval, already published as ``priority_index_ci_low`` and
    ``priority_index_ci_high``.
    """
    if not 0.0 <= weight_perturbation < 1.0:
        raise ValueError(
            f"weight_perturbation must be in [0, 1); got {weight_perturbation}. "
            "At 1.0 a weight can reach zero, which removes a harm category from the "
            "index rather than varying it."
        )

    import copy
    import dataclasses

    baseline = compute_priority_index(
        risk_gap,
        prevalence,
        cfg,
        shares=shares,
        shares_table=shares_table,
        seed_pairs=seed_pairs,
        severity=severity,
    )
    if baseline.empty:
        empty: pd.DataFrame = pd.DataFrame(
            columns=[
                "gene", "drug", "baseline_rank", "best_rank", "worst_rank",
                "rank_range", "mean_rank", "times_in_top_k", "top_k_stability",
                "k", "n_scenarios",
            ]
        )
        empty.attrs["method"] = "no_scored_pairs"
        return empty

    top_k = int(cfg.get("policy.sensitivity_top_k", 5))
    configured = {
        str(name): float(weight)
        for name, weight in (cfg.get("policy.severity_weights") or {}).items()
    }
    categories = sorted(configured)
    scenarios, method = _weight_scenarios(
        categories, float(weight_perturbation), cfg, cfg.seed
    )

    keys = [
        (str(row["gene"]), str(row["drug"]), str(row["allele_class"]))
        for row in baseline.to_dict("records")
    ]
    ranks: dict[tuple[str, str, str], list[int]] = {key: [] for key in keys}

    for multipliers in scenarios:
        raw = copy.deepcopy(cfg.raw)
        raw["policy"]["severity_weights"] = {
            category: configured[category] * multipliers[category]
            for category in categories
        }
        perturbed = compute_priority_index(
            risk_gap,
            prevalence,
            dataclasses.replace(cfg, raw=raw),
            shares=shares,
            shares_table=shares_table,
            seed_pairs=seed_pairs,
            # The seed table is deliberately NOT passed through: it holds the
            # unperturbed weights and _severity_lookup would reject the
            # perturbation as a config/seed divergence.
            severity=None,
        )
        position = {
            (str(row["gene"]), str(row["drug"]), str(row["allele_class"])): int(row["rank"])
            for row in perturbed.to_dict("records")
        }
        for key in keys:
            ranks[key].append(position.get(key, len(keys) + 1))

    records: list[dict[str, object]] = []
    for row in baseline.to_dict("records"):
        key = (str(row["gene"]), str(row["drug"]), str(row["allele_class"]))
        observed = np.array(ranks[key], dtype=int)
        in_top = int((observed <= top_k).sum())
        records.append(
            {
                "gene": key[0],
                "drug": key[1],
                "allele_class": key[2],
                "severity_category": str(row["severity_category"]),
                "baseline_rank": int(row["rank"]),
                "best_rank": int(observed.min()),
                "worst_rank": int(observed.max()),
                "rank_range": int(observed.max() - observed.min()),
                "mean_rank": float(observed.mean()),
                "times_in_top_k": in_top,
                "top_k_stability": float(in_top / len(observed)),
                "k": top_k,
                "n_scenarios": len(observed),
            }
        )

    frame = pd.DataFrame.from_records(records)
    ordered: pd.DataFrame = frame.sort_values(
        ["baseline_rank", "gene", "drug"], kind="stable"
    ).reset_index(drop=True)
    ordered.attrs["method"] = method
    ordered.attrs["weight_perturbation"] = float(weight_perturbation)
    logger.info(
        "Rank stability over %d %s scenarios at +-%.0f%%: %d of %d pairs hold the "
        "top %d in every scenario",
        len(scenarios),
        method,
        100 * weight_perturbation,
        int((ordered["top_k_stability"] >= 1.0).sum()),
        len(ordered),
        top_k,
    )
    return ordered


def build(cfg: Config) -> dict[str, object]:
    """Run the whole Phase 6 stage: index, ranking, sensitivity and the chart.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    dict
        Summary counts for the CLI, including ``_elapsed_ms``.

    Raises
    ------
    ConfigError
        If the population shares cannot be resolved. The index is a national
        figure; without demography there is nothing to compute.
    """
    from mypgx.etl.build_warehouse import read_table
    from mypgx.logging_utils import write_run_manifest
    from mypgx.viz.charts import priority_bar_chart, write_figure

    started = time.perf_counter()

    risk_gap = read_table(cfg, "risk_gap")
    prevalence = read_table(cfg, "ncd_prevalence")
    shares_table = read_table(cfg, "population_shares")
    seed_pairs = read_table(cfg, "seed_gene_drug_pairs")
    severity = read_table(cfg, "severity_weights")

    shares, shares_source = resolve_population_shares(cfg, shares_table)
    index = compute_priority_index(
        risk_gap,
        prevalence,
        cfg,
        shares=shares,
        seed_pairs=seed_pairs,
        severity=severity,
    )
    missing_frame = missing_prevalence_frame(index)
    top_n = int(cfg.get("policy.top_n", 20))
    ranked = rank_priorities(index, top_n)
    stability = sensitivity_analysis(
        risk_gap,
        prevalence,
        cfg,
        float(cfg.get("policy.weight_perturbation", 0.25)),
        shares=shares,
        seed_pairs=seed_pairs,
        severity=severity,
    )

    processed = cfg.path("data_processed")
    tables = cfg.path("tables")
    figures = cfg.path("figures") / "policy"
    figures.mkdir(parents=True, exist_ok=True)

    # attrs are dropped before writing: the Parquet writer serialises them into
    # the file's metadata, and the companion table belongs in its own CSV.
    index_out = index.copy()
    index_out.attrs = {}
    index_out.to_parquet(
        processed / "priority_index.parquet", index=False, compression="snappy"
    )
    index.to_csv(tables / "priority_index.csv", index=False, lineterminator="\n")
    ranked.to_csv(tables / "priority_index_top.csv", index=False, lineterminator="\n")
    missing_frame.to_csv(
        tables / "priority_index_missing_prevalence.csv",
        index=False,
        lineterminator="\n",
    )
    stability.to_csv(
        tables / "priority_rank_stability.csv", index=False, lineterminator="\n"
    )
    stability.to_parquet(
        processed / "priority_rank_stability.parquet", index=False, compression="snappy"
    )

    chart_path = write_figure(
        priority_bar_chart(ranked, cfg), figures / "priority_index.html"
    )

    top_k = int(cfg.get("policy.sensitivity_top_k", 5))
    fully_stable = (
        int((stability["top_k_stability"] >= 1.0).sum()) if not stability.empty else 0
    )
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    write_run_manifest(
        processed,
        stage="policy",
        config=cfg,
        inputs={
            "risk_gap": str(processed / "risk_gap.parquet"),
            "ncd_prevalence": str(processed / "ncd_prevalence.parquet"),
            "population_shares": str(processed / "population_shares.parquet"),
        },
        extra={
            "scored_pairs": len(index),
            "unscored_pairs": len(missing_frame),
            "shares_source": shares_source,
            "shares": {k: float(v) for k, v in sorted(shares.items())},
            "adult_population": cfg.get("policy.adult_population", None),
            "weight_perturbation": float(cfg.get("policy.weight_perturbation", 0.25)),
            "sensitivity_method": str(stability.attrs.get("method", "")),
            "n_scenarios": int(stability["n_scenarios"].iloc[0])
            if not stability.empty
            else 0,
            f"pairs_always_in_top_{top_k}": fully_stable,
            "chart": chart_path.name,
            "elapsed_ms": elapsed_ms,
        },
    )

    return {
        "scored_pairs": len(index),
        "unscored_pairs": len(missing_frame),
        "scenarios": int(stability["n_scenarios"].iloc[0]) if not stability.empty else 0,
        f"always_top_{top_k}": fully_stable,
        "_index": index,
        "_stability": stability,
        "_shares_source": shares_source,
        "_chart": str(chart_path),
        "_elapsed_ms": elapsed_ms,
    }
