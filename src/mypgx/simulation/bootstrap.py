"""Percentile bootstrap confidence intervals over **source** allele counts.

The distinction this module exists to enforce: a confidence interval on a
population risk estimate must reflect uncertainty in the *published allele
frequency*, not merely noise in our own simulation. Simulation noise is
something we control — it shrinks to nothing by drawing more synthetic patients,
and an interval built from it would narrow towards zero while saying nothing
about whether the underlying frequency is well established. A frequency measured
in 184 Malaysian Indians is genuinely less certain than one measured in 30,000
gnomAD East Asians, and that is what the reader needs to see.

So :func:`bootstrap_allele_frequency` resamples the **allele count**
binomially from the source's own sample size, maps each resampled frequency
through the gene's risk model, and takes percentiles of the resulting risk
probabilities.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from mypgx.logging_utils import get_logger
from mypgx.simulation.hardy_weinberg import risk_probability

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config

__all__ = [
    "CI_METHOD_BOOTSTRAP",
    "CI_METHOD_UNINFORMATIVE",
    "bootstrap_all_loci",
    "bootstrap_allele_frequency",
    "bootstrap_ci",
    "bootstrap_cohort_risk",
    "bootstrap_risk_probability",
    "percentile_bounds",
]

logger = get_logger(__name__)

#: Reported in the ``ci_method`` column when a real bootstrap was performed.
CI_METHOD_BOOTSTRAP = "percentile_bootstrap_on_source_allele_count"

#: Reported when the source did not record a sample size. The interval is then
#: the whole unit interval: we genuinely do not know the precision, and a
#: narrower interval would be an invention.
CI_METHOD_UNINFORMATIVE = "uninformative_no_source_sample_size"


def percentile_bounds(ci_level: float) -> tuple[float, float]:
    """Convert a confidence level to lower and upper percentile positions.

    Parameters
    ----------
    ci_level : float
        Confidence level in ``(0, 1)``, e.g. ``0.95``.

    Returns
    -------
    tuple of float
        ``(lower_percentile, upper_percentile)`` in percent, e.g.
        ``(2.5, 97.5)``.

    Raises
    ------
    ValueError
        If ``ci_level`` is not strictly inside ``(0, 1)``.
    """
    level = float(ci_level)
    if not 0.0 < level < 1.0:
        raise ValueError(f"ci_level must lie in (0, 1), got {level!r}")
    tail = (1.0 - level) / 2.0 * 100.0
    return (tail, 100.0 - tail)


def bootstrap_ci(
    estimator: Callable[[np.ndarray], float],
    data: np.ndarray,
    n_boot: int,
    ci_level: float,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Percentile bootstrap confidence interval for an arbitrary estimator.

    Parameters
    ----------
    estimator : callable
        Maps a resampled 1-D array to a scalar statistic.
    data : numpy.ndarray
        Observed sample, resampled with replacement.
    n_boot : int
        Number of bootstrap replicates. Must be positive.
    ci_level : float
        Confidence level, e.g. ``0.95``.
    rng : numpy.random.Generator
        Seeded generator.

    Returns
    -------
    tuple of float
        ``(point_estimate, ci_low, ci_high)``. The point estimate is the
        estimator applied to the observed data, not the bootstrap mean, so it
        does not move with the number of replicates.

    Raises
    ------
    ValueError
        If ``data`` is empty or ``n_boot`` is not positive.
    """
    sample = np.asarray(data)
    if sample.size == 0:
        raise ValueError("Cannot bootstrap an empty sample.")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")

    point = float(estimator(sample))
    indices = rng.integers(0, sample.size, size=(int(n_boot), sample.size))
    replicates = np.fromiter(
        (estimator(sample[row]) for row in indices), dtype=float, count=int(n_boot)
    )
    low_pct, high_pct = percentile_bounds(ci_level)
    low, high = np.percentile(replicates, [low_pct, high_pct])
    return (point, float(low), float(high))


def bootstrap_allele_frequency(
    freq: float,
    sample_size_2n: int | None,
    n_boot: int,
    ci_level: float,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Propagate source sampling uncertainty into an allele frequency interval.

    Resamples the allele count as ``Binomial(2n, freq)`` and divides by ``2n``.
    This is the statistically important one: the interval reflects how well the
    published frequency itself is established, which is what differs between a
    184-individual AFND sample set and a 30,000-chromosome gnomAD group.

    Parameters
    ----------
    freq : float
        Published allele frequency, in ``[0, 1]``.
    sample_size_2n : int or None
        Chromosomes sampled. ``None`` when the source did not record it.
    n_boot : int
        Number of bootstrap replicates.
    ci_level : float
        Confidence level, e.g. ``0.95``.
    rng : numpy.random.Generator
        Seeded generator.

    Returns
    -------
    tuple of float
        ``(point_estimate, ci_low, ci_high)``. When ``sample_size_2n`` is
        ``None`` the interval is ``(0.0, 1.0)`` — see
        :data:`CI_METHOD_UNINFORMATIVE`.

    Raises
    ------
    ValueError
        If ``freq`` is outside ``[0, 1]``, ``sample_size_2n`` is not positive,
        or ``n_boot`` is not positive.

    Notes
    -----
    A degenerate frequency of exactly 0 gives the interval ``(0.0, 0.0)``: every
    binomial draw is zero, so the percentile interval collapses. That is the
    honest bootstrap answer and is reported as such rather than being widened to
    a one-sided interval, but it should be read as "no carriers were observed in
    this sample", not as "the frequency is known to be zero". The same applies
    symmetrically at 1.
    """
    probability = float(freq)
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"freq must lie in [0, 1], got {probability!r}")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")

    if sample_size_2n is None or pd.isna(sample_size_2n):
        logger.warning(
            "No source sample size for a frequency of %.4f; reporting an "
            "uninformative (0, 1) interval rather than inventing a precision.",
            probability,
        )
        return (probability, 0.0, 1.0)

    size = int(sample_size_2n)
    if size <= 0:
        raise ValueError(f"sample_size_2n must be positive, got {sample_size_2n!r}")

    counts = rng.binomial(size, probability, size=int(n_boot))
    replicates = counts / size
    low_pct, high_pct = percentile_bounds(ci_level)
    low, high = np.percentile(replicates, [low_pct, high_pct])
    return (probability, float(low), float(high))


def bootstrap_risk_probability(
    freq: float,
    sample_size_2n: int | None,
    risk_model: str,
    n_boot: int,
    ci_level: float,
    rng: np.random.Generator,
    *,
    intermediate_weight: float = 0.5,
) -> tuple[float, float, float]:
    """Confidence interval for a population risk probability.

    Each bootstrap replicate of the source allele frequency is mapped through
    :func:`~mypgx.simulation.hardy_weinberg.risk_probability` before the
    percentiles are taken, so the interval is on the quantity actually reported
    rather than on ``q``. Transforming the interval endpoints instead would be
    equivalent only because the risk models happen to be monotone in ``q``;
    doing it this way keeps that from being a hidden assumption.

    Parameters
    ----------
    freq : float
        Combined risk allele frequency ``q``.
    sample_size_2n : int or None
        Chromosomes sampled in the source.
    risk_model : str
        Risk model name for the gene.
    n_boot : int
        Bootstrap replicates.
    ci_level : float
        Confidence level.
    rng : numpy.random.Generator
        Seeded generator.
    intermediate_weight : float, optional
        Heterozygote weight under ``additive_intermediate``.

    Returns
    -------
    tuple of float
        ``(risk_probability, ci_low, ci_high)``.
    """
    point = risk_probability(freq, risk_model, intermediate_weight)

    if sample_size_2n is None or pd.isna(sample_size_2n):
        return (point, 0.0, 1.0)

    size = int(sample_size_2n)
    if size <= 0:
        raise ValueError(f"sample_size_2n must be positive, got {sample_size_2n!r}")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")

    counts = rng.binomial(size, float(freq), size=int(n_boot))
    resampled_q = counts / size
    replicates = np.fromiter(
        (
            risk_probability(float(value), risk_model, intermediate_weight)
            for value in resampled_q
        ),
        dtype=float,
        count=int(n_boot),
    )
    low_pct, high_pct = percentile_bounds(ci_level)
    low, high = np.percentile(replicates, [low_pct, high_pct])
    # The point estimate is computed from the published frequency, so it can sit
    # a hair outside a percentile interval when q is at a boundary. Widening to
    # include it keeps the reported interval honest about containing the
    # estimate, and the adjustment is at most one bootstrap quantile step.
    return (point, float(min(low, point)), float(max(high, point)))


def bootstrap_cohort_risk(
    freqs: pd.DataFrame,
    cohort: str,
    gene: str,
    cfg: Config,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Bootstrap risk-probability intervals for every locus of one gene/cohort.

    Parameters
    ----------
    freqs : pandas.DataFrame
        The risk-locus table from
        :func:`~mypgx.simulation.monte_carlo.build_risk_loci`.
    cohort : str
        Population to report.
    gene : str
        Gene symbol to filter to.
    cfg : Config
        Active configuration, for ``n_bootstrap``, ``ci_level`` and the
        intermediate weight.
    rng : numpy.random.Generator
        Seeded generator.

    Returns
    -------
    pandas.DataFrame
        One row per locus: ``locus``, ``gene``, ``cohort``, ``q_lof``,
        ``risk_model``, ``risk_prob``, ``ci_low``, ``ci_high``, ``ci_level``,
        ``ci_method``, ``n_source_2n``, ``any_imputed_input``. Sorted by locus.
    """
    n_boot = int(cfg.get("simulation.n_bootstrap"))
    ci_level = float(cfg.get("simulation.ci_level"))
    weight = float(cfg.get("simulation.intermediate_weight"))

    subset = freqs.loc[
        (freqs["population"] == cohort) & (freqs["gene"] == gene)
    ].sort_values("locus", kind="stable")

    records: list[dict[str, object]] = []
    for row in subset.itertuples(index=False):
        size = None if pd.isna(row.n_source_2n) else int(row.n_source_2n)
        point, low, high = bootstrap_risk_probability(
            float(row.q_lof),
            size,
            str(row.risk_model),
            n_boot,
            ci_level,
            rng,
            intermediate_weight=weight,
        )
        records.append(
            {
                "locus": str(row.locus),
                "gene": gene,
                "cohort": cohort,
                "q_lof": float(row.q_lof),
                "risk_model": str(row.risk_model),
                "risk_prob": point,
                "ci_low": low,
                "ci_high": high,
                "ci_level": ci_level,
                "ci_method": (
                    CI_METHOD_BOOTSTRAP if size is not None else CI_METHOD_UNINFORMATIVE
                ),
                "n_source_2n": size,
                "any_imputed_input": bool(row.any_imputed_input),
            }
        )

    frame = pd.DataFrame.from_records(
        records,
        columns=[
            "locus", "gene", "cohort", "q_lof", "risk_model", "risk_prob", "ci_low",
            "ci_high", "ci_level", "ci_method", "n_source_2n", "any_imputed_input",
        ],
    )
    ordered: pd.DataFrame = frame.sort_values("locus", kind="stable").reset_index(
        drop=True
    )
    return ordered


def bootstrap_all_loci(
    freqs: pd.DataFrame, cfg: Config, rng: np.random.Generator
) -> pd.DataFrame:
    """Bootstrap every ``(locus, cohort)`` in the risk-locus table.

    Parameters
    ----------
    freqs : pandas.DataFrame
        The risk-locus table.
    cfg : Config
        Active configuration.
    rng : numpy.random.Generator
        Seeded generator; consumed in a deterministic locus order.

    Returns
    -------
    pandas.DataFrame
        Concatenation of :func:`bootstrap_cohort_risk` over every gene and
        cohort present, sorted by ``(cohort, locus)``.
    """
    frames: list[pd.DataFrame] = []
    for cohort in sorted(freqs["population"].dropna().unique()):
        for gene in sorted(freqs["gene"].dropna().unique()):
            frame = bootstrap_cohort_risk(freqs, str(cohort), str(gene), cfg, rng)
            if not frame.empty:
                frames.append(frame)
    if not frames:  # pragma: no cover - defensive
        empty: pd.DataFrame = pd.DataFrame()
        return empty
    combined: pd.DataFrame = pd.concat(frames, ignore_index=True)
    ordered: pd.DataFrame = combined.sort_values(
        ["cohort", "locus"], kind="stable"
    ).reset_index(drop=True)
    return ordered
