"""Hardy-Weinberg genotype proportions and the per-gene genetic risk models.

For a risk allele at frequency ``q`` with reference allele ``p = 1 - q``, the
Hardy-Weinberg expectation partitions the population into three genotypes::

    p**2 + 2pq + q**2 = 1

    p**2  -> homozygous wild type   (normal metaboliser)
    2pq   -> heterozygous carrier   (often intermediate metaboliser)
    q**2  -> homozygous variant     (poor metaboliser / high risk)

Which of those genotypes counts as *at actionable genetic risk* is not a
property of the mathematics — it is a clinical judgement that differs by gene,
and it is configured per gene in ``config.yaml:simulation.risk_models`` rather
than hard-coded anywhere:

- ``recessive`` (``q**2``) — only homozygotes are affected.
- ``dominant_carrier`` (``2pq + q**2``) — one copy suffices. This is the
  correct model for ``HLA-B*15:02`` and ``HLA-B*58:01``, where a single allele
  confers the SJS/TEN risk. Using ``q**2`` for HLA would understate carrier
  prevalence by roughly an order of magnitude at these frequencies.
- ``additive_intermediate`` (``q**2 + w * 2pq``) — homozygotes weighted 1.0 and
  heterozygotes weighted by a configurable factor, modelling the CYP2C19-style
  dose-response where intermediate metabolisers carry partial actionable risk.

HWE assumes a large, randomly mating population with no selection, mutation or
migration at the locus. Malaysia's population has real structure and admixture,
so these proportions are an approximation; :func:`hwe_chisq_test` is provided to
check the assumption wherever a source reports observed genotype counts.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import stats

from mypgx.constants import RiskModel

__all__ = [
    "HWETestResult",
    "combined_lof_frequency",
    "hwe_chisq_test",
    "hwe_genotype_frequencies",
    "risk_probability",
]

#: Tolerance for treating a frequency as degenerate (0 or 1). Below this the
#: chi-square test against HWE is undefined because an expected count is zero.
_DEGENERATE_TOLERANCE = 1e-12


def _validate_frequency(q: float, name: str = "q") -> float:
    """Validate that a frequency lies in ``[0, 1]``.

    Parameters
    ----------
    q : float
        Candidate allele frequency.
    name : str, optional
        Parameter name, for the error message.

    Returns
    -------
    float
        ``q`` as a float.

    Raises
    ------
    ValueError
        If ``q`` is not finite or lies outside ``[0, 1]``. A frequency outside
        the unit interval usually means a percentage was not divided by 100,
        which would silently inflate every downstream risk estimate.
    """
    value = float(q)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {q!r}")
    if value < 0.0 or value > 1.0:
        raise ValueError(
            f"{name} must be a frequency in [0, 1], got {value!r}. "
            "A value above 1 usually means a percentage was not divided by 100."
        )
    return value


def hwe_genotype_frequencies(q: float) -> tuple[float, float, float]:
    """Return ``(p_sq, two_pq, q_sq)`` for risk allele frequency ``q``.

    Parameters
    ----------
    q : float
        Risk allele frequency, in ``[0, 1]``.

    Returns
    -------
    tuple of float
        ``(p**2, 2pq, q**2)`` — the expected proportions of homozygous wild
        type, heterozygous carriers and homozygous variant carriers.

    Raises
    ------
    ValueError
        If ``q`` lies outside ``[0, 1]`` or is not finite.

    Notes
    -----
    The three values are computed directly rather than renormalised to sum to
    exactly 1. Renormalising would mask an arithmetic error; the sum is
    guaranteed to within floating-point representation error instead, which is
    what :func:`math.fsum` in the tests checks.

    Examples
    --------
    >>> hwe_genotype_frequencies(0.3)
    (0.48999999999999994, 0.42, 0.09)
    """
    risk = _validate_frequency(q)
    reference = 1.0 - risk
    return (reference * reference, 2.0 * reference * risk, risk * risk)


def combined_lof_frequency(allele_freqs: Mapping[str, float]) -> float:
    """Sum several no-function allele frequencies into one functional class.

    Star alleles at a locus are mutually exclusive on a haplotype, so the
    frequency of "any no-function allele" is the sum of the individual allele
    frequencies.

    Parameters
    ----------
    allele_freqs : mapping of str to float
        Allele designation to frequency, e.g. ``{"*2": 0.31, "*3": 0.06}``.
        Only alleles that belong in the risk class should be passed; an
        increased-function allele such as ``CYP2C19*17`` must not be summed in
        here, because it moves metabolism in the opposite direction.

    Returns
    -------
    float
        Combined frequency ``q_LoF``, in ``[0, 1]``. An empty mapping gives
        ``0.0``.

    Raises
    ------
    ValueError
        If any individual frequency is outside ``[0, 1]``, or if the sum exceeds
        1 by more than floating-point tolerance — which would mean the alleles
        are not mutually exclusive, or a frequency was double-counted.

    Notes
    -----
    **MODELLING ASSUMPTION:** collapsing ``*2`` and ``*3`` into a single
    no-function class is standard for phenotype-level pharmacogenomic risk, but
    it discards allele-specific detail. A ``*2/*3`` compound heterozygote and a
    ``*2/*2`` homozygote are both counted as homozygous-variant here, which is
    correct at the phenotype level (both are poor metabolisers) and wrong at the
    allele level. Documented in ``docs/assumptions.md``.

    Examples
    --------
    >>> combined_lof_frequency({"*2": 0.31, "*3": 0.062})
    0.372
    """
    total = 0.0
    for allele, frequency in sorted(allele_freqs.items()):
        total += _validate_frequency(frequency, name=f"frequency of {allele}")
    if total > 1.0 + 1e-9:
        raise ValueError(
            f"Combined no-function allele frequency is {total!r}, which exceeds 1. "
            "Star alleles are mutually exclusive on a haplotype, so this means an "
            f"allele was double-counted or a frequency is wrong: {dict(allele_freqs)}"
        )
    return min(total, 1.0)


def risk_probability(
    q: float, risk_model: str, intermediate_weight: float = 0.5
) -> float:
    """Population probability of being at actionable genetic risk at one locus.

    Parameters
    ----------
    q : float
        Risk allele frequency (or combined no-function frequency), in
        ``[0, 1]``.
    risk_model : str
        One of ``"recessive"``, ``"dominant_carrier"`` or
        ``"additive_intermediate"``; see :class:`~mypgx.constants.RiskModel`.
    intermediate_weight : float, optional
        Weight applied to heterozygotes under ``additive_intermediate``, in
        ``[0, 1]``. Default 0.5.

    Returns
    -------
    float
        Probability in ``[0, 1]``.

    Raises
    ------
    ValueError
        If ``q`` or ``intermediate_weight`` is outside ``[0, 1]``, or if
        ``risk_model`` is not a recognised model. An unrecognised model is an
        error rather than a silent fallback: defaulting to ``recessive`` for a
        gene that should be ``dominant_carrier`` would understate HLA-mediated
        hypersensitivity risk by about an order of magnitude.

    Examples
    --------
    >>> round(risk_probability(0.1, "dominant_carrier"), 12)
    0.19
    >>> risk_probability(0.1, "recessive")
    0.010000000000000002
    """
    p_sq, two_pq, q_sq = hwe_genotype_frequencies(q)

    try:
        model = RiskModel(risk_model)
    except ValueError as exc:
        permitted = ", ".join(sorted(m.value for m in RiskModel))
        raise ValueError(
            f"Unknown risk_model {risk_model!r}. Permitted models: {permitted}. "
            "Set it per gene under config.yaml:simulation.risk_models."
        ) from exc

    if model is RiskModel.RECESSIVE:
        return q_sq
    if model is RiskModel.DOMINANT_CARRIER:
        # Equivalently 1 - (1 - q)**2. Written as the genotype sum so it reads
        # as "heterozygotes plus homozygotes", which is the clinical statement.
        return math.fsum((two_pq, q_sq))

    weight = _validate_frequency(intermediate_weight, name="intermediate_weight")
    del p_sq
    return math.fsum((q_sq, weight * two_pq))


@dataclass(frozen=True)
class HWETestResult:
    """Outcome of a chi-square goodness-of-fit test against HWE expectation.

    Attributes
    ----------
    statistic : float
        Pearson chi-square statistic.
    p_value : float
        Upper-tail probability under the null of Hardy-Weinberg equilibrium.
    degrees_of_freedom : int
        1 for a biallelic locus: three genotype categories, minus one for the
        total, minus one for the allele frequency estimated from the data.
    q_hat : float
        Risk allele frequency estimated from the observed genotype counts.
    observed : tuple of int
        ``(n_wild_type, n_heterozygous, n_homozygous_variant)`` as supplied.
    expected : tuple of float
        Expected counts under HWE at ``q_hat``.
    n_total : int
        Total individuals genotyped.
    is_degenerate : bool
        ``True`` when the locus is monomorphic in the sample, so at least one
        expected count is zero and the test is undefined. The statistic and
        p-value are then reported as ``0.0`` and ``1.0``, and no conclusion
        about equilibrium should be drawn.
    """

    statistic: float
    p_value: float
    degrees_of_freedom: int
    q_hat: float
    observed: tuple[int, int, int]
    expected: tuple[float, float, float]
    n_total: int
    is_degenerate: bool

    def in_equilibrium(self, alpha: float = 0.05) -> bool:
        """Whether the observed counts are consistent with HWE at level ``alpha``.

        Parameters
        ----------
        alpha : float, optional
            Significance threshold. Default 0.05.

        Returns
        -------
        bool
            ``True`` when the null of equilibrium is **not** rejected. Note the
            asymmetry: failing to reject is not evidence of equilibrium,
            particularly in a small sample.
        """
        if self.is_degenerate:
            return True
        return self.p_value > alpha


def hwe_chisq_test(obs_counts: tuple[int, int, int]) -> HWETestResult:
    """Chi-square goodness-of-fit test of observed genotype counts against HWE.

    Used to sanity-check any source that reports observed genotype counts rather
    than allele frequencies. A significant result means the HWE-derived
    proportions this project relies on do not describe that sample — because of
    population structure, non-random mating, recent admixture or a genotyping
    artefact — and the finding is reported rather than suppressed.

    Parameters
    ----------
    obs_counts : tuple of int
        ``(n_wild_type, n_heterozygous, n_homozygous_variant)``, all
        non-negative.

    Returns
    -------
    HWETestResult
        Statistic, p-value, estimated allele frequency, and expected counts.

    Raises
    ------
    ValueError
        If any count is negative or the total is zero.

    Examples
    --------
    A sample consistent with equilibrium at ``q = 0.3``:

    >>> result = hwe_chisq_test((490, 420, 90))
    >>> round(result.q_hat, 6)
    0.3
    >>> result.in_equilibrium()
    True
    """
    if len(obs_counts) != 3:  # pragma: no cover - signature guard
        raise ValueError(f"obs_counts must have three entries, got {len(obs_counts)}")
    counts = tuple(int(count) for count in obs_counts)
    if any(count < 0 for count in counts):
        raise ValueError(f"Genotype counts must be non-negative, got {counts}")

    n_total = sum(counts)
    if n_total == 0:
        raise ValueError("Genotype counts sum to zero; nothing to test.")

    n_wt, n_het, n_hom = counts
    q_hat = (2 * n_hom + n_het) / (2 * n_total)
    p_sq, two_pq, q_sq = hwe_genotype_frequencies(q_hat)
    expected = (p_sq * n_total, two_pq * n_total, q_sq * n_total)

    if min(expected) <= _DEGENERATE_TOLERANCE:
        return HWETestResult(
            statistic=0.0,
            p_value=1.0,
            degrees_of_freedom=1,
            q_hat=q_hat,
            observed=(n_wt, n_het, n_hom),
            expected=expected,
            n_total=n_total,
            is_degenerate=True,
        )

    statistic = float(
        np.sum(
            (np.asarray(counts, dtype=float) - np.asarray(expected)) ** 2
            / np.asarray(expected)
        )
    )
    # One degree of freedom: three categories, minus one for the fixed total,
    # minus one for the allele frequency estimated from these same data.
    p_value = float(stats.chi2.sf(statistic, df=1))

    return HWETestResult(
        statistic=statistic,
        p_value=p_value,
        degrees_of_freedom=1,
        q_hat=q_hat,
        observed=(n_wt, n_het, n_hom),
        expected=expected,
        n_total=n_total,
        is_degenerate=False,
    )
