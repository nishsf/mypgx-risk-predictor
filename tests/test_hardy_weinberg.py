"""Tests for Hardy-Weinberg genotype proportions and the genetic risk models.

Every statistical formula here has at least one hand-computed expected value.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from mypgx.constants import RiskModel
from mypgx.simulation.hardy_weinberg import (
    combined_lof_frequency,
    hwe_chisq_test,
    hwe_genotype_frequencies,
    risk_probability,
)

# ---------------------------------------------------------------------------
# hwe_genotype_frequencies
# ---------------------------------------------------------------------------


def test_hand_computed_genotype_frequencies() -> None:
    """q = 0.3 gives (0.49, 0.42, 0.09), computed by hand.

    p = 0.7, so p^2 = 0.49, 2pq = 2 * 0.7 * 0.3 = 0.42, q^2 = 0.09.
    """
    p_sq, two_pq, q_sq = hwe_genotype_frequencies(0.3)
    assert p_sq == pytest.approx(0.49, abs=1e-12)
    assert two_pq == pytest.approx(0.42, abs=1e-12)
    assert q_sq == pytest.approx(0.09, abs=1e-12)


@pytest.mark.parametrize(
    ("q", "expected"),
    [
        (0.1, (0.81, 0.18, 0.01)),
        (0.5, (0.25, 0.50, 0.25)),
        (0.2, (0.64, 0.32, 0.04)),
        (0.9, (0.01, 0.18, 0.81)),
    ],
)
def test_more_hand_computed_values(q: float, expected: tuple[float, float, float]) -> None:
    """Additional hand-computed cases across the frequency range."""
    assert hwe_genotype_frequencies(q) == pytest.approx(expected, abs=1e-12)


def test_genotype_frequencies_sum_to_one_over_1000_random_q() -> None:
    """The three proportions partition the population for any q."""
    generator = np.random.default_rng(42)
    for q in generator.random(1000):
        total = math.fsum(hwe_genotype_frequencies(float(q)))
        assert total == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    ("q", "expected"),
    [(0.0, (1.0, 0.0, 0.0)), (1.0, (0.0, 0.0, 1.0))],
)
def test_boundary_frequencies(q: float, expected: tuple[float, float, float]) -> None:
    """A monomorphic locus puts everyone in one genotype."""
    assert hwe_genotype_frequencies(q) == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("q", [-0.001, -1.0, 1.001, 2.0, 100.0])
def test_frequency_outside_unit_interval_raises(q: float) -> None:
    """A frequency above 1 usually means a percentage was not divided by 100."""
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        hwe_genotype_frequencies(q)


@pytest.mark.parametrize("q", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_frequency_raises(q: float) -> None:
    """A null frequency reaching this function is a bug upstream, not a zero."""
    with pytest.raises(ValueError, match="finite"):
        hwe_genotype_frequencies(q)


# ---------------------------------------------------------------------------
# combined_lof_frequency
# ---------------------------------------------------------------------------


def test_combined_lof_sums_mutually_exclusive_alleles() -> None:
    """Star alleles are mutually exclusive on a haplotype, so they add."""
    assert combined_lof_frequency({"*2": 0.31, "*3": 0.062}) == pytest.approx(0.372)


def test_combined_lof_of_nothing_is_zero() -> None:
    """A locus with no recorded risk alleles carries no risk, not an error."""
    assert combined_lof_frequency({}) == 0.0


def test_combined_lof_is_order_independent() -> None:
    """Summation order must not change the result."""
    assert combined_lof_frequency({"*2": 0.31, "*3": 0.062}) == combined_lof_frequency(
        {"*3": 0.062, "*2": 0.31}
    )


def test_combined_lof_rejects_a_sum_above_one() -> None:
    """A sum above 1 means an allele was double-counted.

    This guard caught a real bug: gnomAD called the VKORC1 promoter variant
    "-1639G>A" while CPIC called it "-1639A", so both rows survived
    de-duplication and q_LoF came out at 1.78.
    """
    with pytest.raises(ValueError, match="double-counted"):
        combined_lof_frequency({"-1639A": 0.89, "-1639G>A": 0.891})


def test_combined_lof_rejects_an_invalid_component() -> None:
    """Each component is validated individually, and the message names it."""
    with pytest.raises(ValueError, match=r"frequency of \*2"):
        combined_lof_frequency({"*2": 1.5})


def test_combined_lof_clamps_floating_point_overshoot() -> None:
    """Frequencies summing to 1 within tolerance clamp to exactly 1."""
    assert combined_lof_frequency({"a": 0.5, "b": 0.5}) == 1.0


# ---------------------------------------------------------------------------
# risk_probability
# ---------------------------------------------------------------------------


def test_dominant_carrier_hand_computed() -> None:
    """The acceptance example: q = 0.1 under dominant_carrier gives 0.19.

    2pq + q^2 = 2(0.9)(0.1) + 0.01 = 0.18 + 0.01 = 0.19.

    Note 0.19 has no exact binary representation, so "exactly" is checked to
    within floating-point representation error rather than with ``==``.
    """
    assert risk_probability(0.1, "dominant_carrier") == pytest.approx(0.19, abs=1e-15)


def test_dominant_carrier_equals_one_minus_p_squared() -> None:
    """2pq + q^2 is algebraically 1 - (1-q)^2; both forms must agree."""
    for q in np.random.default_rng(7).random(200):
        direct = risk_probability(float(q), "dominant_carrier")
        complement = 1.0 - (1.0 - float(q)) ** 2
        assert direct == pytest.approx(complement, abs=1e-12)


def test_recessive_hand_computed() -> None:
    """Only homozygotes: q = 0.3 gives 0.09."""
    assert risk_probability(0.3, "recessive") == pytest.approx(0.09, abs=1e-12)


def test_additive_intermediate_hand_computed() -> None:
    """q = 0.3, w = 0.25: 0.09 + 0.25 * 0.42 = 0.195."""
    assert risk_probability(0.3, "additive_intermediate", 0.25) == pytest.approx(
        0.195, abs=1e-12
    )


def test_additive_intermediate_at_half_weight_equals_the_allele_frequency() -> None:
    """At w = 0.5 the additive risk collapses to q exactly.

    q^2 + 0.5 * 2pq = q^2 + pq = q(q + p) = q. This is not a coincidence: with
    heterozygotes weighted a half, the risk probability *is* the expected
    fraction of no-function alleles carried, which is the allele-dosage reading
    of the model. It is a useful sanity check on the configured default.
    """
    for q in np.random.default_rng(11).random(200):
        assert risk_probability(float(q), "additive_intermediate", 0.5) == pytest.approx(
            float(q), abs=1e-12
        )


def test_dominant_carrier_exceeds_recessive_for_rare_alleles() -> None:
    """Using the wrong model for HLA would understate risk by about 20-fold.

    At the HLA-B*15:02 frequencies seen in Southeast Asia, carrier prevalence is
    roughly 2/q times the homozygote frequency. This is why the risk model is
    configured per gene rather than defaulted.
    """
    q = 0.05
    carrier = risk_probability(q, "dominant_carrier")
    homozygous = risk_probability(q, "recessive")
    assert carrier > homozygous
    assert carrier / homozygous == pytest.approx(39.0, rel=1e-9)


@pytest.mark.parametrize("model", [m.value for m in RiskModel])
def test_every_configured_model_is_a_probability(model: str) -> None:
    """All three models return a value in [0, 1] across the frequency range."""
    for q in np.linspace(0.0, 1.0, 51):
        value = risk_probability(float(q), model)
        assert 0.0 <= value <= 1.0


@pytest.mark.parametrize("model", [m.value for m in RiskModel])
def test_models_are_monotone_in_q(model: str) -> None:
    """Risk cannot fall as the risk allele becomes commoner.

    The bootstrap relies on this: it maps resampled frequencies through the
    model and takes percentiles, which is only interval-preserving for a
    monotone transform.
    """
    values = [risk_probability(float(q), model) for q in np.linspace(0.0, 1.0, 101)]
    pairs = itertools.pairwise(values)
    assert all(later >= earlier - 1e-15 for earlier, later in pairs)


def test_unknown_risk_model_raises_and_lists_the_options() -> None:
    """Defaulting to the wrong genetic model would silently understate HLA risk."""
    with pytest.raises(ValueError, match="Unknown risk_model"):
        risk_probability(0.1, "codominant")


@pytest.mark.parametrize("weight", [-0.1, 1.1])
def test_invalid_intermediate_weight_raises(weight: float) -> None:
    """The heterozygote weight is a probability."""
    with pytest.raises(ValueError, match="intermediate_weight"):
        risk_probability(0.1, "additive_intermediate", weight)


# ---------------------------------------------------------------------------
# hwe_chisq_test
# ---------------------------------------------------------------------------


def test_chisq_on_counts_consistent_with_equilibrium() -> None:
    """Counts generated at exactly HWE proportions give a statistic near zero."""
    result = hwe_chisq_test((490, 420, 90))
    assert result.q_hat == pytest.approx(0.3, abs=1e-12)
    assert result.statistic == pytest.approx(0.0, abs=1e-9)
    assert result.p_value == pytest.approx(1.0, abs=1e-9)
    assert result.degrees_of_freedom == 1
    assert result.n_total == 1000
    assert result.in_equilibrium()


def test_chisq_detects_a_violation() -> None:
    """A heterozygote deficit is detected and reported, not suppressed.

    (250, 0, 250) has q_hat = 0.5 and so expects (250, 500, 250); observing no
    heterozygotes at all is the signature of two merged sub-populations, which
    is exactly the population-structure failure HWE assumes away.
    """
    result = hwe_chisq_test((250, 0, 250))
    assert result.q_hat == pytest.approx(0.5)
    assert result.expected == pytest.approx((125.0, 250.0, 125.0))
    assert result.statistic > 100.0
    assert result.p_value < 1e-10
    assert not result.in_equilibrium()


def test_chisq_expected_counts_sum_to_the_total() -> None:
    """Expected counts must redistribute the sample, not change its size."""
    result = hwe_chisq_test((310, 160, 30))
    assert math.fsum(result.expected) == pytest.approx(result.n_total, abs=1e-9)


def test_chisq_q_hat_matches_the_allele_counting_formula() -> None:
    """q_hat = (2 * n_hom + n_het) / 2N, computed by hand."""
    result = hwe_chisq_test((80, 15, 5))
    # (2*5 + 15) / (2*100) = 25/200 = 0.125
    assert result.q_hat == pytest.approx(0.125, abs=1e-12)


def test_chisq_on_a_monomorphic_sample_is_flagged_degenerate() -> None:
    """With no variant alleles an expected count is zero and the test is undefined.

    Reporting a p-value of 1.0 as though equilibrium had been demonstrated would
    be misleading, so the result carries an explicit degeneracy flag.
    """
    result = hwe_chisq_test((100, 0, 0))
    assert result.is_degenerate
    assert result.q_hat == 0.0
    assert result.statistic == 0.0


def test_chisq_rejects_negative_counts() -> None:
    """Genotype counts cannot be negative."""
    with pytest.raises(ValueError, match="non-negative"):
        hwe_chisq_test((-1, 10, 10))


def test_chisq_rejects_an_empty_sample() -> None:
    """Nothing to test when nobody was genotyped."""
    with pytest.raises(ValueError, match="sum to zero"):
        hwe_chisq_test((0, 0, 0))


def test_chisq_observed_counts_are_echoed_unchanged() -> None:
    """The result carries the input so a report can show observed vs expected."""
    result = hwe_chisq_test((490, 420, 90))
    assert result.observed == (490, 420, 90)


def test_in_equilibrium_respects_alpha() -> None:
    """A borderline result flips with the significance threshold."""
    result = hwe_chisq_test((530, 340, 130))
    assert result.in_equilibrium(alpha=1e-9)
    assert not result.in_equilibrium(alpha=0.5)


# ---------------------------------------------------------------------------
# Phase 9: the degenerate branch of the equilibrium verdict
# ---------------------------------------------------------------------------


def test_a_degenerate_sample_is_never_declared_out_of_equilibrium() -> None:
    """A monomorphic sample carries no information either way.

    With every individual the same genotype the chi-square statistic is
    undefined, so `in_equilibrium` returns True at any alpha. That is the
    conservative answer - failing to reject is not evidence of equilibrium - and
    `is_degenerate` is how a caller is told not to read anything into it.
    """
    result = hwe_chisq_test((100, 0, 0))
    assert result.is_degenerate
    assert result.in_equilibrium(alpha=0.05)
    assert result.in_equilibrium(alpha=0.5)
