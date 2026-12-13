"""Tests for the percentile bootstrap over source allele counts.

The property these tests defend: a reported confidence interval reflects how
well the *published allele frequency* is established, not how many synthetic
patients we chose to draw. An interval built from simulation noise would narrow
towards zero as we drew more patients, while saying nothing about whether the
underlying frequency rests on 184 individuals or 30,000 chromosomes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mypgx.config import Config, rng
from mypgx.simulation.bootstrap import (
    CI_METHOD_BOOTSTRAP,
    CI_METHOD_UNINFORMATIVE,
    bootstrap_all_loci,
    bootstrap_allele_frequency,
    bootstrap_ci,
    bootstrap_cohort_risk,
    bootstrap_risk_probability,
    percentile_bounds,
)
from mypgx.simulation.monte_carlo import LOCUS_COLUMNS

N_BOOT = 1000
CI_LEVEL = 0.95


# ---------------------------------------------------------------------------
# percentile_bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("level", "expected"),
    [(0.95, (2.5, 97.5)), (0.90, (5.0, 95.0)), (0.99, (0.5, 99.5))],
)
def test_percentile_bounds(level: float, expected: tuple[float, float]) -> None:
    """A two-sided interval splits the remaining mass evenly between tails."""
    assert percentile_bounds(level) == pytest.approx(expected)


@pytest.mark.parametrize("level", [0.0, 1.0, -0.1, 1.5])
def test_invalid_confidence_level_raises(level: float) -> None:
    """A confidence level outside (0, 1) is meaningless."""
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        percentile_bounds(level)


# ---------------------------------------------------------------------------
# bootstrap_allele_frequency
# ---------------------------------------------------------------------------


def test_interval_contains_the_point_estimate() -> None:
    """The reported interval must bracket the estimate it describes."""
    point, low, high = bootstrap_allele_frequency(0.31, 620, N_BOOT, CI_LEVEL, rng(42))
    assert point == pytest.approx(0.31)
    assert low <= point <= high


def test_point_estimate_is_the_published_frequency_not_the_bootstrap_mean() -> None:
    """The estimate must not drift with the number of replicates."""
    for n_boot in (100, 1000, 5000):
        point, _, _ = bootstrap_allele_frequency(0.31, 620, n_boot, CI_LEVEL, rng(42))
        assert point == 0.31


def test_interval_narrows_as_the_source_sample_grows() -> None:
    """This is the whole point: precision comes from the source, not from us.

    A frequency measured in 184 Malaysian Indians is genuinely less certain than
    one measured in 30,000 gnomAD chromosomes, and the interval must say so.
    """
    widths = []
    for sample_size in (100, 620, 5_000, 60_000):
        _, low, high = bootstrap_allele_frequency(
            0.31, sample_size, N_BOOT, CI_LEVEL, rng(42)
        )
        widths.append(high - low)
    assert widths == sorted(widths, reverse=True), widths
    # Quadrupling the sample should roughly halve the width.
    assert widths[0] > widths[-1] * 5


def test_interval_width_tracks_the_binomial_standard_error() -> None:
    """The percentile interval should match the analytic normal approximation.

    At these sample sizes the binomial is well approximated by a normal, so a
    95% interval should span about 3.92 standard errors. A gross mismatch would
    mean the resampling is not binomial at all.
    """
    freq, size = 0.31, 5_000
    _, low, high = bootstrap_allele_frequency(freq, size, 20_000, CI_LEVEL, rng(42))
    standard_error = np.sqrt(freq * (1 - freq) / size)
    assert (high - low) == pytest.approx(3.92 * standard_error, rel=0.1)


def test_degenerate_zero_frequency_gives_a_collapsed_interval() -> None:
    """Every binomial draw from p = 0 is zero, so the interval collapses.

    That is the honest bootstrap answer, and it must be read as "no carriers
    were observed in this sample", not "the frequency is known to be zero".
    """
    point, low, high = bootstrap_allele_frequency(0.0, 620, N_BOOT, CI_LEVEL, rng(42))
    assert (point, low, high) == (0.0, 0.0, 0.0)


def test_degenerate_unit_frequency_is_symmetric() -> None:
    """The same collapse happens at p = 1."""
    assert bootstrap_allele_frequency(1.0, 620, N_BOOT, CI_LEVEL, rng(42)) == (
        1.0,
        1.0,
        1.0,
    )


def test_missing_sample_size_gives_an_uninformative_interval() -> None:
    """With no recorded sample size, precision is unknown and is said to be.

    Inventing a plausible-looking narrow interval here would be the same class
    of error as inventing a frequency.
    """
    point, low, high = bootstrap_allele_frequency(0.31, None, N_BOOT, CI_LEVEL, rng(42))
    assert point == pytest.approx(0.31)
    assert (low, high) == (0.0, 1.0)


def test_bootstrap_is_deterministic_under_a_fixed_seed() -> None:
    """Reported intervals must be reproducible from the seed."""
    first = bootstrap_allele_frequency(0.31, 620, N_BOOT, CI_LEVEL, rng(42))
    second = bootstrap_allele_frequency(0.31, 620, N_BOOT, CI_LEVEL, rng(42))
    assert first == second


@pytest.mark.parametrize("freq", [-0.01, 1.01])
def test_invalid_frequency_raises(freq: float) -> None:
    """A frequency outside the unit interval is rejected."""
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        bootstrap_allele_frequency(freq, 620, N_BOOT, CI_LEVEL, rng(42))


@pytest.mark.parametrize("n_boot", [0, -5])
def test_invalid_replicate_count_raises(n_boot: int) -> None:
    """Zero replicates would silently produce an empty percentile."""
    with pytest.raises(ValueError, match="n_boot must be positive"):
        bootstrap_allele_frequency(0.31, 620, n_boot, CI_LEVEL, rng(42))


def test_non_positive_sample_size_raises() -> None:
    """A sample size of zero makes the binomial undefined."""
    with pytest.raises(ValueError, match="sample_size_2n must be positive"):
        bootstrap_allele_frequency(0.31, 0, N_BOOT, CI_LEVEL, rng(42))


# ---------------------------------------------------------------------------
# bootstrap_risk_probability
# ---------------------------------------------------------------------------


def test_risk_interval_contains_the_risk_point_estimate() -> None:
    """The interval is on the quantity actually reported."""
    point, low, high = bootstrap_risk_probability(
        0.082, 620, "dominant_carrier", N_BOOT, CI_LEVEL, rng(42)
    )
    assert low <= point <= high


def test_risk_interval_is_wider_than_the_frequency_interval_for_carriers() -> None:
    """The carrier transform 1-(1-q)^2 amplifies uncertainty at small q.

    At q = 0.08 the derivative of the transform is about 1.84, so the risk
    interval must be wider than the frequency interval it came from.
    """
    _, freq_low, freq_high = bootstrap_allele_frequency(
        0.082, 620, N_BOOT, CI_LEVEL, rng(42)
    )
    _, risk_low, risk_high = bootstrap_risk_probability(
        0.082, 620, "dominant_carrier", N_BOOT, CI_LEVEL, rng(42)
    )
    assert (risk_high - risk_low) > (freq_high - freq_low)


def test_risk_interval_respects_the_configured_model() -> None:
    """A recessive locus has a much lower, tighter interval than a carrier one."""
    _, _, rec_high = bootstrap_risk_probability(
        0.08, 620, "recessive", N_BOOT, CI_LEVEL, rng(42)
    )
    _, dom_low, _ = bootstrap_risk_probability(
        0.08, 620, "dominant_carrier", N_BOOT, CI_LEVEL, rng(42)
    )
    assert rec_high < dom_low


def test_risk_interval_with_no_sample_size_is_uninformative() -> None:
    """Same policy as the frequency bootstrap."""
    point, low, high = bootstrap_risk_probability(
        0.082, None, "dominant_carrier", N_BOOT, CI_LEVEL, rng(42)
    )
    assert (low, high) == (0.0, 1.0)
    assert 0.0 <= point <= 1.0


def test_risk_interval_bounds_stay_probabilities() -> None:
    """No transform may push an endpoint outside [0, 1]."""
    for q in (0.0, 0.001, 0.5, 0.999, 1.0):
        for model in ("recessive", "dominant_carrier", "additive_intermediate"):
            point, low, high = bootstrap_risk_probability(
                q, 500, model, 200, CI_LEVEL, rng(42)
            )
            assert 0.0 <= low <= point <= high <= 1.0


# ---------------------------------------------------------------------------
# bootstrap_ci (generic)
# ---------------------------------------------------------------------------


def test_generic_bootstrap_recovers_a_known_mean() -> None:
    """A normal sample's mean interval should bracket the true mean."""
    data = np.random.default_rng(42).normal(loc=5.0, scale=1.0, size=500)
    point, low, high = bootstrap_ci(
        lambda sample: float(np.mean(sample)), data, 500, CI_LEVEL, rng(42)
    )
    assert point == pytest.approx(float(np.mean(data)))
    assert low < 5.0 < high


def test_generic_bootstrap_rejects_an_empty_sample() -> None:
    """There is nothing to resample."""
    with pytest.raises(ValueError, match="empty sample"):
        bootstrap_ci(lambda s: float(np.mean(s)), np.array([]), 10, CI_LEVEL, rng(42))


def test_generic_bootstrap_on_a_constant_sample_collapses() -> None:
    """Every resample of a constant sample is identical."""
    data = np.full(50, 3.0)
    point, low, high = bootstrap_ci(
        lambda s: float(np.mean(s)), data, 100, CI_LEVEL, rng(42)
    )
    assert (point, low, high) == (3.0, 3.0, 3.0)


# ---------------------------------------------------------------------------
# bootstrap_cohort_risk and bootstrap_all_loci
# ---------------------------------------------------------------------------


def _loci_frame() -> pd.DataFrame:
    """Two loci across two cohorts, with different source sample sizes."""
    rows = [
        {
            "locus": "CYP2C19", "gene": "CYP2C19", "population": "malay",
            "alleles": "*2|*3", "n_alleles": 2, "q_lof": 0.372,
            "risk_model": "additive_intermediate", "any_imputed_input": True,
            "n_source_2n": 1718,
        },
        {
            "locus": "CYP2C19", "gene": "CYP2C19", "population": "european",
            "alleles": "*2|*3", "n_alleles": 2, "q_lof": 0.1521,
            "risk_model": "additive_intermediate", "any_imputed_input": True,
            "n_source_2n": 5868,
        },
        {
            "locus": "HLA-B*15:02", "gene": "HLA-B", "population": "malay",
            "alleles": "HLA-B*15:02", "n_alleles": 1, "q_lof": 0.082,
            "risk_model": "dominant_carrier", "any_imputed_input": False,
            "n_source_2n": 620,
        },
    ]
    frame = pd.DataFrame(rows, columns=list(LOCUS_COLUMNS))
    return frame.astype({"n_source_2n": "Int64", "any_imputed_input": "boolean"})


def test_cohort_risk_reports_one_row_per_locus(cfg: Config) -> None:
    """Filtered to one gene and cohort, with the interval metadata attached."""
    frame = bootstrap_cohort_risk(_loci_frame(), "malay", "CYP2C19", cfg, rng(42))
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["locus"] == "CYP2C19"
    assert row["ci_method"] == CI_METHOD_BOOTSTRAP
    assert row["ci_low"] <= row["risk_prob"] <= row["ci_high"]
    assert row["ci_level"] == pytest.approx(cfg.get("simulation.ci_level"))


def test_cohort_risk_is_empty_for_an_absent_gene(cfg: Config) -> None:
    """An unmatched filter yields no rows rather than raising."""
    assert bootstrap_cohort_risk(_loci_frame(), "malay", "TPMT", cfg, rng(42)).empty


def test_all_loci_covers_every_locus_cohort_combination(cfg: Config) -> None:
    """Every (locus, cohort) present in the input gets an interval."""
    frame = bootstrap_all_loci(_loci_frame(), cfg, rng(42))
    assert len(frame) == 3
    assert set(zip(frame["locus"], frame["cohort"], strict=True)) == {
        ("CYP2C19", "malay"),
        ("CYP2C19", "european"),
        ("HLA-B*15:02", "malay"),
    }


def test_all_loci_ordering_invariant_holds(cfg: Config) -> None:
    """ci_low <= risk_prob <= ci_high for every row, without exception."""
    frame = bootstrap_all_loci(_loci_frame(), cfg, rng(42))
    assert (frame["ci_low"] <= frame["risk_prob"]).all()
    assert (frame["risk_prob"] <= frame["ci_high"]).all()


def test_all_loci_is_deterministic(cfg: Config) -> None:
    """Intervals are reproducible from the seed, in a fixed locus order."""
    first = bootstrap_all_loci(_loci_frame(), cfg, rng(42))
    second = bootstrap_all_loci(_loci_frame(), cfg, rng(42))
    pd.testing.assert_frame_equal(first, second)


def test_missing_sample_size_is_labelled_in_the_output(cfg: Config) -> None:
    """A row with no source sample size names its interval method."""
    frame = _loci_frame()
    frame.loc[frame["locus"] == "CYP2C19", "n_source_2n"] = pd.NA
    result = bootstrap_cohort_risk(frame, "malay", "CYP2C19", cfg, rng(42))
    assert result.iloc[0]["ci_method"] == CI_METHOD_UNINFORMATIVE
    assert result.iloc[0]["ci_low"] == 0.0
    assert result.iloc[0]["ci_high"] == 1.0


def test_imputation_flag_is_carried_into_the_interval_table(cfg: Config) -> None:
    """A proxy-derived estimate stays identifiable after the bootstrap.

    The bootstrap propagates the *proxy's* sampling uncertainty, which is not
    the same as the uncertainty of using a proxy at all -- that extra
    uncertainty is not quantified, so the flag is how a reader is told.
    """
    frame = bootstrap_all_loci(_loci_frame(), cfg, rng(42))
    hla = frame.loc[frame["locus"] == "HLA-B*15:02"].iloc[0]
    cyp = frame.loc[frame["locus"] == "CYP2C19"].iloc[0]
    assert bool(hla["any_imputed_input"]) is False
    assert bool(cyp["any_imputed_input"]) is True


def test_configured_replicate_count_and_level_are_used(cfg: Config) -> None:
    """n_bootstrap and ci_level come from config, not from constants here."""
    assert int(cfg.get("simulation.n_bootstrap")) == 1000
    assert float(cfg.get("simulation.ci_level")) == 0.95
    frame = bootstrap_all_loci(_loci_frame(), cfg, rng(42))
    assert (frame["ci_level"] == 0.95).all()


# ---------------------------------------------------------------------------
# Phase 9: the remaining validation branches
# ---------------------------------------------------------------------------


def test_generic_bootstrap_rejects_a_non_positive_replicate_count(
    seeded_rng: np.random.Generator,
) -> None:
    """Zero replicates is not a bootstrap, and the error says so."""
    with pytest.raises(ValueError, match=r"n_boot must be positive"):
        bootstrap_ci(
            np.mean, np.array([1.0, 2.0, 3.0]), n_boot=0, ci_level=0.95, rng=seeded_rng
        )


def test_frequency_bootstrap_rejects_a_non_positive_replicate_count(
    seeded_rng: np.random.Generator,
) -> None:
    """Same guard on the frequency path, which has its own argument checks."""
    with pytest.raises(ValueError, match=r"n_boot must be positive"):
        bootstrap_allele_frequency(
            0.2, sample_size_2n=1000, n_boot=0, ci_level=0.95, rng=seeded_rng
        )
