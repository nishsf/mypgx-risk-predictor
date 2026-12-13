"""Tests for Phase 6: the National Screening Priority Index.

The index multiplies a measured frequency by a curated judgement by a published
prevalence, so most of these tests are about keeping those three provenances
distinguishable: that the arithmetic is exactly what the formula says, that a
missing input produces a *refusal* rather than a guess, and that the ranking
survives the one input nobody can measure.
"""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mypgx.config import Config, ConfigError, load_config
from mypgx.etl.build_warehouse import read_table
from mypgx.policy.priority_index import (
    MISSING_PREVALENCE_COLUMNS,
    PRIORITY_COLUMNS,
    PriorityRow,
    build,
    compute_priority_index,
    missing_prevalence_frame,
    national_prevalence,
    priority_index_value,
    rank_priorities,
    resolve_population_shares,
    sensitivity_analysis,
    weighted_national_risk,
)
from mypgx.viz.charts import SYNTHETIC_BANNER, data_mode_note, priority_bar_chart, write_figure

# ---------------------------------------------------------------------------
# The formula
# ---------------------------------------------------------------------------


def test_acceptance_case_yields_exactly_zero_point_one() -> None:
    """ACCEPTANCE: P_MY=0.2, W_sev=5.0, Prev_MY=0.1 gives a raw index of 0.1."""
    assert priority_index_value(0.2, 5.0, 0.1) == pytest.approx(0.1, abs=1e-12)


@pytest.mark.parametrize(
    ("p_my", "weight", "prevalence", "expected"),
    [
        (0.2, 5.0, 0.1, 0.1),
        (0.0, 5.0, 0.1, 0.0),
        (0.2, 0.0, 0.1, 0.0),
        (0.2, 5.0, 0.0, 0.0),
        (1.0, 5.0, 1.0, 5.0),
        (0.5, 2.0, 0.25, 0.25),
    ],
)
def test_index_is_the_plain_product(
    p_my: float, weight: float, prevalence: float, expected: float
) -> None:
    """Hand-computed products, including each way of reaching zero."""
    assert priority_index_value(p_my, weight, prevalence) == pytest.approx(expected)


def test_a_zero_in_any_factor_zeroes_the_index() -> None:
    """A pair nobody is prescribed, or a harmless one, scores zero, not null."""
    assert priority_index_value(0.9, 5.0, 0.0) == 0.0
    assert priority_index_value(0.0, 5.0, 0.9) == 0.0


def test_missing_prevalence_propagates_as_nan_not_zero() -> None:
    """Unknown prevalence must not look like 'nobody has this disease'."""
    assert np.isnan(priority_index_value(0.2, 5.0, float("nan")))


@pytest.mark.parametrize(
    ("p_my", "prevalence"),
    [(1.5, 0.1), (-0.1, 0.1), (0.2, 12.5), (0.2, -0.01)],
)
def test_index_rejects_a_percentage_mistaken_for_a_proportion(
    p_my: float, prevalence: float
) -> None:
    """A prevalence of 12.5 means 1250%; the guard names the fix."""
    with pytest.raises(ValueError, match=r"proportions, not"):
        priority_index_value(p_my, 5.0, prevalence)


def test_index_rejects_a_negative_severity_weight() -> None:
    """Severity is a positive ordinal scale; a negative weight inverts the harm."""
    with pytest.raises(ValueError, match=r"negative"):
        priority_index_value(0.2, -1.0, 0.1)


def test_priority_row_is_constructible_with_its_documented_fields() -> None:
    """The published dataclass carries every column the spec names."""
    row = PriorityRow(
        gene="HLA-B",
        drug="carbamazepine",
        indication="epilepsy and neuropathic pain",
        p_my=0.14,
        p_my_ci=(0.1, 0.18),
        severity_weight=5.0,
        severity_category="sjs_ten",
        prevalence=0.008,
        prevalence_source="SYNTHETIC_SAMPLE",
        priority_index=0.0056,
        priority_index_ci=(0.004, 0.0072),
        priority_score_0_100=100.0,
        estimated_affected_patients=float("nan"),
        estimated_affected_ci=(float("nan"), float("nan")),
        any_imputed_input=True,
    )
    assert row.priority_index == pytest.approx(
        priority_index_value(row.p_my, row.severity_weight, row.prevalence), rel=1e-3
    )
    assert row.p_my_ci[0] <= row.p_my <= row.p_my_ci[1]


# ---------------------------------------------------------------------------
# Population shares: the refusal
# ---------------------------------------------------------------------------


def test_null_config_shares_with_no_table_is_refused(cfg: Config) -> None:
    """The shipped config has null shares, and that must stop a national figure."""
    with pytest.raises(ConfigError, match=r"population share"):
        resolve_population_shares(cfg, None)


def test_the_refusal_names_the_config_key_and_the_dosm_source(cfg: Config) -> None:
    """An error a reader cannot act on is only half a guard."""
    with pytest.raises(ConfigError) as caught:
        resolve_population_shares(cfg, None)
    message = str(caught.value)
    assert "cohorts.population_shares" in message
    assert "open.dosm.gov.my" in message
    assert "Equal shares are NOT assumed" in message


def test_equal_shares_are_never_assumed(cfg: Config) -> None:
    """No code path returns thirds when the real distribution is 58/23/7."""
    with pytest.raises(ConfigError):
        resolve_population_shares(cfg, pd.DataFrame(columns=["population", "share"]))


def test_configured_shares_are_preferred_and_renormalised(cfg: Config) -> None:
    """Config wins over the warehouse, and shares are scaled to sum to one."""
    raw = copy.deepcopy(cfg.raw)
    raw["cohorts"]["population_shares"] = {"malay": 58.0, "chinese": 23.0, "indian": 7.0}
    shares, source = resolve_population_shares(dataclasses.replace(cfg, raw=raw), None)
    assert source == "config"
    assert sum(shares.values()) == pytest.approx(1.0)
    assert shares["malay"] == pytest.approx(58.0 / 88.0)


def test_warehouse_shares_are_used_when_config_is_null(cfg: Config) -> None:
    """The sample warehouse supplies synthetic shares; provenance records that."""
    shares, source = resolve_population_shares(cfg, read_table(cfg, "population_shares"))
    assert source.startswith("warehouse:")
    assert sum(shares.values()) == pytest.approx(1.0)
    assert shares["malay"] > shares["chinese"] > shares["indian"]


def test_a_partial_share_table_is_refused(cfg: Config) -> None:
    """Two of three cohorts is not a national denominator."""
    partial = pd.DataFrame(
        {"population": ["malay", "chinese"], "share": [0.6, 0.3], "source": ["X", "X"]}
    )
    with pytest.raises(ConfigError, match=r"indian"):
        resolve_population_shares(cfg, partial)


# ---------------------------------------------------------------------------
# Weighted national risk
# ---------------------------------------------------------------------------


def _cohort_frame(
    values: dict[str, float], low: dict[str, float], high: dict[str, float]
) -> pd.DataFrame:
    """Build a one-pair, three-cohort risk frame."""
    cohorts = sorted(values)
    return pd.DataFrame(
        {
            "gene": ["G"] * len(cohorts),
            "allele_class": ["a"] * len(cohorts),
            "drug": ["d"] * len(cohorts),
            "indication": ["i"] * len(cohorts),
            "cohort": cohorts,
            "risk_prob": [values[c] for c in cohorts],
            "ci_low": [low[c] for c in cohorts],
            "ci_high": [high[c] for c in cohorts],
            "any_imputed_input": [False] * len(cohorts),
        }
    )


def test_weighted_risk_is_the_hand_computed_weighted_mean() -> None:
    """0.5*0.2 + 0.3*0.4 + 0.2*0.1 = 0.24, by hand."""
    frame = _cohort_frame(
        {"malay": 0.2, "chinese": 0.4, "indian": 0.1},
        {"malay": 0.1, "chinese": 0.3, "indian": 0.05},
        {"malay": 0.3, "chinese": 0.5, "indian": 0.15},
    )
    result = weighted_national_risk(frame, {"malay": 0.5, "chinese": 0.3, "indian": 0.2})
    assert len(result) == 1
    assert float(result["p_my"].iloc[0]) == pytest.approx(0.24)
    assert float(result["p_my_ci_low"].iloc[0]) == pytest.approx(0.5 * 0.1 + 0.3 * 0.3 + 0.2 * 0.05)
    assert float(result["p_my_ci_high"].iloc[0]) == pytest.approx(0.5 * 0.3 + 0.3 * 0.5 + 0.2 * 0.15)


def test_weighted_risk_lies_within_the_cohort_range() -> None:
    """A weighted mean cannot fall outside the values it averages."""
    values = {"malay": 0.2, "chinese": 0.4, "indian": 0.1}
    frame = _cohort_frame(values, values, values)
    result = weighted_national_risk(frame, {"malay": 0.58, "chinese": 0.23, "indian": 0.07})
    national = float(result["p_my"].iloc[0])
    assert min(values.values()) <= national <= max(values.values())


def test_weighted_risk_ci_brackets_the_point_estimate() -> None:
    """An interval that does not contain its estimate is a reporting bug."""
    frame = _cohort_frame(
        {"malay": 0.2, "chinese": 0.4, "indian": 0.1},
        {"malay": 0.15, "chinese": 0.35, "indian": 0.05},
        {"malay": 0.25, "chinese": 0.45, "indian": 0.15},
    )
    result = weighted_national_risk(frame, {"malay": 0.5, "chinese": 0.3, "indian": 0.2})
    row = result.iloc[0]
    assert row["p_my_ci_low"] <= row["p_my"] <= row["p_my_ci_high"]


def test_weighted_risk_shares_need_not_be_normalised() -> None:
    """Percentages and proportions give the same answer; the function renormalises."""
    values = {"malay": 0.2, "chinese": 0.4, "indian": 0.1}
    frame = _cohort_frame(values, values, values)
    as_fractions = weighted_national_risk(frame, {"malay": 0.5, "chinese": 0.3, "indian": 0.2})
    as_percentages = weighted_national_risk(frame, {"malay": 50.0, "chinese": 30.0, "indian": 20.0})
    assert float(as_fractions["p_my"].iloc[0]) == pytest.approx(
        float(as_percentages["p_my"].iloc[0])
    )


def test_weighted_risk_refuses_empty_shares() -> None:
    """ACCEPTANCE: null shares raise rather than defaulting to equal weights."""
    values = {"malay": 0.2}
    with pytest.raises(ConfigError, match=r"no population shares"):
        weighted_national_risk(_cohort_frame(values, values, values), {})


def test_weighted_risk_refuses_a_null_share() -> None:
    """A null in the mapping is the config's own 'not yet sourced' marker."""
    values = {"malay": 0.2, "chinese": 0.4, "indian": 0.1}
    frame = _cohort_frame(values, values, values)
    with pytest.raises(ConfigError, match=r"are null"):
        weighted_national_risk(frame, {"malay": 0.5, "chinese": None, "indian": 0.2})  # type: ignore[dict-item]


def test_weighted_risk_refuses_an_unweighted_cohort() -> None:
    """Silently dropping a cohort would remove its people from the denominator."""
    values = {"malay": 0.2, "chinese": 0.4, "indian": 0.1}
    frame = _cohort_frame(values, values, values)
    with pytest.raises(ConfigError, match=r"No population share for cohort"):
        weighted_national_risk(frame, {"malay": 0.6, "chinese": 0.4})


def test_weighted_risk_propagates_the_imputation_flag() -> None:
    """One imputed cohort makes the national figure partly imputed."""
    values = {"malay": 0.2, "chinese": 0.4, "indian": 0.1}
    frame = _cohort_frame(values, values, values)
    frame.loc[frame["cohort"] == "chinese", "any_imputed_input"] = True
    result = weighted_national_risk(frame, {"malay": 0.5, "chinese": 0.3, "indian": 0.2})
    assert bool(result["any_imputed_input"].iloc[0]) is True


def test_weighted_risk_on_an_empty_frame_returns_an_empty_frame() -> None:
    """No pairs is not an error; it is an empty result with the right columns."""
    result = weighted_national_risk(pd.DataFrame(), {"malay": 1.0})
    assert result.empty
    assert "p_my" in result.columns


# ---------------------------------------------------------------------------
# Prevalence resolution
# ---------------------------------------------------------------------------


def test_published_national_prevalence_is_preferred(cfg: Config) -> None:
    """A publisher's standardised national figure beats a reconstruction."""
    prevalence = pd.DataFrame(
        {
            "indication": ["gout"] * 4,
            "population": ["national", "malay", "chinese", "indian"],
            "prevalence": [0.03, 0.01, 0.02, 0.04],
            "source": ["NHMS"] * 4,
            "is_imputed": [False] * 4,
        }
    )
    result = national_prevalence(prevalence, {"malay": 0.6, "chinese": 0.3, "indian": 0.1}, cfg)
    assert float(result["prevalence"].iloc[0]) == pytest.approx(0.03)
    assert result["prevalence_basis"].iloc[0] == "published_national"


def test_prevalence_falls_back_to_a_share_weighted_mean(cfg: Config) -> None:
    """Without a national row, the ethnic rows are weighted, and that is recorded."""
    prevalence = pd.DataFrame(
        {
            "indication": ["gout"] * 3,
            "population": ["malay", "chinese", "indian"],
            "prevalence": [0.01, 0.02, 0.04],
            "source": ["NHMS"] * 3,
            "is_imputed": [False] * 3,
        }
    )
    result = national_prevalence(prevalence, {"malay": 0.6, "chinese": 0.3, "indian": 0.1}, cfg)
    assert float(result["prevalence"].iloc[0]) == pytest.approx(
        0.6 * 0.01 + 0.3 * 0.02 + 0.1 * 0.04
    )
    assert result["prevalence_basis"].iloc[0].startswith("share_weighted")


def test_prevalence_always_names_its_source(cfg: Config) -> None:
    """ACCEPTANCE: every scored row names a prevalence_source."""
    prevalence = read_table(cfg, "ncd_prevalence")
    shares, _ = resolve_population_shares(cfg, read_table(cfg, "population_shares"))
    result = national_prevalence(prevalence, shares, cfg)
    assert not result.empty
    assert (result["prevalence_source"].astype(str).str.len() > 0).all()


def test_prevalence_on_an_empty_table_is_empty(cfg: Config) -> None:
    """No prevalence data means nothing can be scored, not that zero is assumed."""
    assert national_prevalence(pd.DataFrame(), {"malay": 1.0}, cfg).empty


# ---------------------------------------------------------------------------
# Fixtures over the committed sample warehouse
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def base_config(project_root: Path) -> Config:
    """Configuration loaded once per module."""
    return load_config(project_root / "config.yaml")


@pytest.fixture(scope="module")
def policy_inputs(base_config: Config) -> dict[str, pd.DataFrame]:
    """Every warehouse table the policy layer reads."""
    names = (
        "risk_gap",
        "ncd_prevalence",
        "population_shares",
        "seed_gene_drug_pairs",
        "severity_weights",
    )
    return {name: read_table(base_config, name) for name in names}


@pytest.fixture(scope="module")
def index(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """The priority index over the committed sample warehouse."""
    shares, _ = resolve_population_shares(base_config, policy_inputs["population_shares"])
    return compute_priority_index(
        policy_inputs["risk_gap"],
        policy_inputs["ncd_prevalence"],
        base_config,
        shares=shares,
        seed_pairs=policy_inputs["seed_gene_drug_pairs"],
        severity=policy_inputs["severity_weights"],
    )


# ---------------------------------------------------------------------------
# The computed index
# ---------------------------------------------------------------------------


def test_index_has_the_published_columns(index: pd.DataFrame) -> None:
    """The table's shape is part of its contract with Phase 7 and 8."""
    assert list(index.columns) == list(PRIORITY_COLUMNS)
    assert not index.empty


def test_every_scored_row_names_its_prevalence_source(index: pd.DataFrame) -> None:
    """ACCEPTANCE: no row carries a prevalence without saying where it came from."""
    assert (index["prevalence_source"].astype(str).str.len() > 0).all()
    assert index["prevalence"].notna().all()
    assert index["priority_index"].notna().all()


def test_index_equals_the_product_of_its_three_factors(index: pd.DataFrame) -> None:
    """Re-derive every published index from its own published factors."""
    expected = (
        index["p_my"].astype(float)
        * index["severity_weight"].astype(float)
        * index["prevalence"].astype(float)
    )
    assert np.allclose(index["priority_index"].astype(float), expected)


def test_index_confidence_interval_brackets_the_estimate(index: pd.DataFrame) -> None:
    """The interval propagates P_MY's bootstrap and must contain the point."""
    assert (index["priority_index_ci_low"] <= index["priority_index"] + 1e-12).all()
    assert (index["priority_index"] <= index["priority_index_ci_high"] + 1e-12).all()


def test_normalised_scores_span_exactly_zero_to_one_hundred(index: pd.DataFrame) -> None:
    """ACCEPTANCE: the top-ranked pair scores 100 and the range is 0-100."""
    scores = index["priority_score_0_100"].astype(float)
    assert scores.max() == pytest.approx(100.0)
    assert scores.min() == pytest.approx(0.0)
    top = index.loc[index["rank"] == 1, "priority_score_0_100"].iloc[0]
    assert float(top) == pytest.approx(100.0)


def test_score_order_matches_raw_index_order(index: pd.DataFrame) -> None:
    """Min-max is monotone, so normalising must not reorder anything."""
    ordered = index.sort_values("priority_index", ascending=False)
    assert ordered["priority_score_0_100"].is_monotonic_decreasing
    assert ordered["rank"].is_monotonic_increasing


def test_ranks_are_dense_and_start_at_one(index: pd.DataFrame) -> None:
    """A rank column with gaps or duplicates cannot be cited in a report."""
    assert sorted(index["rank"]) == list(range(1, len(index) + 1))


def test_estimated_patient_count_is_null_without_a_denominator(
    index: pd.DataFrame,
) -> None:
    """policy.adult_population is null, so the headline count must be NaN.

    This is the number a hospital administrator wants most, which is exactly
    why it is not invented. The column exists, carries NaN, and records the
    null denominator alongside it.
    """
    assert index["estimated_affected_patients"].isna().all()
    assert index["adult_population"].isna().all()


def test_estimated_patient_count_is_computed_when_sourced(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> None:
    """Given a denominator, the count is P_MY x prevalence x adults, by hand."""
    raw = copy.deepcopy(base_config.raw)
    raw["policy"]["adult_population"] = 23_000_000
    shares, _ = resolve_population_shares(base_config, policy_inputs["population_shares"])
    scored = compute_priority_index(
        policy_inputs["risk_gap"],
        policy_inputs["ncd_prevalence"],
        dataclasses.replace(base_config, raw=raw),
        shares=shares,
        seed_pairs=policy_inputs["seed_gene_drug_pairs"],
        severity=policy_inputs["severity_weights"],
    )
    expected = (
        scored["p_my"].astype(float)
        * scored["prevalence"].astype(float)
        * 23_000_000
    )
    assert np.allclose(scored["estimated_affected_patients"].astype(float), expected)
    assert (
        scored["estimated_affected_ci_low"] <= scored["estimated_affected_patients"]
    ).all()


def test_patient_count_interval_brackets_the_estimate(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> None:
    """The count's interval comes from P_MY's, so it must contain the estimate."""
    raw = copy.deepcopy(base_config.raw)
    raw["policy"]["adult_population"] = 23_000_000
    shares, _ = resolve_population_shares(base_config, policy_inputs["population_shares"])
    scored = compute_priority_index(
        policy_inputs["risk_gap"],
        policy_inputs["ncd_prevalence"],
        dataclasses.replace(base_config, raw=raw),
        shares=shares,
        seed_pairs=policy_inputs["seed_gene_drug_pairs"],
        severity=policy_inputs["severity_weights"],
    )
    assert (
        scored["estimated_affected_ci_high"] >= scored["estimated_affected_patients"]
    ).all()


def test_unscored_pairs_are_listed_with_a_reason(index: pd.DataFrame) -> None:
    """ACCEPTANCE: a pair that cannot be scored is reported, never guessed at."""
    missing = missing_prevalence_frame(index)
    assert not missing.empty
    assert list(missing.columns) == list(MISSING_PREVALENCE_COLUMNS)
    assert (missing["reason"].astype(str).str.len() > 0).all()
    assert "priority_index" not in missing.columns


def test_no_pair_is_both_scored_and_unscored(index: pd.DataFrame) -> None:
    """The two tables partition the pairs; a pair in both would double-count."""
    missing = missing_prevalence_frame(index)
    scored_keys = set(zip(index["gene"], index["drug"], index["allele_class"], strict=True))
    missing_keys = set(
        zip(missing["gene"], missing["drug"], missing["allele_class"], strict=True)
    )
    assert not (scored_keys & missing_keys)


def test_severity_weights_come_from_configuration(
    index: pd.DataFrame, base_config: Config
) -> None:
    """No magic weights in function bodies; every one is traceable to config."""
    configured = {
        str(name): float(weight)
        for name, weight in base_config.get("policy.severity_weights").items()
    }
    for row in index.to_dict("records"):
        assert float(row["severity_weight"]) == pytest.approx(
            configured[str(row["severity_category"])]
        )


def test_a_config_seed_weight_divergence_is_refused(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> None:
    """The seed table carries the published rationale, so it may not disagree."""
    raw = copy.deepcopy(base_config.raw)
    raw["policy"]["severity_weights"]["sjs_ten"] = 1.0
    shares, _ = resolve_population_shares(base_config, policy_inputs["population_shares"])
    with pytest.raises(ConfigError, match=r"severity_weights.csv"):
        compute_priority_index(
            policy_inputs["risk_gap"],
            policy_inputs["ncd_prevalence"],
            dataclasses.replace(base_config, raw=raw),
            shares=shares,
            seed_pairs=policy_inputs["seed_gene_drug_pairs"],
            severity=policy_inputs["severity_weights"],
        )


def test_index_records_the_data_mode_and_share_provenance(index: pd.DataFrame) -> None:
    """A score read out of context still says what it was built from."""
    assert set(index["data_mode"]) == {"sample"}
    assert set(index["shares_source"]) == {"caller"}
    assert index["any_imputed_input"].all()


def test_prevalence_note_marks_the_lower_bound_pairs(index: pd.DataFrame) -> None:
    """Where the treated population is a union, the index is a documented floor."""
    warfarin = index.loc[index["drug"] == "warfarin"]
    assert not warfarin.empty
    assert warfarin["prevalence_note"].astype(str).str.contains("lower bound").all()
    assert (
        warfarin["prevalence_indication"].astype(str) == "atrial fibrillation"
    ).all()


def test_index_is_deterministic(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> None:
    """Two runs on the same warehouse produce identical tables."""
    shares, _ = resolve_population_shares(base_config, policy_inputs["population_shares"])
    kwargs = {
        "shares": shares,
        "seed_pairs": policy_inputs["seed_gene_drug_pairs"],
        "severity": policy_inputs["severity_weights"],
    }
    first = compute_priority_index(
        policy_inputs["risk_gap"], policy_inputs["ncd_prevalence"], base_config, **kwargs
    )
    second = compute_priority_index(
        policy_inputs["risk_gap"], policy_inputs["ncd_prevalence"], base_config, **kwargs
    )
    pd.testing.assert_frame_equal(first, second)


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


def test_rank_priorities_takes_the_head_in_index_order(index: pd.DataFrame) -> None:
    """The top-n table is the top n by raw index, with ranks preserved."""
    top = rank_priorities(index, 3)
    assert len(top) == 3
    assert top["rank"].tolist() == [1, 2, 3]
    assert top["priority_index"].is_monotonic_decreasing


def test_rank_priorities_tolerates_a_large_top_n(index: pd.DataFrame) -> None:
    """Asking for more rows than exist returns all of them, not an error."""
    assert len(rank_priorities(index, 1000)) == len(index)


def test_rank_priorities_rejects_a_non_positive_top_n(index: pd.DataFrame) -> None:
    """top_n=0 would silently publish an empty ranking."""
    with pytest.raises(ValueError, match=r"top_n must be positive"):
        rank_priorities(index, 0)


def test_rank_priorities_on_an_empty_index_is_empty() -> None:
    """Nothing scored means nothing ranked."""
    assert rank_priorities(pd.DataFrame(columns=list(PRIORITY_COLUMNS)), 5).empty


# ---------------------------------------------------------------------------
# Sensitivity: the test the index exists to pass
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stability(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Rank stability over every corner of the +-25% weight box."""
    shares, _ = resolve_population_shares(base_config, policy_inputs["population_shares"])
    return sensitivity_analysis(
        policy_inputs["risk_gap"],
        policy_inputs["ncd_prevalence"],
        base_config,
        0.25,
        shares=shares,
        seed_pairs=policy_inputs["seed_gene_drug_pairs"],
        severity=policy_inputs["severity_weights"],
    )


def test_sensitivity_writes_a_rank_stability_table(stability: pd.DataFrame) -> None:
    """ACCEPTANCE: a stability table with a top-k retention share per pair."""
    assert not stability.empty
    for column in (
        "baseline_rank",
        "best_rank",
        "worst_rank",
        "rank_range",
        "top_k_stability",
        "n_scenarios",
    ):
        assert column in stability.columns
    assert (stability["top_k_stability"] >= 0.0).all()
    assert (stability["top_k_stability"] <= 1.0).all()


def test_sensitivity_enumerates_every_corner_exhaustively(
    stability: pd.DataFrame, base_config: Config
) -> None:
    """Six severity categories give 2^6 = 64 scenarios, with no sampling at all."""
    categories = len(base_config.get("policy.severity_weights"))
    assert int(stability["n_scenarios"].iloc[0]) == 2**categories
    assert stability.attrs["method"] == "exhaustive_corners"


def test_the_top_five_hold_under_every_perturbation(stability: pd.DataFrame) -> None:
    """The ranking must be a property of the data, not of the curator's weights.

    If the top five changed whenever the severity weights moved within +-25%,
    the index would be an opinion with a formula wrapped round it.
    """
    top_five = stability.loc[stability["baseline_rank"] <= 5]
    assert len(top_five) == 5
    assert (top_five["top_k_stability"] == 1.0).all()


def test_rank_bounds_bracket_the_baseline(stability: pd.DataFrame) -> None:
    """A pair's baseline rank must lie between its best and worst perturbed rank."""
    assert (stability["best_rank"] <= stability["baseline_rank"]).all()
    assert (stability["baseline_rank"] <= stability["worst_rank"]).all()
    assert (
        stability["rank_range"] == stability["worst_rank"] - stability["best_rank"]
    ).all()


def test_zero_perturbation_leaves_every_rank_unchanged(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> None:
    """A null perturbation is the identity; any drift would be a bug in the scan."""
    shares, _ = resolve_population_shares(base_config, policy_inputs["population_shares"])
    unchanged = sensitivity_analysis(
        policy_inputs["risk_gap"],
        policy_inputs["ncd_prevalence"],
        base_config,
        0.0,
        shares=shares,
        seed_pairs=policy_inputs["seed_gene_drug_pairs"],
        severity=policy_inputs["severity_weights"],
    )
    assert (unchanged["best_rank"] == unchanged["baseline_rank"]).all()
    assert (unchanged["worst_rank"] == unchanged["baseline_rank"]).all()
    assert (unchanged["rank_range"] == 0).all()


@pytest.mark.parametrize("perturbation", [-0.1, 1.0, 1.5])
def test_sensitivity_rejects_an_out_of_range_perturbation(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame], perturbation: float
) -> None:
    """At 1.0 a weight can reach zero, deleting a harm category from the index."""
    with pytest.raises(ValueError, match=r"weight_perturbation"):
        sensitivity_analysis(
            policy_inputs["risk_gap"],
            policy_inputs["ncd_prevalence"],
            base_config,
            perturbation,
            shares={"malay": 0.58, "chinese": 0.23, "indian": 0.07},
            seed_pairs=policy_inputs["seed_gene_drug_pairs"],
        )


def test_sensitivity_is_deterministic(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> None:
    """The corner scan needs no random draws, so two runs agree exactly."""
    shares, _ = resolve_population_shares(base_config, policy_inputs["population_shares"])
    kwargs = {
        "shares": shares,
        "seed_pairs": policy_inputs["seed_gene_drug_pairs"],
        "severity": policy_inputs["severity_weights"],
    }
    first = sensitivity_analysis(
        policy_inputs["risk_gap"], policy_inputs["ncd_prevalence"], base_config, 0.25, **kwargs
    )
    second = sensitivity_analysis(
        policy_inputs["risk_gap"], policy_inputs["ncd_prevalence"], base_config, 0.25, **kwargs
    )
    pd.testing.assert_frame_equal(first, second)


def test_sensitivity_on_nothing_scored_returns_an_empty_table(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> None:
    """No scored pairs is a reportable state, not a crash."""
    result = sensitivity_analysis(
        policy_inputs["risk_gap"],
        pd.DataFrame(columns=["indication", "population", "prevalence", "source", "is_imputed"]),
        base_config,
        0.25,
        shares={"malay": 0.58, "chinese": 0.23, "indian": 0.07},
        seed_pairs=policy_inputs["seed_gene_drug_pairs"],
    )
    assert result.empty
    assert result.attrs["method"] == "no_scored_pairs"


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------


def test_chart_is_built_and_written(
    index: pd.DataFrame, base_config: Config, tmp_path: Path
) -> None:
    """ACCEPTANCE: mypgx policy writes a ranked Plotly bar chart."""
    figure = priority_bar_chart(rank_priorities(index, 20), base_config)
    path = write_figure(figure, tmp_path / "priority_index.html")
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "National Screening Priority Index" in text
    assert "plotly" in text.lower()


def test_chart_carries_the_synthetic_data_banner(
    index: pd.DataFrame, base_config: Config
) -> None:
    """A figure travels further than the README that qualifies it."""
    figure = priority_bar_chart(rank_priorities(index, 5), base_config)
    assert SYNTHETIC_BANNER in figure.layout.title.text
    assert data_mode_note(base_config) == SYNTHETIC_BANNER


def test_chart_bars_are_ordered_with_the_top_pair_last(
    index: pd.DataFrame, base_config: Config
) -> None:
    """Plotly draws the first category at the bottom, so rank 1 must be last."""
    ranked = rank_priorities(index, 5)
    figure = priority_bar_chart(ranked, base_config)
    labels = list(figure.data[0].y)
    top = ranked.iloc[0]
    assert labels[-1] == f"{top['drug']} — {top['gene']}"


def test_chart_handles_an_empty_ranking(base_config: Config) -> None:
    """An empty chart that explains itself beats a missing file."""
    figure = priority_bar_chart(pd.DataFrame(columns=list(PRIORITY_COLUMNS)), base_config)
    assert "No gene-drug pair could be scored" in figure.layout.annotations[0].text


def test_write_figure_rejects_nothing_and_creates_parents(
    index: pd.DataFrame, base_config: Config, tmp_path: Path
) -> None:
    """The output directory is created rather than assumed."""
    target = tmp_path / "nested" / "deeper" / "chart.html"
    assert write_figure(priority_bar_chart(rank_priorities(index, 2), base_config), target)
    assert target.exists()


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------


def _redirected(cfg: Config, out: Path) -> Config:
    """Point every output path at ``out``, with the warehouse inputs copied in.

    ``build`` reads its inputs from ``data_processed`` and writes some of its
    outputs there too, so a test cannot simply redirect that directory: the
    inputs have to travel with it. Copying them keeps the repository's own
    ``data/processed`` untouched by the test run.
    """
    import shutil

    processed = out / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    source = cfg.path("data_processed")
    for name in (
        "risk_gap",
        "ncd_prevalence",
        "population_shares",
        "seed_gene_drug_pairs",
        "severity_weights",
    ):
        shutil.copy2(source / f"{name}.parquet", processed / f"{name}.parquet")

    raw = copy.deepcopy(cfg.raw)
    raw["paths"] = {
        **raw["paths"],
        "tables": str(out / "tables"),
        "figures": str(out / "figures"),
        "data_processed": str(processed),
    }
    return dataclasses.replace(cfg, raw=raw)


def test_build_writes_every_published_artifact(
    base_config: Config, tmp_path: Path
) -> None:
    """ACCEPTANCE: priority_index.csv, the companion tables and the chart."""
    summary = build(_redirected(base_config, tmp_path))

    tables = tmp_path / "tables"
    for name in (
        "priority_index.csv",
        "priority_index_top.csv",
        "priority_index_missing_prevalence.csv",
        "priority_rank_stability.csv",
    ):
        assert (tables / name).exists(), name
    assert (tmp_path / "figures" / "policy" / "priority_index.html").exists()
    assert (tmp_path / "processed" / "priority_index.parquet").exists()
    assert int(str(summary["scored_pairs"])) > 0
    assert int(str(summary["unscored_pairs"])) > 0


def test_build_records_a_run_manifest(base_config: Config, tmp_path: Path) -> None:
    """Every stage that writes artifacts records how it was run."""
    import json

    build(_redirected(base_config, tmp_path))
    manifest = json.loads(
        (tmp_path / "processed" / "policy_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["stage"] == "policy"
    assert manifest["extra"]["shares_source"].startswith("warehouse:")
    assert manifest["extra"]["adult_population"] is None
    assert manifest["extra"]["sensitivity_method"] == "exhaustive_corners"


# ---------------------------------------------------------------------------
# Phase 9: the remaining refusals and degenerate cases
# ---------------------------------------------------------------------------


def test_shares_that_sum_to_zero_are_refused(cfg: Config) -> None:
    """Zero shares are not a distribution, and dividing by their sum is not a fix."""
    raw = copy.deepcopy(cfg.raw)
    raw["cohorts"]["population_shares"] = {"malay": 0.0, "chinese": 0.0, "indian": 0.0}
    with pytest.raises(ConfigError, match=r"must be positive"):
        resolve_population_shares(dataclasses.replace(cfg, raw=raw), None)


def test_an_indication_with_no_usable_population_row_is_dropped(cfg: Config) -> None:
    """A prevalence row for a population outside the cohort set cannot be weighted."""
    prevalence = pd.DataFrame(
        {
            "indication": ["gout"],
            "population": ["martian"],
            "prevalence": [0.03],
            "source": ["NHMS"],
            "is_imputed": [False],
        }
    )
    result = national_prevalence(prevalence, {"malay": 1.0}, cfg)
    assert result.empty


def test_a_pair_with_no_severity_weight_is_reported_not_scored(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> None:
    """Removing a configured weight must move its pairs to the unscored table.

    Not fall back to a default: "assume moderate" would put a fabricated number
    into a funding recommendation.
    """
    raw = copy.deepcopy(base_config.raw)
    del raw["policy"]["severity_weights"]["sjs_ten"]
    shares, _ = resolve_population_shares(base_config, policy_inputs["population_shares"])
    scored = compute_priority_index(
        policy_inputs["risk_gap"],
        policy_inputs["ncd_prevalence"],
        dataclasses.replace(base_config, raw=raw),
        shares=shares,
        seed_pairs=policy_inputs["seed_gene_drug_pairs"],
        severity=None,
    )
    assert "sjs_ten" not in set(scored["severity_category"])
    reasons = " ".join(missing_prevalence_frame(scored)["reason"].astype(str))
    assert "no severity weight configured" in reasons


def test_an_unmapped_indication_is_reported_not_scored(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> None:
    """Without a disease to look a prevalence up against, the pair is unscored."""
    raw = copy.deepcopy(base_config.raw)
    raw["policy"]["indication_prevalence"] = {}
    shares, _ = resolve_population_shares(base_config, policy_inputs["population_shares"])
    scored = compute_priority_index(
        policy_inputs["risk_gap"],
        policy_inputs["ncd_prevalence"],
        dataclasses.replace(base_config, raw=raw),
        shares=shares,
        seed_pairs=policy_inputs["seed_gene_drug_pairs"],
        severity=policy_inputs["severity_weights"],
    )
    assert scored.empty
    reasons = " ".join(missing_prevalence_frame(scored)["reason"].astype(str))
    assert "indication_prevalence" in reasons


def test_a_pair_with_no_sourced_prevalence_is_reported_not_scored(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> None:
    """ACCEPTANCE, the other half: a mapped disease with no prevalence row."""
    shares, _ = resolve_population_shares(base_config, policy_inputs["population_shares"])
    without_gout = policy_inputs["ncd_prevalence"]
    without_gout = without_gout.loc[without_gout["indication"].astype(str) != "gout"]
    scored = compute_priority_index(
        policy_inputs["risk_gap"],
        without_gout,
        base_config,
        shares=shares,
        seed_pairs=policy_inputs["seed_gene_drug_pairs"],
        severity=policy_inputs["severity_weights"],
    )
    assert "allopurinol" not in set(scored["drug"])
    reasons = " ".join(missing_prevalence_frame(scored)["reason"].astype(str))
    assert "no sourced prevalence for 'gout'" in reasons


def test_a_pair_absent_from_the_seed_table_has_no_severity_category(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> None:
    """With no curated pairs at all, nothing can be scored, and each row says why."""
    shares, _ = resolve_population_shares(base_config, policy_inputs["population_shares"])
    scored = compute_priority_index(
        policy_inputs["risk_gap"],
        policy_inputs["ncd_prevalence"],
        base_config,
        shares=shares,
        seed_pairs=None,
        severity=policy_inputs["severity_weights"],
    )
    assert scored.empty
    missing = missing_prevalence_frame(scored)
    assert not missing.empty
    assert missing["reason"].astype(str).str.contains("no severity category").all()


def test_shares_are_resolved_internally_when_not_supplied(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> None:
    """The caller may omit the shares and let the function resolve them."""
    scored = compute_priority_index(
        policy_inputs["risk_gap"],
        policy_inputs["ncd_prevalence"],
        base_config,
        shares_table=policy_inputs["population_shares"],
        seed_pairs=policy_inputs["seed_gene_drug_pairs"],
        severity=policy_inputs["severity_weights"],
    )
    assert not scored.empty
    assert set(scored["shares_source"]) == {"warehouse:SYNTHETIC_SAMPLE"}


def test_an_all_equal_index_scores_every_pair_at_one_hundred(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> None:
    """Min-max is undefined on a zero range; tied pairs are jointly top-ranked.

    Scoring them 0 would read as "no priority" for pairs that tie for first.
    """
    shares, _ = resolve_population_shares(base_config, policy_inputs["population_shares"])
    flat = policy_inputs["risk_gap"].copy()
    flat["risk_prob"] = 0.2
    flat["ci_low"] = 0.2
    flat["ci_high"] = 0.2
    one_disease = policy_inputs["ncd_prevalence"].copy()
    one_disease["prevalence"] = 0.1
    one_weight = copy.deepcopy(base_config.raw)
    one_weight["policy"]["severity_weights"] = dict.fromkeys(
        one_weight["policy"]["severity_weights"], 3.0
    )
    scored = compute_priority_index(
        flat,
        one_disease,
        dataclasses.replace(base_config, raw=one_weight),
        shares=shares,
        seed_pairs=policy_inputs["seed_gene_drug_pairs"],
        severity=None,
    )
    assert not scored.empty
    assert scored["priority_index"].nunique() == 1
    assert (scored["priority_score_0_100"] == 100.0).all()


def test_normalisation_can_be_switched_off(
    base_config: Config, policy_inputs: dict[str, pd.DataFrame]
) -> None:
    """With `normalize_index: false` the raw index is published unscaled."""
    raw = copy.deepcopy(base_config.raw)
    raw["policy"]["normalize_index"] = False
    shares, _ = resolve_population_shares(base_config, policy_inputs["population_shares"])
    scored = compute_priority_index(
        policy_inputs["risk_gap"],
        policy_inputs["ncd_prevalence"],
        dataclasses.replace(base_config, raw=raw),
        shares=shares,
        seed_pairs=policy_inputs["seed_gene_drug_pairs"],
        severity=policy_inputs["severity_weights"],
    )
    assert np.allclose(scored["priority_score_0_100"], scored["priority_index"])


def test_the_missing_table_is_empty_when_everything_scores() -> None:
    """The companion table degrades to an empty frame with its columns intact."""
    from mypgx.policy.priority_index import missing_prevalence_frame_from

    assert missing_prevalence_frame_from([]).empty
    assert list(missing_prevalence_frame_from([]).columns) == list(
        MISSING_PREVALENCE_COLUMNS
    )
