"""Tests for the polypharmacy engine and the shared-gene correlation correction.

The claim under test: when two drugs in a regimen depend on the same locus, the
naive product formula double-counts the patients at risk for both and
**overstates** the regimen risk, and the engine corrects it empirically.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

from mypgx.config import Config, rng
from mypgx.etl.build_warehouse import read_table
from mypgx.polypharmacy.engine import (
    REGIMEN_COLUMNS,
    assess_all_regimens,
    assess_regimen,
    group_drugs_by_gene,
    independent_cumulative_risk,
    joint_risk_from_cohort,
)
from mypgx.polypharmacy.regimens import (
    Regimen,
    canonical_regimens,
    load_regimens,
    regimens_to_frame,
)
from mypgx.simulation.monte_carlo import build_risk_loci, simulate_cohort

#: Monte Carlo agreement tolerance at n = 100,000, matching Phase 3.
MC_TOLERANCE = 0.005

LARGE_N = 100_000


# ---------------------------------------------------------------------------
# independent_cumulative_risk
# ---------------------------------------------------------------------------


def test_the_specified_case() -> None:
    """The acceptance example: 1 - (0.9 * 0.8 * 0.7) = 1 - 0.504 = 0.496."""
    assert independent_cumulative_risk([0.1, 0.2, 0.3]) == pytest.approx(
        0.496, abs=1e-12
    )


@pytest.mark.parametrize(
    ("risks", "expected"),
    [
        ([], 0.0),
        ([0.0, 0.0], 0.0),
        ([1.0, 0.5], 1.0),
        ([0.5], 0.5),
        ([0.5, 0.5], 0.75),
        ([0.1, 0.1, 0.1, 0.1], 1.0 - 0.9**4),
        ([0.0, 0.3], 0.3),
    ],
)
def test_hand_computed_cumulative_risks(risks: list[float], expected: float) -> None:
    """Hand-computed cases across the boundaries."""
    assert independent_cumulative_risk(risks) == pytest.approx(expected, abs=1e-12)


def test_empty_regimen_is_zero_not_an_error() -> None:
    """No drugs means no interactions: the identity of the product, not an error."""
    assert independent_cumulative_risk([]) == 0.0


def test_a_certain_risk_saturates_the_total() -> None:
    """One certainty makes the cumulative probability exactly 1."""
    assert independent_cumulative_risk([1.0, 0.5]) == 1.0
    assert independent_cumulative_risk([0.3, 1.0, 0.2]) == 1.0


@pytest.mark.parametrize("bad", [-0.01, 1.01, 2.0, -1.0])
def test_probability_outside_unit_interval_raises(bad: float) -> None:
    """A risk outside [0, 1] is a bug upstream, not something to clamp."""
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        independent_cumulative_risk([0.1, bad])


def test_non_finite_probability_raises() -> None:
    """A null risk reaching the formula must not silently become zero."""
    with pytest.raises(ValueError, match="finite"):
        independent_cumulative_risk([0.1, float("nan")])


def test_error_message_names_the_offending_position() -> None:
    """A regimen of ten drugs needs the index to be debuggable."""
    with pytest.raises(ValueError, match="position 2"):
        independent_cumulative_risk([0.1, 0.2, 1.5])


def test_cumulative_risk_is_monotone_in_regimen_size() -> None:
    """Adding a drug cannot reduce the cumulative probability."""
    base = independent_cumulative_risk([0.1, 0.2])
    assert independent_cumulative_risk([0.1, 0.2, 0.05]) >= base


def test_cumulative_risk_never_exceeds_the_sum_of_risks() -> None:
    """Boole's inequality: the union is at most the sum of the marginals."""
    risks = [0.3, 0.25, 0.2, 0.15]
    assert independent_cumulative_risk(risks) <= math.fsum(risks)


# ---------------------------------------------------------------------------
# Fixtures over the real warehouse
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def annotations(project_root: Path) -> pd.DataFrame:
    """The primary-evidence pair table from the committed sample warehouse."""
    from mypgx.config import load_config

    return read_table(load_config(project_root / "config.yaml"), "gene_drug_annotations")


@pytest.fixture(scope="module")
def cohort_malay(project_root: Path) -> object:
    """A 100,000-patient Malay cohort, built once for the module."""
    from mypgx.config import load_config

    base = load_config(project_root / "config.yaml")
    loci = build_risk_loci(
        read_table(base, "allele_frequencies"),
        read_table(base, "cpic_allele_definitions"),
        read_table(base, "gene_drug_annotations"),
        base,
    )
    return simulate_cohort(
        loci,
        "malay",
        LARGE_N,
        base.gene_risk_models,
        rng(42),
        intermediate_weight=float(base.get("simulation.intermediate_weight")),
        seed=base.seed,
    )


# ---------------------------------------------------------------------------
# The independence check -- validates the whole simulation
# ---------------------------------------------------------------------------


def test_independent_regimen_agrees_with_the_product_formula(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """With no shared locus, the empirical union matches the closed form.

    This is the test that validates the simulation layer end to end: the
    empirical count and the analytic product are two independent routes to the
    same number, and they must agree to within Monte Carlo error.
    """
    drugs = ("warfarin", "simvastatin", "carbamazepine")
    result = assess_regimen(drugs, cohort_malay, annotations, cfg, rng(42))  # type: ignore[arg-type]
    assert not result.shared_locus_groups, "this regimen must have no shared locus"
    assert result.p_at_least_one == pytest.approx(
        result.p_naive_independent, abs=MC_TOLERANCE
    )
    assert abs(result.correlation_correction) < MC_TOLERANCE


def test_empirical_union_matches_the_analytic_union(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """Empirical and closed-form union agree for every canonical regimen."""
    for regimen in canonical_regimens():
        result = assess_regimen(
            regimen.drugs, cohort_malay, annotations, cfg, rng(42)  # type: ignore[arg-type]
        )
        assert result.p_at_least_one == pytest.approx(
            result.p_analytic_union, abs=MC_TOLERANCE
        ), regimen.name


# ---------------------------------------------------------------------------
# The shared-gene correction
# ---------------------------------------------------------------------------


def test_clopidogrel_and_omeprazole_correction_is_strictly_positive(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """The headline case: sharing CYP2C19 makes the naive estimate too high.

    A CYP2C19 poor metaboliser is at risk for both drugs, so multiplying the two
    marginal probabilities counts that patient twice.
    """
    result = assess_regimen(
        ("clopidogrel", "omeprazole"), cohort_malay, annotations, cfg, rng(42)  # type: ignore[arg-type]
    )
    assert result.p_at_least_one < result.p_naive_independent
    assert result.correlation_correction > 0.0
    assert result.correlation_correction > 0.1, "the correction should be substantial"
    assert result.shared_locus_groups == {
        "CYP2C19": ["clopidogrel", "omeprazole"]
    }


def test_sharing_one_locus_gives_the_single_locus_risk(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """Two drugs on one locus carry exactly that locus's risk, not more."""
    result = assess_regimen(
        ("clopidogrel", "omeprazole"), cohort_malay, annotations, cfg, rng(42)  # type: ignore[arg-type]
    )
    single = assess_regimen(
        ("clopidogrel",), cohort_malay, annotations, cfg, rng(42)  # type: ignore[arg-type]
    )
    assert result.p_at_least_one == pytest.approx(single.p_at_least_one, abs=1e-12)


def test_a_shared_gene_is_not_necessarily_a_shared_locus(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """Allopurinol and carbamazepine share HLA-B but act at different alleles.

    HLA-B*58:01 and HLA-B*15:02 are independent loci, so their risks genuinely
    do multiply. Claiming a correlation correction here -- which conflating gene
    with locus would do -- would understate the regimen's risk.
    """
    result = assess_regimen(
        ("allopurinol", "carbamazepine"), cohort_malay, annotations, cfg, rng(42)  # type: ignore[arg-type]
    )
    assert "HLA-B" in result.shared_gene_groups
    assert result.shared_locus_groups == {}
    assert abs(result.correlation_correction) < MC_TOLERANCE
    assert result.explain_sharing() == "", "no correction claim without a shared locus"


def test_explain_sharing_names_the_locus_and_both_numbers(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """The app callout states the naive and corrected estimates."""
    result = assess_regimen(
        ("clopidogrel", "omeprazole"), cohort_malay, annotations, cfg, rng(42)  # type: ignore[arg-type]
    )
    message = result.explain_sharing()
    assert "Clopidogrel" in message and "Omeprazole" in message
    assert "CYP2C19" in message
    assert "overstates" in message
    assert f"{result.p_at_least_one * 100:.1f}%" in message


def test_correction_as_a_percentage_of_the_naive_estimate(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """The relative size of the correction is reported, and is well defined at zero."""
    result = assess_regimen(
        ("clopidogrel", "omeprazole"), cohort_malay, annotations, cfg, rng(42)  # type: ignore[arg-type]
    )
    assert result.correction_pct_of_naive == pytest.approx(
        100.0 * result.correlation_correction / result.p_naive_independent
    )
    empty = assess_regimen(("aspirin",), cohort_malay, annotations, cfg, rng(42))  # type: ignore[arg-type]
    assert empty.correction_pct_of_naive == 0.0


# ---------------------------------------------------------------------------
# Drugs without evidence
# ---------------------------------------------------------------------------


def test_a_drug_without_evidence_contributes_zero_and_is_listed(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """Never silently dropped: a dropped drug reads exactly like a safe one."""
    result = assess_regimen(
        ("clopidogrel", "aspirin", "metoprolol"),
        cohort_malay,  # type: ignore[arg-type]
        annotations,
        cfg,
        rng(42),
    )
    assert "aspirin" in result.drugs_without_pgx_evidence
    assert result.per_drug_risk["aspirin"] == 0.0
    # The regimen risk equals the clopidogrel-only risk.
    assert result.p_at_least_one == pytest.approx(
        result.per_drug_risk["clopidogrel"], abs=1e-12
    )


def test_an_unknown_drug_is_reported_not_rejected(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """A drug absent from the warehouse appears in the evidence-gap list."""
    result = assess_regimen(
        ("clopidogrel", "fictitiousmab"), cohort_malay, annotations, cfg, rng(42)  # type: ignore[arg-type]
    )
    assert "fictitiousmab" in result.drugs_without_pgx_evidence
    assert result.per_drug_risk["fictitiousmab"] == 0.0


def test_a_regimen_with_no_evidence_at_all_is_zero_risk(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """Zero is the correct answer, and the gap list says why."""
    result = assess_regimen(
        ("aspirin", "metoprolol", "furosemide"), cohort_malay, annotations, cfg, rng(42)  # type: ignore[arg-type]
    )
    assert result.p_at_least_one == 0.0
    assert result.p_naive_independent == 0.0
    assert len(result.drugs_without_pgx_evidence) == 3
    assert result.any_imputed_input is False


def test_an_empty_regimen_assesses_to_zero(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """An empty drug list is handled rather than raising."""
    result = assess_regimen((), cohort_malay, annotations, cfg, rng(42))  # type: ignore[arg-type]
    assert result.p_at_least_one == 0.0
    assert result.expected_n_interactions == 0.0
    assert result.drugs_without_pgx_evidence == []


# ---------------------------------------------------------------------------
# Counting once, and expected counts
# ---------------------------------------------------------------------------


def test_each_patient_is_counted_at_most_once(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """Boole's inequality must hold empirically for every canonical regimen."""
    for regimen in canonical_regimens():
        result = assess_regimen(
            regimen.drugs, cohort_malay, annotations, cfg, rng(42)  # type: ignore[arg-type]
        )
        assert result.p_at_least_one <= result.expected_n_interactions + 1e-12, (
            regimen.name
        )
        assert result.p_at_least_one <= 1.0


def test_expected_interactions_exceeds_the_union_when_several_can_co_occur(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """The expected *number* of interactions is not the probability of any."""
    result = assess_regimen(
        ("clopidogrel", "warfarin", "simvastatin", "carbamazepine"),
        cohort_malay,  # type: ignore[arg-type]
        annotations,
        cfg,
        rng(42),
    )
    assert result.expected_n_interactions > result.p_at_least_one


def test_joint_risk_from_cohort_matches_assess_regimen(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """The standalone helper and the full assessment agree exactly."""
    drugs = ("clopidogrel", "omeprazole", "simvastatin")
    assert joint_risk_from_cohort(drugs, cohort_malay, annotations) == pytest.approx(  # type: ignore[arg-type]
        assess_regimen(drugs, cohort_malay, annotations, cfg, rng(42)).p_at_least_one  # type: ignore[arg-type]
    )


def test_joint_risk_of_an_empty_regimen_is_zero(
    cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """No drugs, no risk."""
    assert joint_risk_from_cohort((), cohort_malay, annotations) == 0.0  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Confidence intervals
# ---------------------------------------------------------------------------


def test_regimen_interval_contains_its_estimate(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """ci_low <= p_at_least_one <= ci_high for every canonical regimen."""
    for regimen in canonical_regimens():
        result = assess_regimen(
            regimen.drugs, cohort_malay, annotations, cfg, rng(42)  # type: ignore[arg-type]
        )
        assert result.ci_low <= result.p_at_least_one <= result.ci_high, regimen.name
        assert 0.0 <= result.ci_low <= 1.0
        assert 0.0 <= result.ci_high <= 1.0


def test_regimen_interval_is_deterministic(
    cfg: Config, cohort_malay: object, annotations: pd.DataFrame
) -> None:
    """Reported intervals are reproducible from the seed."""
    first = assess_regimen(
        ("clopidogrel", "omeprazole"), cohort_malay, annotations, cfg, rng(42)  # type: ignore[arg-type]
    )
    second = assess_regimen(
        ("clopidogrel", "omeprazole"), cohort_malay, annotations, cfg, rng(42)  # type: ignore[arg-type]
    )
    assert (first.ci_low, first.ci_high) == (second.ci_low, second.ci_high)


# ---------------------------------------------------------------------------
# group_drugs_by_gene
# ---------------------------------------------------------------------------


def test_group_drugs_by_gene_finds_the_shared_gene(annotations: pd.DataFrame) -> None:
    """Clopidogrel and omeprazole group under CYP2C19."""
    groups = group_drugs_by_gene(("clopidogrel", "omeprazole", "aspirin"), annotations)
    assert groups["CYP2C19"] == ["clopidogrel", "omeprazole"]
    assert "aspirin" not in {d for members in groups.values() for d in members}


def test_group_drugs_by_gene_places_warfarin_under_both_genes(
    annotations: pd.DataFrame,
) -> None:
    """A multi-gene drug appears under each of its genes."""
    groups = group_drugs_by_gene(("warfarin",), annotations)
    assert "warfarin" in groups["VKORC1"]
    assert "warfarin" in groups["CYP2C9"]


def test_group_drugs_by_gene_of_an_empty_regimen(annotations: pd.DataFrame) -> None:
    """No drugs, no groups."""
    assert group_drugs_by_gene((), annotations) == {}


# ---------------------------------------------------------------------------
# Regimens
# ---------------------------------------------------------------------------


def test_canonical_regimens_are_within_the_configured_size_range(cfg: Config) -> None:
    """Every regimen is 3-5 drugs, as config requires."""
    low, high = (int(b) for b in cfg.get("polypharmacy.regimen_size_range"))
    regimens = canonical_regimens()
    assert 6 <= len(regimens) <= 10, "the brief asks for 6-10 regimens"
    for regimen in regimens:
        assert low <= regimen.size <= high, regimen.name


def test_every_regimen_documents_its_condition_and_filler() -> None:
    """A regimen with no stated indication is not reviewable."""
    for regimen in canonical_regimens():
        assert regimen.indication
        assert regimen.note
        assert regimen.pgx_relevant, regimen.name
        assert set(regimen.pgx_relevant) | set(regimen.filler) == set(regimen.drugs), (
            f"{regimen.name} leaves a drug unclassified"
        )


def test_committed_yaml_matches_the_built_in_fallback(cfg: Config) -> None:
    """data/seed/regimens.yaml and canonical_regimens() must not drift.

    The YAML is the curated artifact and the function is the fallback; if they
    disagree, which one ran depends on whether the file happens to be present.
    """
    from_file = load_regimens(cfg.seed_dir / "regimens.yaml", cfg=cfg)
    assert from_file == canonical_regimens()


def test_load_regimens_falls_back_when_no_file_exists(
    cfg: Config, tmp_path: Path
) -> None:
    """A fresh clone without the seed file still has regimens."""
    assert load_regimens(tmp_path / "absent.yaml", cfg=cfg) == canonical_regimens()


def test_malformed_regimens_file_raises(cfg: Config, tmp_path: Path) -> None:
    """A malformed file must not silently fall back to the built-ins."""
    path = tmp_path / "regimens.yaml"
    path.write_text("not: a regimens list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="top-level 'regimens' key"):
        load_regimens(path, cfg=cfg)

    path.write_text(yaml.safe_dump({"regimens": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="lists no regimens"):
        load_regimens(path, cfg=cfg)


def test_regimen_outside_the_configured_size_range_raises(
    cfg: Config, tmp_path: Path
) -> None:
    """A two-drug regimen is outside the 3-5 range the deliverable targets."""
    path = tmp_path / "regimens.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "regimens": [
                    {
                        "name": "too_small",
                        "indication": "x",
                        "drugs": ["clopidogrel", "aspirin"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside the configured range"):
        load_regimens(path, cfg=cfg)


def test_regimen_rejects_a_duplicated_drug() -> None:
    """A drug listed twice would be counted twice in the naive formula."""
    with pytest.raises(ValueError, match="lists a drug twice"):
        Regimen(name="dup", drugs=("aspirin", "aspirin"), indication="x")


def test_regimen_rejects_marking_a_drug_it_does_not_contain() -> None:
    """A curation typo must fail rather than silently mismark a regimen."""
    with pytest.raises(ValueError, match="marks drugs not in the regimen"):
        Regimen(
            name="typo",
            drugs=("aspirin", "clopidogrel"),
            indication="x",
            pgx_relevant=("clopidrogel",),
        )


def test_regimen_rejects_an_empty_drug_list() -> None:
    """An empty regimen is a curation error, not a zero-risk regimen."""
    with pytest.raises(ValueError, match="contains no drugs"):
        Regimen(name="empty", drugs=(), indication="x")


def test_regimens_frame_has_one_row_per_regimen() -> None:
    """The app and the warehouse read this frame."""
    frame = regimens_to_frame(canonical_regimens())
    assert len(frame) == len(canonical_regimens())
    assert set(frame.columns) >= {"regimen", "indication", "n_drugs", "drugs"}


# ---------------------------------------------------------------------------
# assess_all_regimens
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def all_regimens(project_root: Path) -> pd.DataFrame:
    """Every regimen assessed in every cohort, built once."""
    from mypgx.config import load_config

    return assess_all_regimens(load_config(project_root / "config.yaml"))


def test_one_row_per_regimen_and_cohort(all_regimens: pd.DataFrame, cfg: Config) -> None:
    """The acceptance shape: one row per (regimen, cohort)."""
    expected = len(canonical_regimens()) * len(cfg.cohorts)
    assert len(all_regimens) == expected
    assert not all_regimens.duplicated(subset=["regimen", "cohort"]).any()
    assert list(all_regimens.columns) == list(REGIMEN_COLUMNS)


def test_every_shared_locus_row_has_a_positive_correction(
    all_regimens: pd.DataFrame,
) -> None:
    """The acceptance criterion, across every cohort.

    Keyed on the shared *locus*, not the shared gene: two drugs on different
    HLA-B alleles share a gene but act independently, so no correction is due.
    """
    shared = all_regimens.loc[all_regimens["shared_locus_groups"].astype(str) != ""]
    assert not shared.empty
    assert (shared["correlation_correction"] > 0.0).all()
    assert (shared["p_at_least_one"] < shared["p_naive_independent"]).all()


def test_rows_without_a_shared_locus_need_no_correction(
    all_regimens: pd.DataFrame,
) -> None:
    """Where loci are independent, naive and corrected agree within MC error."""
    independent = all_regimens.loc[
        all_regimens["shared_locus_groups"].astype(str) == ""
    ]
    assert not independent.empty
    assert independent["correlation_correction"].abs().max() < MC_TOLERANCE


def test_every_row_has_an_ordered_interval(all_regimens: pd.DataFrame) -> None:
    """ci_low <= p_at_least_one <= ci_high, with no exceptions."""
    assert (all_regimens["ci_low"] <= all_regimens["p_at_least_one"]).all()
    assert (all_regimens["p_at_least_one"] <= all_regimens["ci_high"]).all()


def test_every_probability_is_a_probability(all_regimens: pd.DataFrame) -> None:
    """No column that claims to be a probability may leave [0, 1]."""
    for column in ("p_at_least_one", "p_naive_independent", "p_analytic_union"):
        assert all_regimens[column].between(0.0, 1.0).all(), column


def test_data_mode_is_recorded_on_every_row(all_regimens: pd.DataFrame) -> None:
    """A reviewer must see immediately that these came from synthetic data."""
    assert set(all_regimens["data_mode"]) == {"sample"}


def test_southeast_asian_regimen_risk_exceeds_the_european_reference(
    all_regimens: pd.DataFrame,
) -> None:
    """For CYP2C19-driven regimens, the direction holds on sample data.

    Direction only: the sample frequencies are synthetic and no value here is a
    real population estimate.
    """
    for regimen in ("gastroprotected_antiplatelet", "post_pci_secondary_prevention"):
        rows = all_regimens.loc[all_regimens["regimen"] == regimen].set_index("cohort")
        european = float(rows.loc["european", "p_at_least_one"])
        for cohort in ("malay", "chinese", "indian"):
            assert float(rows.loc[cohort, "p_at_least_one"]) > european, regimen


def test_filler_drugs_appear_in_the_evidence_gap_list(
    all_regimens: pd.DataFrame,
) -> None:
    """Realistic filler is reported as having no evidence, not hidden."""
    row = all_regimens.loc[
        (all_regimens["regimen"] == "post_pci_secondary_prevention")
        & (all_regimens["cohort"] == "malay")
    ].iloc[0]
    without = set(str(row["drugs_without_pgx_evidence"]).split("|"))
    assert {"aspirin", "metoprolol"} <= without
    assert int(row["n_drugs_with_evidence"]) == 3


# ---------------------------------------------------------------------------
# Phase 9: the stage, and the refusals around a malformed regimen file
# ---------------------------------------------------------------------------


def test_a_locus_with_no_source_sample_size_gives_an_uninformative_interval(
    annotations: pd.DataFrame, cohort_malay: object, cfg: Config
) -> None:
    """A regimen's precision is bounded by its least-documented locus.

    Narrowing the interval when one contributing frequency has no recorded
    sample size would overstate what is actually known.
    """
    from mypgx.polypharmacy.engine import CI_METHOD_UNINFORMATIVE, assess_regimen

    stripped = dataclasses.replace(
        cohort_malay,  # type: ignore[arg-type]
        locus_risk_rates=cohort_malay.locus_risk_rates.assign(  # type: ignore[attr-defined]
            n_source_2n=pd.NA
        ),
    )
    result = assess_regimen(
        ["clopidogrel", "simvastatin"], stripped, annotations, cfg, rng(cfg.seed)
    )
    assert result.ci_method == CI_METHOD_UNINFORMATIVE
    assert (result.ci_low, result.ci_high) == (0.0, 1.0)


def test_a_regimen_of_only_evidence_free_drugs_is_zero_risk(
    annotations: pd.DataFrame, cohort_malay: object, cfg: Config
) -> None:
    """Every drug contributing 0.0 gives a cumulative 0.0, and all are listed."""
    result = assess_regimen(
        ["codeine", "azathioprine"],
        cohort_malay,  # type: ignore[arg-type]
        annotations,
        cfg,
        rng(cfg.seed),
    )
    assert result.p_at_least_one == 0.0
    assert result.p_naive_independent == 0.0
    assert sorted(result.drugs_without_pgx_evidence) == ["azathioprine", "codeine"]
    assert result.explain_sharing() == ""
    assert result.correction_pct_of_naive == 0.0


def test_the_stage_writes_its_table_and_manifest(
    project_root: Path, tmp_path: Path
) -> None:
    """``mypgx polypharmacy`` writes one row per (regimen, cohort) plus a manifest."""
    import json
    import shutil

    from mypgx.config import load_config
    from mypgx.polypharmacy.engine import build

    base = load_config(project_root / "config.yaml")
    processed = tmp_path / "processed"
    processed.mkdir(parents=True)
    for name in (
        "gene_drug_annotations",
        "allele_frequencies",
        "cpic_allele_definitions",
        "risk_loci",
    ):
        shutil.copy2(
            base.path("data_processed") / f"{name}.parquet", processed / f"{name}.parquet"
        )
    raw = copy.deepcopy(base.raw)
    raw["paths"] = {
        **raw["paths"],
        "data_processed": str(processed),
        "duckdb": str(processed / "mypgx.duckdb"),
        "tables": str(tmp_path / "tables"),
    }
    summary = build(dataclasses.replace(base, raw=raw))

    assert (tmp_path / "tables" / "polypharmacy_regimens.csv").is_file()
    assert (processed / "polypharmacy_regimens.parquet").is_file()
    assert int(str(summary["regimens"])) == 9
    assert int(str(summary["rows"])) == 36
    manifest = json.loads(
        (processed / "polypharmacy_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["stage"] == "polypharmacy"
    assert manifest["extra"]["rows_with_shared_locus"] > 0


def test_a_regimen_file_entry_that_is_not_a_mapping_is_refused(
    tmp_path: Path,
) -> None:
    """A YAML list of strings is a plausible mistake, and a loud one."""
    path = tmp_path / "regimens.yaml"
    path.write_text("regimens:\n  - just_a_string\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"must be a mapping"):
        load_regimens(path)


def test_a_regimen_missing_a_required_key_is_refused(tmp_path: Path) -> None:
    """Name, drugs and indication are all required, and the error says which."""
    path = tmp_path / "regimens.yaml"
    path.write_text(
        "regimens:\n  - name: incomplete\n    drugs: [clopidogrel]\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"missing required key"):
        load_regimens(path)


def test_a_regimen_with_an_empty_drug_list_is_refused(tmp_path: Path) -> None:
    """A regimen of nothing has no cumulative risk to report."""
    path = tmp_path / "regimens.yaml"
    path.write_text(
        "regimens:\n  - name: hollow\n    drugs: []\n    indication: none\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"no drug list"):
        load_regimens(path)
