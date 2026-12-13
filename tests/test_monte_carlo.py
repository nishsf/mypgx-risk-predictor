"""Tests for risk-locus construction and Monte Carlo cohort simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mypgx.config import Config, rng
from mypgx.constants import GenotypeCode
from mypgx.simulation.hardy_weinberg import hwe_genotype_frequencies, risk_probability
from mypgx.simulation.monte_carlo import (
    LOCUS_COLUMNS,
    build_risk_loci,
    drug_locus_map,
    drug_risk_rates,
    simulate_all_cohorts,
    simulate_cohort,
)

#: Analytic agreement tolerance at n = 100,000. The standard error of a
#: proportion at p = 0.5 is 0.0016 at this sample size, so 0.005 is about three
#: standard errors -- tight enough to catch a wrong genotype model, loose enough
#: not to fail on ordinary sampling noise.
MC_TOLERANCE = 0.005

LARGE_N = 100_000


def _locus(**overrides: object) -> dict[str, object]:
    """One risk-locus row."""
    row: dict[str, object] = {
        "locus": "CYP2C19",
        "gene": "CYP2C19",
        "population": "malay",
        "alleles": "*2|*3",
        "n_alleles": 2,
        "q_lof": 0.3,
        "risk_model": "recessive",
        "any_imputed_input": True,
        "n_source_2n": 620,
    }
    row.update(overrides)
    return row


def _loci(*rows: dict[str, object]) -> pd.DataFrame:
    """Build a risk-locus frame with the canonical column order."""
    return pd.DataFrame(list(rows) or [_locus()], columns=list(LOCUS_COLUMNS))


# ---------------------------------------------------------------------------
# Convergence to the analytic expectation
# ---------------------------------------------------------------------------


def test_genotype_proportions_converge_to_hwe() -> None:
    """A 100,000-patient cohort recovers the analytic HWE proportions.

    This is the test that validates the whole simulation layer: if the genotype
    draw were wrong, every downstream risk number would be wrong in a way no
    other test would notice.
    """
    result = simulate_cohort(
        _loci(_locus(q_lof=0.3)), "malay", LARGE_N, {"CYP2C19": "recessive"}, rng(42)
    )
    codes = result.genotypes["CYP2C19"].to_numpy()
    observed = np.array(
        [
            float((codes == GenotypeCode.WILDTYPE).mean()),
            float((codes == GenotypeCode.HETEROZYGOUS).mean()),
            float((codes == GenotypeCode.HOMOZYGOUS_VARIANT).mean()),
        ]
    )
    expected = np.array(hwe_genotype_frequencies(0.3))
    assert np.abs(observed - expected).max() < MC_TOLERANCE


@pytest.mark.parametrize("q", [0.05, 0.3, 0.5, 0.89])
@pytest.mark.parametrize(
    "model", ["recessive", "dominant_carrier", "additive_intermediate"]
)
def test_simulated_risk_rate_matches_the_analytic_probability(
    q: float, model: str
) -> None:
    """Every risk model's cohort rate converges to its analytic probability."""
    result = simulate_cohort(
        _loci(_locus(q_lof=q, risk_model=model)),
        "malay",
        LARGE_N,
        {"CYP2C19": model},
        rng(42),
        intermediate_weight=0.5,
    )
    assert result.risk_rate("CYP2C19") == pytest.approx(
        risk_probability(q, model, 0.5), abs=MC_TOLERANCE
    )


def test_boundary_frequencies_simulate_cleanly() -> None:
    """q = 0 gives nobody at risk; q = 1 gives everybody."""
    none_at_risk = simulate_cohort(
        _loci(_locus(q_lof=0.0)), "malay", 1000, {"CYP2C19": "recessive"}, rng(42)
    )
    assert none_at_risk.risk_rate("CYP2C19") == 0.0

    all_at_risk = simulate_cohort(
        _loci(_locus(q_lof=1.0)), "malay", 1000, {"CYP2C19": "recessive"}, rng(42)
    )
    assert all_at_risk.risk_rate("CYP2C19") == 1.0


# ---------------------------------------------------------------------------
# Determinism and representation
# ---------------------------------------------------------------------------


def test_simulation_is_deterministic_under_a_fixed_seed() -> None:
    """Two runs with rng(42) yield byte-identical genotype arrays."""
    first = simulate_cohort(
        _loci(), "malay", 5_000, {"CYP2C19": "recessive"}, rng(42)
    )
    second = simulate_cohort(
        _loci(), "malay", 5_000, {"CYP2C19": "recessive"}, rng(42)
    )
    pd.testing.assert_frame_equal(first.genotypes, second.genotypes)
    pd.testing.assert_frame_equal(first.actionable, second.actionable)
    assert first.risk_rate("CYP2C19") == second.risk_rate("CYP2C19")


def test_different_seeds_give_different_draws() -> None:
    """The seed must actually drive the draw, or reproducibility is vacuous."""
    first = simulate_cohort(_loci(), "malay", 5_000, {"CYP2C19": "recessive"}, rng(42))
    second = simulate_cohort(_loci(), "malay", 5_000, {"CYP2C19": "recessive"}, rng(43))
    assert not first.genotypes.equals(second.genotypes)


def test_genotypes_are_stored_as_int8() -> None:
    """int8 codes keep 100,000 patients across several loci under a megabyte."""
    result = simulate_cohort(_loci(), "malay", 1_000, {"CYP2C19": "recessive"}, rng(42))
    assert all(dtype == np.int8 for dtype in result.genotypes.dtypes)
    assert result.genotypes.to_numpy().nbytes == 1_000


def test_genotype_codes_are_within_range() -> None:
    """Codes are exactly 0, 1 and 2 -- nothing else is a valid genotype."""
    result = simulate_cohort(
        _loci(_locus(q_lof=0.5)), "malay", 10_000, {"CYP2C19": "recessive"}, rng(42)
    )
    assert set(np.unique(result.genotypes.to_numpy())) <= {0, 1, 2}


def test_actionable_matrix_is_boolean() -> None:
    """Patient-level risk is binary, which is what lets Phase 4 count once."""
    result = simulate_cohort(_loci(), "malay", 1_000, {"CYP2C19": "recessive"}, rng(42))
    assert all(dtype.kind == "b" for dtype in result.actionable.dtypes)


def test_no_patient_identifier_exists_anywhere() -> None:
    """The system holds no patient identifier, by construction.

    It outputs population statistical probabilities and must never produce,
    imply or store an individual genetic diagnosis. The index is a positional
    range, not an identifier.
    """
    result = simulate_cohort(_loci(), "malay", 100, {"CYP2C19": "recessive"}, rng(42))
    forbidden = {
        "patient_id", "patient", "id", "subject_id", "mrn", "ic", "ic_number",
        "nric", "name", "dob", "date_of_birth", "age", "sex",
    }
    for frame in (result.genotypes, result.actionable, result.locus_risk_rates):
        assert not forbidden & {str(c).lower() for c in frame.columns}
    assert isinstance(result.genotypes.index, pd.RangeIndex)
    assert result.genotypes.index.name is None


def test_rejects_a_non_positive_cohort_size() -> None:
    """Simulating zero patients is a programming error, not an empty cohort."""
    with pytest.raises(ValueError, match="n_patients must be positive"):
        simulate_cohort(_loci(), "malay", 0, {"CYP2C19": "recessive"}, rng(42))


def test_rejects_an_unknown_cohort() -> None:
    """A typo'd cohort name must not silently simulate nothing."""
    with pytest.raises(ValueError, match="No risk loci for cohort"):
        simulate_cohort(_loci(), "javanese", 100, {"CYP2C19": "recessive"}, rng(42))


# ---------------------------------------------------------------------------
# any_actionable
# ---------------------------------------------------------------------------


def test_any_actionable_counts_a_patient_once() -> None:
    """The OR across loci never exceeds the sum of the marginals."""
    loci = _loci(
        _locus(locus="CYP2C19", q_lof=0.3, risk_model="dominant_carrier"),
        _locus(locus="VKORC1", gene="VKORC1", q_lof=0.4, risk_model="dominant_carrier"),
    )
    result = simulate_cohort(
        loci,
        "malay",
        20_000,
        {"CYP2C19": "dominant_carrier", "VKORC1": "dominant_carrier"},
        rng(42),
    )
    combined = result.any_actionable(["CYP2C19", "VKORC1"]).mean()
    marginal_sum = result.risk_rate("CYP2C19") + result.risk_rate("VKORC1")
    assert combined <= marginal_sum
    assert combined >= max(result.risk_rate("CYP2C19"), result.risk_rate("VKORC1"))


def test_any_actionable_with_no_loci_is_all_false() -> None:
    """A regimen with no pharmacogenomic evidence contributes zero, not an error."""
    result = simulate_cohort(_loci(), "malay", 100, {"CYP2C19": "recessive"}, rng(42))
    flags = result.any_actionable([])
    assert flags.shape == (100,)
    assert not flags.any()


def test_risk_rate_rejects_an_unsimulated_locus() -> None:
    """Asking for a locus that was not simulated is an error, not a zero."""
    result = simulate_cohort(_loci(), "malay", 100, {"CYP2C19": "recessive"}, rng(42))
    with pytest.raises(KeyError, match="was not simulated"):
        result.risk_rate("TPMT")


# ---------------------------------------------------------------------------
# build_risk_loci
# ---------------------------------------------------------------------------


@pytest.fixture
def warehouse(cfg: Config) -> dict[str, pd.DataFrame]:
    """The Phase 2 warehouse tables this phase consumes."""
    from mypgx.etl.build_warehouse import read_table

    return {
        name: read_table(cfg, name)
        for name in (
            "allele_frequencies",
            "cpic_allele_definitions",
            "gene_drug_annotations",
        )
    }


@pytest.fixture
def real_loci(cfg: Config, warehouse: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Risk loci built from the committed sample warehouse."""
    return build_risk_loci(
        warehouse["allele_frequencies"],
        warehouse["cpic_allele_definitions"],
        warehouse["gene_drug_annotations"],
        cfg,
    )


def test_increased_function_alleles_are_excluded_from_q_lof(
    real_loci: pd.DataFrame,
) -> None:
    """CYP2C19*17 must not be summed into the no-function class.

    *17 is an increased-function allele: including it would count rapid
    metabolisers as poor metabolisers and inflate the actionable rate.
    """
    cyp = real_loci.loc[real_loci["locus"] == "CYP2C19"]
    assert not cyp.empty
    for alleles in cyp["alleles"]:
        assert "*17" not in str(alleles).split("|")
        assert set(str(alleles).split("|")) == {"*2", "*3"}


def test_hla_is_one_locus_per_risk_allele(real_loci: pd.DataFrame) -> None:
    """HLA-B risk is allele-specific, so each allele is its own locus.

    Pooling HLA-B alleles into one gene-level frequency would attribute
    carbamazepine risk to HLA-B*58:01 carriers and allopurinol risk to
    HLA-B*15:02 carriers -- both wrong.
    """
    hla = real_loci.loc[real_loci["gene"] == "HLA-B", "locus"].unique()
    assert len(hla) > 1
    assert all(locus.startswith("HLA-B*") for locus in hla)
    for locus in hla:
        rows = real_loci.loc[real_loci["locus"] == locus]
        assert (rows["n_alleles"] <= 1).all()


def test_autosomal_genes_are_one_locus_each(real_loci: pd.DataFrame) -> None:
    """The cytochrome genes collapse their no-function alleles into one class."""
    for gene in ("CYP2C19", "CYP2C9", "VKORC1", "SLCO1B1"):
        loci = real_loci.loc[real_loci["gene"] == gene, "locus"].unique()
        assert list(loci) == [gene], f"{gene} should be a single locus"


def test_every_locus_covers_every_cohort(real_loci: pd.DataFrame, cfg: Config) -> None:
    """A missing cohort would read as zero risk rather than as no data."""
    for locus in real_loci["locus"].unique():
        populations = set(real_loci.loc[real_loci["locus"] == locus, "population"])
        assert set(cfg.cohorts) <= populations, f"{locus} is missing a cohort"


def test_risk_models_come_from_config(real_loci: pd.DataFrame, cfg: Config) -> None:
    """No locus may fall back to a hard-coded genetic model."""
    models = cfg.gene_risk_models
    for row in real_loci.itertuples(index=False):
        assert row.risk_model == models[row.gene]


def test_missing_risk_model_raises(
    cfg: Config, warehouse: dict[str, pd.DataFrame]
) -> None:
    """A gene without a configured risk model is an error, not a default."""
    broken = Config(
        raw={
            **cfg.raw,
            "simulation": {
                **cfg.get("simulation"),
                "risk_models": {"CYP2C19": "additive_intermediate"},
            },
        },
        root=cfg.root,
    )
    with pytest.raises(KeyError, match="No risk model configured"):
        build_risk_loci(
            warehouse["allele_frequencies"],
            warehouse["cpic_allele_definitions"],
            warehouse["gene_drug_annotations"],
            broken,
        )


def test_no_locus_has_a_frequency_above_one(real_loci: pd.DataFrame) -> None:
    """Guards against the allele-name mismatch that double-counts q_LoF."""
    assert (real_loci["q_lof"] <= 1.0).all()
    assert (real_loci["q_lof"] >= 0.0).all()


def test_one_frequency_row_per_gene_rsid_population(
    warehouse: dict[str, pd.DataFrame],
) -> None:
    """Regression: two spellings of one variant both surviving de-duplication.

    gnomAD called the VKORC1 promoter variant "-1639G>A" and CPIC called it
    "-1639A", so de-duplication on (gene, allele, population) kept both and
    q_LoF came out at 1.78. Matching on rsID catches that class of bug.
    """
    frame = warehouse["allele_frequencies"]
    with_rsid = frame.loc[frame["rsid"].notna()]
    duplicated = with_rsid.duplicated(subset=["gene", "rsid", "population"], keep=False)
    assert not duplicated.any(), with_rsid.loc[duplicated]


# ---------------------------------------------------------------------------
# Drug resolution
# ---------------------------------------------------------------------------


def test_clopidogrel_and_omeprazole_share_cyp2c19(
    real_loci: pd.DataFrame, warehouse: dict[str, pd.DataFrame]
) -> None:
    """The shared gene that makes Phase 4's correction non-trivial."""
    mapping = drug_locus_map(
        warehouse["gene_drug_annotations"], sorted(real_loci["locus"].unique())
    )
    assert "CYP2C19" in mapping["clopidogrel"]
    assert "CYP2C19" in mapping["omeprazole"]


def test_warfarin_resolves_to_both_of_its_genes(
    real_loci: pd.DataFrame, warehouse: dict[str, pd.DataFrame]
) -> None:
    """Warfarin acts through VKORC1 and CYP2C9; both must be found."""
    mapping = drug_locus_map(
        warehouse["gene_drug_annotations"], sorted(real_loci["locus"].unique())
    )
    assert set(mapping["warfarin"]) >= {"VKORC1", "CYP2C9"}


def test_hla_drugs_resolve_to_their_own_allele(
    real_loci: pd.DataFrame, warehouse: dict[str, pd.DataFrame]
) -> None:
    """Carbamazepine maps to B*15:02 and allopurinol to B*58:01, not to each other."""
    mapping = drug_locus_map(
        warehouse["gene_drug_annotations"], sorted(real_loci["locus"].unique())
    )
    assert mapping["carbamazepine"] == ["HLA-B*15:02"]
    assert mapping["allopurinol"] == ["HLA-B*58:01"]


def test_drug_risk_rates_counts_multi_gene_drugs_once(
    cfg: Config, real_loci: pd.DataFrame, warehouse: dict[str, pd.DataFrame]
) -> None:
    """Warfarin's two-gene risk is empirical, never the product of marginals.

    Multiplying the VKORC1 and CYP2C9 marginals would double-count patients at
    risk at both loci.
    """
    result = simulate_cohort(
        real_loci, "malay", 20_000, cfg.gene_risk_models, rng(42), intermediate_weight=0.5
    )
    rates = drug_risk_rates(result, warehouse["gene_drug_annotations"])
    warfarin = rates.loc[rates["drug"] == "warfarin"].iloc[0]
    assert warfarin["n_loci"] == 2
    naive = 1.0 - (
        (1.0 - result.risk_rate("VKORC1")) * (1.0 - result.risk_rate("CYP2C9"))
    )
    # Independent loci, so the empirical union should match the product form to
    # within Monte Carlo error -- this validates the union logic itself.
    assert float(warfarin["risk_prob"]) == pytest.approx(naive, abs=0.01)
    assert float(warfarin["risk_prob"]) >= result.risk_rate("VKORC1")


# ---------------------------------------------------------------------------
# simulate_all_cohorts
# ---------------------------------------------------------------------------


def test_all_configured_cohorts_are_simulated(
    cfg: Config, real_loci: pd.DataFrame
) -> None:
    """Every cohort in config, including the European reference."""
    results = simulate_all_cohorts(cfg, real_loci)
    assert set(results) == set(cfg.cohorts)
    for cohort, result in results.items():
        assert result.cohort == cohort
        assert result.n_patients == int(cfg.get("simulation.n_patients_per_cohort"))
        assert result.seed == cfg.seed


def test_each_cohort_has_an_independent_seeded_stream(
    cfg: Config, real_loci: pd.DataFrame
) -> None:
    """Cohort draws must not depend on how many loci the previous cohort had.

    Sharing one generator across cohorts would make adding a gene silently
    change an unrelated cohort's numbers.
    """
    results = simulate_all_cohorts(cfg, real_loci)
    malay = results["malay"].genotypes["CYP2C19"].to_numpy()
    chinese = results["chinese"].genotypes["CYP2C19"].to_numpy()
    # Malay and Chinese share the same proxy frequency in sample mode, so equal
    # draws would mean the streams are not independent.
    assert not np.array_equal(malay, chinese)


def test_simulate_all_cohorts_is_reproducible(
    cfg: Config, real_loci: pd.DataFrame
) -> None:
    """Re-running the whole stage reproduces every cohort exactly."""
    first = simulate_all_cohorts(cfg, real_loci)
    second = simulate_all_cohorts(cfg, real_loci)
    for cohort in first:
        pd.testing.assert_frame_equal(
            first[cohort].genotypes, second[cohort].genotypes
        )


def test_southeast_asian_cyp2c19_risk_exceeds_the_european_reference(
    cfg: Config, real_loci: pd.DataFrame
) -> None:
    """The headline direction of the whole project, on sample data.

    Asserts the *direction* only. The sample frequencies are synthetic and no
    value here is a real population estimate.
    """
    results = simulate_all_cohorts(cfg, real_loci)
    for cohort in ("malay", "chinese", "indian"):
        assert results[cohort].risk_rate("CYP2C19") > results["european"].risk_rate(
            "CYP2C19"
        )


def test_locus_risk_rates_report_both_estimates(
    cfg: Config, real_loci: pd.DataFrame
) -> None:
    """Analytic and simulated probabilities are both reported and must agree."""
    results = simulate_all_cohorts(cfg, real_loci)
    for result in results.values():
        rates = result.locus_risk_rates
        assert {"analytic_risk_prob", "simulated_risk_prob"} <= set(rates.columns)
        difference = (rates["analytic_risk_prob"] - rates["simulated_risk_prob"]).abs()
        assert difference.max() < MC_TOLERANCE


# ---------------------------------------------------------------------------
# Phase 9: the defensive branches that skip a locus rather than guess at one
# ---------------------------------------------------------------------------


def test_a_gene_with_no_frequencies_is_skipped_not_guessed(cfg: Config) -> None:
    """A configured gene absent from the frequency table yields no locus.

    Inventing a frequency for it would be worse than having no row: the
    downstream table would carry a fabricated probability indistinguishable
    from a measured one.
    """
    definitions = pd.DataFrame(
        {
            "gene": ["CYP2C19"],
            "allele": ["*2"],
            "rsid": ["rs4244285"],
            "allele_function": ["no_function"],
            "activity_value": [0.0],
        }
    )
    annotations = pd.DataFrame(
        {
            "gene": ["CYP2C19"],
            "drug": ["clopidogrel"],
            "variant": ["CYP2C19*2"],
            "rsid": ["rs4244285"],
            "is_primary_evidence": [True],
        }
    )
    empty_frequencies = pd.DataFrame(
        columns=[
            "gene", "allele", "rsid", "population", "frequency",
            "sample_size_2n", "is_imputed",
        ]
    )
    loci = build_risk_loci(empty_frequencies, definitions, annotations, cfg)
    assert loci.empty


def test_a_gene_with_no_risk_alleles_is_skipped(cfg: Config) -> None:
    """Normal-function alleles alone define no risk locus.

    CYP2C19*1 is the wild type; a locus built from it would report every
    patient as carrying risk.
    """
    frequencies = pd.DataFrame(
        {
            "gene": ["CYP2C19"],
            "allele": ["*1"],
            "rsid": [None],
            "population": ["malay"],
            "frequency": [0.7],
            "sample_size_2n": [1000],
            "is_imputed": [False],
        }
    )
    definitions = pd.DataFrame(
        {
            "gene": ["CYP2C19"],
            "allele": ["*1"],
            "rsid": [None],
            "allele_function": ["normal"],
            "activity_value": [1.0],
        }
    )
    annotations = pd.DataFrame(
        {
            "gene": ["CYP2C19"],
            "drug": ["clopidogrel"],
            "variant": ["CYP2C19*1"],
            "rsid": [None],
            "is_primary_evidence": [True],
        }
    )
    assert build_risk_loci(frequencies, definitions, annotations, cfg).empty


def test_an_hla_gene_with_no_primary_evidence_allele_is_skipped(cfg: Config) -> None:
    """HLA loci are allele-specific, so an HLA gene with no annotated risk
    allele contributes nothing rather than a gene-wide locus."""
    frequencies = pd.DataFrame(
        {
            "gene": ["HLA-B"],
            "allele": ["HLA-B*15:02"],
            "rsid": [None],
            "population": ["malay"],
            "frequency": [0.08],
            "sample_size_2n": [620],
            "is_imputed": [False],
        }
    )
    definitions = pd.DataFrame(
        {
            "gene": ["HLA-B"],
            "allele": ["HLA-B*15:02"],
            "rsid": [None],
            "allele_function": ["unknown"],
            "activity_value": [None],
        }
    )
    annotations = pd.DataFrame(
        {
            "gene": ["HLA-B"],
            "drug": ["carbamazepine"],
            "variant": ["HLA-B*15:02"],
            "rsid": [None],
            "is_primary_evidence": [False],  # low evidence only
        }
    )
    assert build_risk_loci(frequencies, definitions, annotations, cfg).empty
