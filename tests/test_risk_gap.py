"""Tests for deliverable 1's table builder: ``mypgx.simulation.risk_gap``.

Phase 3's tests covered the statistics underneath this module — Hardy-Weinberg,
the Monte Carlo cohorts, the bootstrap — but not the table that assembles them,
which is the artifact every downstream surface reads. The Phase 9 coverage gate
exposed that gap; these tests close it.

Two invariants matter most here and are checked on the real sample warehouse as
well as on hand-built frames: every published interval contains its own point
estimate, and every locus gets the **same** interval regardless of which drug
pulled it in.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mypgx.config import Config, load_config, rng
from mypgx.etl.build_warehouse import read_table
from mypgx.simulation.monte_carlo import build_risk_loci, simulate_all_cohorts
from mypgx.simulation.risk_gap import (
    RISK_GAP_COLUMNS,
    _risk_ratio,
    build,
    build_risk_gap_table,
    summarise_risk_gap,
)

# ---------------------------------------------------------------------------
# The ratio, where the interesting cases are the degenerate ones
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("numerator", "denominator", "expected"),
    [
        (0.4, 0.2, 2.0),
        (0.2, 0.2, 1.0),
        (0.1, 0.4, 0.25),
        (0.0, 0.5, 0.0),
    ],
)
def test_risk_ratio_hand_computed(
    numerator: float, denominator: float, expected: float
) -> None:
    """Ordinary cases, divided by hand."""
    assert _risk_ratio(numerator, denominator) == pytest.approx(expected)


def test_a_zero_european_reference_gives_infinity_not_a_sentinel() -> None:
    """The allele is absent from the guideline-derivation population.

    That is a finding, not a defect, and returning ``inf`` keeps it visible.
    A large sentinel would bake a fabricated ceiling into the published ratio.
    """
    assert _risk_ratio(0.15, 0.0) == float("inf")


def test_zero_over_zero_is_nan_because_the_ratio_says_nothing() -> None:
    """Absent from both populations carries no comparative information at all."""
    assert np.isnan(_risk_ratio(0.0, 0.0))


# ---------------------------------------------------------------------------
# Fixtures over the committed sample warehouse
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def base_config(project_root: Path) -> Config:
    """Configuration loaded once per module."""
    return load_config(project_root / "config.yaml")


@pytest.fixture(scope="module")
def warehouse(base_config: Config) -> dict[str, pd.DataFrame]:
    """The tables the risk-gap builder consumes."""
    return {
        name: read_table(base_config, name)
        for name in (
            "allele_frequencies",
            "cpic_allele_definitions",
            "gene_drug_annotations",
            "seed_gene_drug_pairs",
        )
    }


@pytest.fixture(scope="module")
def loci(base_config: Config, warehouse: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The risk-locus table."""
    return build_risk_loci(
        warehouse["allele_frequencies"],
        warehouse["cpic_allele_definitions"],
        warehouse["gene_drug_annotations"],
        base_config,
    )


@pytest.fixture(scope="module")
def cohorts(base_config: Config, loci: pd.DataFrame) -> dict[str, object]:
    """Every simulated cohort, drawn once for the module."""
    return dict(simulate_all_cohorts(base_config, loci))


@pytest.fixture(scope="module")
def gap(
    base_config: Config,
    cohorts: dict[str, object],
    loci: pd.DataFrame,
    warehouse: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """The risk-gap table built from the sample warehouse."""
    return build_risk_gap_table(
        cohorts,  # type: ignore[arg-type]
        warehouse["gene_drug_annotations"],
        base_config,
        loci=loci,
        rng=rng(base_config.seed),
        seed_pairs=warehouse["seed_gene_drug_pairs"],
    )


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------


def test_table_has_the_published_column_order(gap: pd.DataFrame) -> None:
    """The column order is a contract with the API, the app and the CSV."""
    assert list(gap.columns) == list(RISK_GAP_COLUMNS)
    assert not gap.empty


def test_one_row_per_drug_locus_cohort(gap: pd.DataFrame) -> None:
    """A drug on two genes yields two rows, not one pooled row.

    Pooling would require combining two intervals whose source sample sizes
    differ, which would misstate the precision of both.
    """
    key = ["drug", "gene", "allele_class", "cohort"]
    assert not gap.duplicated(subset=key).any()
    warfarin = gap.loc[gap["drug"] == "warfarin"]
    assert set(warfarin["gene"]) == {"CYP2C9", "VKORC1"}


def test_only_malaysian_cohorts_appear(gap: pd.DataFrame, base_config: Config) -> None:
    """The European cohort is the reference, not a row of the comparison."""
    assert set(gap["cohort"]) <= set(base_config.get("cohorts.malaysian"))


def test_every_interval_contains_its_point_estimate(gap: pd.DataFrame) -> None:
    """An interval that excludes the number it qualifies is a reporting bug."""
    assert (gap["ci_low"] <= gap["risk_prob"] + 1e-12).all()
    assert (gap["risk_prob"] <= gap["ci_high"] + 1e-12).all()
    assert (gap["eur_ci_low"] <= gap["european_risk_prob"] + 1e-12).all()
    assert (gap["european_risk_prob"] <= gap["eur_ci_high"] + 1e-12).all()


def test_a_locus_gets_one_interval_regardless_of_the_drug(gap: pd.DataFrame) -> None:
    """Clopidogrel's and omeprazole's CYP2C19 intervals must be identical.

    They read the same locus, so a per-(drug, locus) bootstrap would give the
    same quantity two different intervals. The builder bootstraps each
    (locus, cohort) exactly once, up front, for this reason.
    """
    shared = gap.loc[gap["gene"] == "CYP2C19"]
    for (_allele, _cohort), group in shared.groupby(["allele_class", "cohort"]):
        assert group["ci_low"].nunique() == 1
        assert group["ci_high"].nunique() == 1
        assert group["risk_prob"].nunique() == 1


def test_the_published_estimate_is_analytic_not_simulated(gap: pd.DataFrame) -> None:
    """The analytic probability is exact; the simulated rate is the cross-check.

    Publishing the simulated value would make the table jitter with the number
    of synthetic patients.
    """
    deviation = (gap["risk_prob"] - gap["risk_prob_simulated"]).abs().max()
    assert deviation < 0.01
    assert not gap["risk_prob"].equals(gap["risk_prob_simulated"])


def test_absolute_gap_is_the_difference_in_percentage_points(gap: pd.DataFrame) -> None:
    """Both forms are published, and must agree."""
    expected = gap["risk_prob"] - gap["european_risk_prob"]
    assert np.allclose(gap["absolute_gap"], expected)
    assert np.allclose(gap["absolute_gap_pp"], expected * 100)


def test_risk_ratio_matches_its_own_factors(gap: pd.DataFrame) -> None:
    """Every finite ratio is re-derivable from the two published probabilities."""
    finite = gap.loc[np.isfinite(gap["risk_ratio"].astype(float))]
    assert not finite.empty
    assert np.allclose(
        finite["risk_ratio"],
        finite["risk_prob"] / finite["european_risk_prob"],
    )


def test_southeast_asian_clopidogrel_risk_exceeds_the_european_reference(
    gap: pd.DataFrame,
) -> None:
    """The headline finding the project exists to quantify.

    CYP2C19 loss-of-function frequencies are substantially higher across
    Southeast Asia than in the cohorts the dosing guidelines were derived from,
    so every Malaysian cohort must show a positive gap for clopidogrel.
    """
    clopidogrel = gap.loc[gap["drug"] == "clopidogrel"]
    assert not clopidogrel.empty
    assert (clopidogrel["absolute_gap"] > 0).all()
    assert (clopidogrel["risk_ratio"] > 1).all()


def test_indications_are_attached_from_the_seed_table(gap: pd.DataFrame) -> None:
    """A row without its indication cannot be joined to a prevalence."""
    clopidogrel = gap.loc[gap["drug"] == "clopidogrel", "indication"]
    assert (clopidogrel.astype(str).str.len() > 0).all()


def test_the_data_mode_is_on_every_row(gap: pd.DataFrame) -> None:
    """A row read out of context still says what it was computed from."""
    assert set(gap["data_mode"]) == {"sample"}


def test_imputation_flag_survives_into_the_table(gap: pd.DataFrame) -> None:
    """On the sample set every row rests on a proxy, and says so."""
    assert gap["any_imputed_input"].all()


def test_the_table_is_sorted_deterministically(gap: pd.DataFrame) -> None:
    """Byte-identical output needs a total order, not an incidental one."""
    expected = gap.sort_values(
        ["drug", "gene", "allele_class", "cohort"], kind="stable"
    ).reset_index(drop=True)
    pd.testing.assert_frame_equal(gap, expected)


def test_building_twice_gives_the_same_table(
    base_config: Config,
    cohorts: dict[str, object],
    loci: pd.DataFrame,
    warehouse: dict[str, pd.DataFrame],
    gap: pd.DataFrame,
) -> None:
    """Same seed, same inputs, same table."""
    again = build_risk_gap_table(
        cohorts,  # type: ignore[arg-type]
        warehouse["gene_drug_annotations"],
        base_config,
        loci=loci,
        rng=rng(base_config.seed),
        seed_pairs=warehouse["seed_gene_drug_pairs"],
    )
    pd.testing.assert_frame_equal(gap, again)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_a_missing_reference_cohort_raises(
    base_config: Config,
    cohorts: dict[str, object],
    loci: pd.DataFrame,
    warehouse: dict[str, pd.DataFrame],
) -> None:
    """The whole deliverable is a comparison; without the reference there is none."""
    without_reference = {
        name: result for name, result in cohorts.items() if name != "european"
    }
    with pytest.raises(KeyError, match=r"reference"):
        build_risk_gap_table(
            without_reference,  # type: ignore[arg-type]
            warehouse["gene_drug_annotations"],
            base_config,
            loci=loci,
            rng=rng(base_config.seed),
        )


def test_a_drug_with_no_locus_is_simply_absent(gap: pd.DataFrame) -> None:
    """Only drugs resolving to a risk locus can have a gap at all."""
    assert "codeine" not in set(gap["drug"])
    assert len(set(gap["drug"])) >= 10


def test_building_without_seed_pairs_leaves_the_indication_blank(
    base_config: Config,
    cohorts: dict[str, object],
    loci: pd.DataFrame,
    warehouse: dict[str, pd.DataFrame],
) -> None:
    """The indication is decoration on this table, not a required input."""
    built = build_risk_gap_table(
        cohorts,  # type: ignore[arg-type]
        warehouse["gene_drug_annotations"],
        base_config,
        loci=loci,
        rng=rng(base_config.seed),
        seed_pairs=None,
    )
    assert (built["indication"].astype(str) == "").all()
    assert len(built) == len(
        build_risk_gap_table(
            cohorts,  # type: ignore[arg-type]
            warehouse["gene_drug_annotations"],
            base_config,
            loci=loci,
            rng=rng(base_config.seed),
            seed_pairs=warehouse["seed_gene_drug_pairs"],
        )
    )


# ---------------------------------------------------------------------------
# The ranking
# ---------------------------------------------------------------------------


def test_summary_ranks_on_the_absolute_gap_not_the_ratio(gap: pd.DataFrame) -> None:
    """A vanishingly rare variant with a huge ratio must not top the table.

    A 15-point gap on a commonly prescribed drug affects far more people than a
    50-fold ratio on a rare one, so the ranking uses the absolute gap.
    """
    top = summarise_risk_gap(gap, top_n=5)
    assert len(top) == 5
    assert top["absolute_gap_pp"].is_monotonic_decreasing
    assert top["absolute_gap_pp"].iloc[0] == pytest.approx(
        gap["absolute_gap_pp"].max()
    )


def test_summary_keeps_the_ratio_alongside(gap: pd.DataFrame) -> None:
    """Ranked on the gap, but the ratio stays visible for context."""
    top = summarise_risk_gap(gap, top_n=3)
    assert "risk_ratio" in top.columns
    assert "any_imputed_input" in top.columns


def test_summary_tolerates_a_large_top_n(gap: pd.DataFrame) -> None:
    """Asking for more rows than exist returns all of them."""
    assert len(summarise_risk_gap(gap, top_n=10_000)) == len(gap)


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------


def _redirected(cfg: Config, out: Path) -> Config:
    """Return a config writing every output into ``out``.

    Parameters
    ----------
    cfg : Config
        Project configuration.
    out : pathlib.Path
        Target directory. The warehouse Parquet the stage reads is copied in,
        so the repository's own ``data/processed`` is untouched.

    Returns
    -------
    Config
        The redirected configuration.
    """
    import shutil

    processed = out / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    source = cfg.path("data_processed")
    for name in (
        "allele_frequencies",
        "cpic_allele_definitions",
        "gene_drug_annotations",
        "seed_gene_drug_pairs",
    ):
        shutil.copy2(source / f"{name}.parquet", processed / f"{name}.parquet")

    raw = copy.deepcopy(cfg.raw)
    raw["paths"] = {
        **raw["paths"],
        "data_processed": str(processed),
        "duckdb": str(processed / "mypgx.duckdb"),
        "tables": str(out / "tables"),
        "figures": str(out / "figures"),
    }
    return dataclasses.replace(cfg, raw=raw)


@pytest.fixture(scope="module")
def staged(
    base_config: Config, tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict[str, object], Path]:
    """Run the simulate stage once into a temporary tree."""
    out = tmp_path_factory.mktemp("simulate")
    summary = build(_redirected(base_config, out))
    return summary, out


def test_stage_writes_every_published_artifact(
    staged: tuple[dict[str, object], Path],
) -> None:
    """The five Parquet tables and the two CSVs the later phases read."""
    _, out = staged
    for name in (
        "risk_loci",
        "cohort_risk",
        "drug_risk",
        "locus_risk_ci",
        "risk_gap",
    ):
        assert (out / "processed" / f"{name}.parquet").is_file(), name
    assert (out / "tables" / "risk_gap.csv").is_file()
    assert (out / "tables" / "risk_gap_top.csv").is_file()


def test_stage_reports_its_counts(staged: tuple[dict[str, object], Path]) -> None:
    """The CLI prints these, so they must be real counts, not placeholders."""
    summary, _ = staged
    assert int(str(summary["loci"])) >= 5
    assert int(str(summary["cohorts"])) == 4
    assert int(str(summary["patients_simulated"])) == 400_000
    assert int(str(summary["risk_gap_rows"])) > 0


def test_stage_writes_a_manifest_naming_its_inputs(
    staged: tuple[dict[str, object], Path],
) -> None:
    """Every stage that writes artifacts records how it was run."""
    _, out = staged
    manifest = json.loads(
        (out / "processed" / "simulate_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["stage"] == "simulate"
    assert manifest["random_seed"] == 42
    assert set(manifest["inputs"]) == {
        "allele_frequencies",
        "cpic_allele_definitions",
        "gene_drug_annotations",
    }
    assert manifest["extra"]["n_patients_per_cohort"] == 100_000


def test_stage_csv_matches_the_parquet(
    staged: tuple[dict[str, object], Path],
) -> None:
    """The CSV a reviewer opens must be the table the pipeline computed."""
    _, out = staged
    parquet = pd.read_parquet(out / "processed" / "risk_gap.parquet")
    csv = pd.read_csv(out / "tables" / "risk_gap.csv")
    assert len(parquet) == len(csv)
    assert list(parquet.columns) == list(csv.columns)
    assert np.allclose(parquet["risk_prob"], csv["risk_prob"])


# ---------------------------------------------------------------------------
# A locus with no European reference
# ---------------------------------------------------------------------------


def test_a_locus_without_a_european_reference_is_skipped_with_a_warning(
    base_config: Config,
    cohorts: dict[str, object],
    loci: pd.DataFrame,
    warehouse: dict[str, pd.DataFrame],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A gap needs both sides; a locus with no reference yields no row.

    Reporting it with a reference of zero would turn "Europe has not been
    measured at this locus" into "the allele is absent from Europe", which is a
    different and much stronger claim — and would make the risk ratio infinite
    on nothing but missing data.
    """
    import logging

    dropped = "CYP2C19"
    trimmed = loci.loc[
        ~(
            (loci["gene"].astype(str) == dropped)
            & (loci["population"].astype(str) == "european")
        )
    ]
    with caplog.at_level(logging.WARNING, logger="mypgx.simulation.risk_gap"):
        built = build_risk_gap_table(
            cohorts,  # type: ignore[arg-type]
            warehouse["gene_drug_annotations"],
            base_config,
            loci=trimmed,
            rng=rng(base_config.seed),
            seed_pairs=warehouse["seed_gene_drug_pairs"],
        )
    assert dropped not in set(built["gene"])
    assert any("no reference and is skipped" in record.getMessage() for record in caplog.records)


def test_a_cohort_missing_from_a_locus_is_skipped(
    base_config: Config,
    cohorts: dict[str, object],
    loci: pd.DataFrame,
    warehouse: dict[str, pd.DataFrame],
) -> None:
    """One cohort lacking a locus must not drop the other two."""
    trimmed = loci.loc[
        ~(
            (loci["gene"].astype(str) == "SLCO1B1")
            & (loci["population"].astype(str) == "indian")
        )
    ]
    built = build_risk_gap_table(
        cohorts,  # type: ignore[arg-type]
        warehouse["gene_drug_annotations"],
        base_config,
        loci=trimmed,
        rng=rng(base_config.seed),
        seed_pairs=warehouse["seed_gene_drug_pairs"],
    )
    slco = built.loc[built["gene"] == "SLCO1B1"]
    assert set(slco["cohort"]) == {"malay", "chinese"}
    assert not built.loc[built["gene"] == "CYP2C19"].empty
