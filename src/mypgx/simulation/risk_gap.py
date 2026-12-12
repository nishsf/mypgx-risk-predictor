"""Deliverable 1: the Malaysia versus Europe drug-incompatibility risk gap.

Reports **both** measures of the disparity, because they answer different
questions and disagree sharply for rare alleles:

- **Absolute gap** ``P_MY - P_EUR``, in percentage points. This is what drives
  population-level screening value: a 15-point gap on a commonly prescribed drug
  affects far more people than a 50-fold ratio on a rare one. The Phase 6
  priority index uses the absolute frequency for exactly this reason.
- **Risk ratio** ``P_MY / P_EUR``. This is the dramatic number — for
  ``HLA-B*15:02`` the European reference frequency is near zero, so the ratio is
  large — and it is the one that conveys *how unlike* the guideline-derivation
  population Malaysian patients are at that locus.

``risk_prob`` is the **analytic** Hardy-Weinberg probability, not the Monte
Carlo rate. The analytic value is the population quantity being estimated and is
exactly reproducible; the simulated rate is reported alongside it as
``risk_prob_simulated`` so the two can be compared, and a test asserts they
agree to within Monte Carlo error. Using the simulated value as the headline
would make the published table jitter with the number of synthetic patients.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from mypgx.logging_utils import get_logger
from mypgx.simulation.bootstrap import bootstrap_all_loci
from mypgx.simulation.monte_carlo import CohortSimulationResult, drug_locus_map

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config

__all__ = ["RISK_GAP_COLUMNS", "build_risk_gap_table", "summarise_risk_gap"]

logger = get_logger(__name__)

#: Canonical column order of the risk gap table.
RISK_GAP_COLUMNS: tuple[str, ...] = (
    "gene", "allele_class", "drug", "indication", "cohort", "risk_model",
    "q_lof", "risk_prob", "ci_low", "ci_high", "risk_prob_simulated",
    "european_risk_prob", "eur_ci_low", "eur_ci_high",
    "absolute_gap", "absolute_gap_pp", "risk_ratio",
    "any_imputed_input", "n_source_2n", "ci_method", "data_mode",
)


def _risk_ratio(numerator: float, denominator: float) -> float:
    """Ratio of two risk probabilities, with the degenerate cases named.

    Parameters
    ----------
    numerator : float
        Malaysian cohort risk probability.
    denominator : float
        European reference risk probability.

    Returns
    -------
    float
        ``numerator / denominator``; ``inf`` when the reference is zero but the
        cohort risk is not (a real finding: the allele is absent from the
        guideline-derivation population); ``nan`` when both are zero, where the
        ratio carries no information at all.

    Notes
    -----
    Returning ``inf`` rather than a large sentinel keeps the distinction
    visible. Consumers must filter it before plotting rather than having a
    fabricated ceiling baked into the table.
    """
    if denominator == 0.0:
        return float("nan") if numerator == 0.0 else float("inf")
    return numerator / denominator


def build_risk_gap_table(
    cohort_results: dict[str, CohortSimulationResult],
    pairs: pd.DataFrame,
    cfg: Config,
    *,
    loci: pd.DataFrame,
    rng: np.random.Generator,
    seed_pairs: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the Malaysia versus Europe comparison table, one row per drug/cohort.

    Parameters
    ----------
    cohort_results : dict of str to CohortSimulationResult
        Output of
        :func:`~mypgx.simulation.monte_carlo.simulate_all_cohorts`; must include
        the European reference cohort.
    pairs : pandas.DataFrame
        ``gene_drug_annotations``, for resolving drugs to loci.
    cfg : Config
        Active configuration.
    loci : pandas.DataFrame
        The risk-locus table, supplying ``q_lof`` and the source sample sizes
        that the bootstrap resamples.
    rng : numpy.random.Generator
        Seeded generator for the bootstrap.
    seed_pairs : pandas.DataFrame, optional
        ``seed_gene_drug_pairs``, used only to attach a human-readable
        indication to each drug.

    Returns
    -------
    pandas.DataFrame
        Columns :data:`RISK_GAP_COLUMNS`, one row per ``(drug, cohort, locus)``
        for the Malaysian cohorts, sorted by ``(drug, gene, allele_class,
        cohort)``.

    Raises
    ------
    KeyError
        If no European reference cohort was simulated. The whole deliverable is
        a comparison against that reference, so producing the table without it
        would be meaningless.

    Notes
    -----
    A drug that maps to several loci yields one row per locus rather than a
    single pooled row. Pooling would require combining the loci's confidence
    intervals, and the two genes behind warfarin have different source sample
    sizes, so a pooled interval would misstate the precision of both. The
    pooled, correlation-correct figure for a drug is what Phase 4's empirical
    cohort calculation produces.
    """
    reference_cohorts = [str(c) for c in cfg.get("cohorts.reference")]
    reference_name = next(
        (name for name in reference_cohorts if name in cohort_results), None
    )
    if reference_name is None:
        raise KeyError(
            f"No reference cohort among {reference_cohorts} was simulated; "
            "the risk gap is defined relative to the European reference."
        )

    malaysian = [str(c) for c in cfg.get("cohorts.malaysian")]
    indications: dict[str, str] = {}
    if seed_pairs is not None and not seed_pairs.empty:
        for row in seed_pairs.itertuples(index=False):
            indications.setdefault(str(row.drug), str(row.indication))

    locus_index = loci.set_index(["locus", "population"], drop=False)
    available_loci = cohort_results[reference_name].loci
    mapping = drug_locus_map(pairs, available_loci)

    # Bootstrap each (locus, cohort) EXACTLY ONCE, up front. Drawing inside the
    # per-drug loop would give the same locus a different interval for each drug
    # that depends on it -- clopidogrel and omeprazole both read CYP2C19, and
    # their CYP2C19 confidence intervals must be identical, not merely similar.
    ci_table = bootstrap_all_loci(loci, cfg, rng)
    ci_lookup: dict[tuple[str, str], tuple[float, float, float, str]] = {
        (str(row["locus"]), str(row["cohort"])): (
            float(row["risk_prob"]),
            float(row["ci_low"]),
            float(row["ci_high"]),
            str(row["ci_method"]),
        )
        for row in ci_table.to_dict("records")
    }

    def _lookup(locus: str, population: str) -> pd.Series | None:
        key = (locus, population)
        if key not in locus_index.index:
            return None
        found: pd.Series = locus_index.loc[key]
        if isinstance(found, pd.DataFrame):  # pragma: no cover - duplicate guard
            found = found.iloc[0]
        return found

    records: list[dict[str, object]] = []
    for drug, drug_loci in mapping.items():
        for locus in drug_loci:
            reference_row = _lookup(locus, reference_name)
            if reference_row is None:
                logger.warning(
                    "No %s frequency for locus %s; %s has no reference and is skipped",
                    reference_name,
                    locus,
                    drug,
                )
                continue
            reference_ci = ci_lookup.get((locus, reference_name))
            if reference_ci is None:  # pragma: no cover - defensive
                continue
            eur_point, eur_low, eur_high, _ = reference_ci

            for cohort in malaysian:
                result = cohort_results.get(cohort)
                cohort_row = _lookup(locus, cohort)
                if result is None or cohort_row is None:
                    continue
                cohort_ci = ci_lookup.get((locus, cohort))
                if cohort_ci is None:  # pragma: no cover - defensive
                    continue
                point, low, high, ci_method = cohort_ci
                size = cohort_row["n_source_2n"]
                records.append(
                    {
                        "gene": str(cohort_row["gene"]),
                        "allele_class": str(cohort_row["alleles"]),
                        "drug": drug,
                        "indication": indications.get(drug, ""),
                        "cohort": cohort,
                        "risk_model": str(cohort_row["risk_model"]),
                        "q_lof": float(cohort_row["q_lof"]),
                        "risk_prob": point,
                        "ci_low": low,
                        "ci_high": high,
                        "risk_prob_simulated": result.risk_rate(locus),
                        "european_risk_prob": eur_point,
                        "eur_ci_low": eur_low,
                        "eur_ci_high": eur_high,
                        "absolute_gap": point - eur_point,
                        "absolute_gap_pp": (point - eur_point) * 100.0,
                        "risk_ratio": _risk_ratio(point, eur_point),
                        "any_imputed_input": bool(cohort_row["any_imputed_input"])
                        or bool(reference_row["any_imputed_input"]),
                        "n_source_2n": None if pd.isna(size) else int(size),
                        "ci_method": ci_method,
                        "data_mode": cfg.data_mode,
                    }
                )

    frame: pd.DataFrame = pd.DataFrame.from_records(
        records, columns=list(RISK_GAP_COLUMNS)
    )
    if frame.empty:  # pragma: no cover - defensive
        return frame
    frame = frame.astype({"n_source_2n": "Int64"})
    logger.info(
        "Risk gap table: %d rows across %d drugs (%d with any imputed input)",
        len(frame),
        frame["drug"].nunique(),
        int(frame["any_imputed_input"].sum()),
    )
    ordered: pd.DataFrame = frame.sort_values(
        ["drug", "gene", "allele_class", "cohort"], kind="stable"
    ).reset_index(drop=True)
    return ordered


def summarise_risk_gap(risk_gap: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Rank drug-cohort pairs by absolute gap, for the README and the app.

    Parameters
    ----------
    risk_gap : pandas.DataFrame
        Output of :func:`build_risk_gap_table`.
    top_n : int, optional
        Number of rows to return. Default 10.

    Returns
    -------
    pandas.DataFrame
        The largest absolute gaps, sorted descending, with the ratio alongside.
        Ranked on the absolute gap rather than the ratio because the ratio is
        unbounded for rare alleles and would put a vanishingly rare variant
        above a common one.
    """
    if risk_gap.empty:  # pragma: no cover - defensive
        return risk_gap
    columns = [
        "drug", "gene", "allele_class", "cohort", "risk_prob", "ci_low", "ci_high",
        "european_risk_prob", "absolute_gap_pp", "risk_ratio", "any_imputed_input",
    ]
    ranked: pd.DataFrame = (
        risk_gap.loc[:, columns]
        .sort_values(["absolute_gap_pp", "drug", "cohort"], ascending=[False, True, True])
        .head(top_n)
        .reset_index(drop=True)
    )
    return ranked


def build(cfg: Config) -> dict[str, object]:
    """Run the whole Phase 3 stage: loci, cohorts, bootstrap, risk gap.

    Reads the warehouse, simulates every cohort, bootstraps every locus, writes
    the risk-gap table and a run manifest.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    dict
        Summary counts and the elapsed time in milliseconds, for the CLI.
    """
    import time

    from mypgx.config import rng as make_rng
    from mypgx.etl.build_warehouse import read_table
    from mypgx.logging_utils import write_run_manifest
    from mypgx.simulation.bootstrap import bootstrap_all_loci
    from mypgx.simulation.monte_carlo import (
        build_risk_loci,
        drug_risk_rates,
        simulate_all_cohorts,
    )

    started = time.perf_counter()

    frequencies = read_table(cfg, "allele_frequencies")
    definitions = read_table(cfg, "cpic_allele_definitions")
    annotations = read_table(cfg, "gene_drug_annotations")
    seed_pairs = read_table(cfg, "seed_gene_drug_pairs")

    loci = build_risk_loci(frequencies, definitions, annotations, cfg)
    cohorts = simulate_all_cohorts(cfg, loci)

    locus_rates = pd.concat(
        [result.locus_risk_rates for result in cohorts.values()], ignore_index=True
    ).sort_values(["cohort", "locus"], kind="stable").reset_index(drop=True)

    drug_rates = pd.concat(
        [drug_risk_rates(result, annotations) for result in cohorts.values()],
        ignore_index=True,
    ).sort_values(["cohort", "drug"], kind="stable").reset_index(drop=True)

    # One generator for the whole bootstrap stage, consumed in a deterministic
    # locus order, so the intervals are reproducible from the seed alone.
    generator = make_rng(cfg.seed)
    locus_ci = bootstrap_all_loci(loci, cfg, generator)

    gap = build_risk_gap_table(
        cohorts,
        annotations,
        cfg,
        loci=loci,
        rng=make_rng(cfg.seed),
        seed_pairs=seed_pairs,
    )

    processed = cfg.path("data_processed")
    tables = cfg.path("tables")
    loci.to_parquet(processed / "risk_loci.parquet", index=False, compression="snappy")
    locus_rates.to_parquet(
        processed / "cohort_risk.parquet", index=False, compression="snappy"
    )
    drug_rates.to_parquet(
        processed / "drug_risk.parquet", index=False, compression="snappy"
    )
    locus_ci.to_parquet(
        processed / "locus_risk_ci.parquet", index=False, compression="snappy"
    )
    gap.to_parquet(processed / "risk_gap.parquet", index=False, compression="snappy")
    gap.to_csv(tables / "risk_gap.csv", index=False, lineterminator="\n")
    summarise_risk_gap(gap, top_n=15).to_csv(
        tables / "risk_gap_top.csv", index=False, lineterminator="\n"
    )

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    write_run_manifest(
        processed,
        stage="simulate",
        config=cfg,
        inputs={
            "allele_frequencies": str(processed / "allele_frequencies.parquet"),
            "cpic_allele_definitions": str(processed / "cpic_allele_definitions.parquet"),
            "gene_drug_annotations": str(processed / "gene_drug_annotations.parquet"),
        },
        extra={
            "n_patients_per_cohort": int(cfg.get("simulation.n_patients_per_cohort")),
            "n_bootstrap": int(cfg.get("simulation.n_bootstrap")),
            "ci_level": float(cfg.get("simulation.ci_level")),
            "cohorts": sorted(cohorts),
            "n_loci": int(loci["locus"].nunique()),
            "risk_gap_rows": len(gap),
            "rows_with_imputed_input": int(gap["any_imputed_input"].sum())
            if not gap.empty
            else 0,
            "elapsed_ms": elapsed_ms,
        },
    )

    return {
        "loci": int(loci["locus"].nunique()),
        "cohorts": len(cohorts),
        "patients_simulated": sum(result.n_patients for result in cohorts.values()),
        "locus_rate_rows": len(locus_rates),
        "drug_rate_rows": len(drug_rates),
        "risk_gap_rows": len(gap),
        "_elapsed_ms": elapsed_ms,
    }
