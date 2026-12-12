"""Deliverable 2: cumulative pharmacogenomic risk across concurrent medications.

For a regimen of ``k`` drugs with per-drug risk probabilities ``P_i`` at
**genetically independent** loci::

    P(at least one actionable interaction) = 1 - prod(1 - P_i)

That formula is wrong whenever two drugs in the regimen are metabolised by the
same gene. Clopidogrel and omeprazole both depend on ``CYP2C19``: a patient who
is a poor metaboliser is at risk for *both*, so multiplying the two marginal
probabilities counts that patient twice and **overstates** the regimen risk.

The correction implemented here is to compute the regimen risk **empirically
from the simulated cohort in one pass**: a synthetic patient is counted once if
their genotype triggers actionable risk for any drug in the regimen. The
closed-form product is retained only as ``p_naive_independent``, a comparison
column, so the app can show the size of the correction rather than quietly
applying it.

Because the loci are independent of one another, the empirical union has an
exact closed form over the **union of loci** (as opposed to over drugs)::

    P(at least one) = 1 - prod over loci l in union(drugs) of (1 - P_l)

That analytic union is computed too, as ``p_analytic_union``, and a test asserts
it agrees with the empirical figure to within Monte Carlo error. Two independent
routes to the same number is how the simulation layer earns its keep.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from mypgx.logging_utils import get_logger
from mypgx.simulation.bootstrap import (
    CI_METHOD_BOOTSTRAP,
    CI_METHOD_UNINFORMATIVE,
    percentile_bounds,
)
from mypgx.simulation.hardy_weinberg import risk_probability
from mypgx.simulation.monte_carlo import CohortSimulationResult, drug_locus_map

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config

__all__ = [
    "REGIMEN_COLUMNS",
    "PolypharmacyResult",
    "assess_all_regimens",
    "assess_regimen",
    "group_drugs_by_gene",
    "independent_cumulative_risk",
    "joint_risk_from_cohort",
]

logger = get_logger(__name__)

#: Canonical column order of the per-regimen output table.
REGIMEN_COLUMNS: tuple[str, ...] = (
    "regimen", "indication", "cohort", "n_drugs", "drugs",
    "p_at_least_one", "ci_low", "ci_high", "ci_method",
    "p_naive_independent", "p_analytic_union", "correlation_correction",
    "correction_pct_of_naive", "expected_n_interactions",
    "shared_locus_groups", "shared_gene_groups", "gene_groups",
    "n_drugs_with_evidence",
    "drugs_without_pgx_evidence", "any_imputed_input", "data_mode",
)


def independent_cumulative_risk(risks: Sequence[float]) -> float:
    """Probability that at least one of several independent risks materialises.

    Computes ``1 - prod(1 - p)``.

    Parameters
    ----------
    risks : sequence of float
        Per-drug probabilities, each in ``[0, 1]``.

    Returns
    -------
    float
        Cumulative probability in ``[0, 1]``. An empty sequence gives ``0.0``:
        no drugs means no interactions, which is the identity element of the
        product, not an error.

    Raises
    ------
    ValueError
        If any probability lies outside ``[0, 1]`` or is not finite.

    Notes
    -----
    This is the **naive** formula. It is correct only when the drugs act at
    genetically independent loci, and is retained as a comparison column rather
    than as the reported answer. See :func:`joint_risk_from_cohort`.

    Examples
    --------
    >>> round(independent_cumulative_risk([0.1, 0.2, 0.3]), 12)
    0.496
    >>> independent_cumulative_risk([])
    0.0
    >>> independent_cumulative_risk([1.0, 0.5])
    1.0
    """
    survival = 1.0
    for index, probability in enumerate(risks):
        value = float(probability)
        if not math.isfinite(value):
            raise ValueError(
                f"Risk at position {index} must be finite, got {probability!r}"
            )
        if value < 0.0 or value > 1.0:
            raise ValueError(
                f"Risk at position {index} must be a probability in [0, 1], got "
                f"{value!r}"
            )
        survival *= 1.0 - value
    return 1.0 - survival


def group_drugs_by_gene(drugs: Sequence[str], pairs: pd.DataFrame) -> dict[str, list[str]]:
    """Partition a regimen's drugs by the gene each depends on.

    Parameters
    ----------
    drugs : sequence of str
        Normalised generic drug names.
    pairs : pandas.DataFrame
        ``gene_drug_annotations``; only primary-evidence rows are used.

    Returns
    -------
    dict of str to list of str
        Gene symbol to the regimen drugs that depend on it, both sorted. A drug
        acting through two genes (warfarin) appears under both. Genes with no
        drug in this regimen are omitted.

    Notes
    -----
    Grouping is by **gene**, which is the unit the shared-metabolism callout is
    about ("clopidogrel and omeprazole both depend on CYP2C19"). The risk
    arithmetic itself partitions by *locus*, which differs for HLA: two HLA-B
    alleles are one gene but two independent loci.
    """
    wanted = {str(drug).strip().lower() for drug in drugs}
    primary = pairs.loc[pairs["is_primary_evidence"].astype("boolean").fillna(False)]
    groups: dict[str, set[str]] = {}
    for row in primary.itertuples(index=False):
        drug = str(row.drug)
        if drug in wanted:
            groups.setdefault(str(row.gene), set()).add(drug)
    return {gene: sorted(members) for gene, members in sorted(groups.items())}


def _regimen_loci(
    drugs: Sequence[str], cohort: CohortSimulationResult, pairs: pd.DataFrame
) -> tuple[dict[str, list[str]], list[str], list[str]]:
    """Resolve a regimen to its per-drug loci, locus union and evidence gaps.

    Parameters
    ----------
    drugs : sequence of str
        Normalised drug names.
    cohort : CohortSimulationResult
        A simulated cohort, for the loci that were actually simulated.
    pairs : pandas.DataFrame
        ``gene_drug_annotations``.

    Returns
    -------
    tuple
        ``(per_drug_loci, locus_union, without_evidence)``. ``locus_union`` is
        sorted and de-duplicated; ``without_evidence`` lists drugs that resolved
        to no simulated locus.
    """
    mapping = drug_locus_map(pairs, cohort.loci)
    per_drug: dict[str, list[str]] = {}
    without: list[str] = []
    union: list[str] = []

    for raw in drugs:
        drug = str(raw).strip().lower()
        found = mapping.get(drug, [])
        per_drug[drug] = found
        if not found:
            without.append(drug)
        for locus in found:
            if locus not in union:
                union.append(locus)
    return per_drug, sorted(union), without


def joint_risk_from_cohort(
    drugs: Sequence[str], cohort: CohortSimulationResult, pairs: pd.DataFrame
) -> float:
    """Empirical P(at least one actionable interaction) for a regimen.

    Counts each synthetic patient **at most once**, however many of the
    regimen's drugs their genotype puts them at risk for. This is the correct
    answer when drugs share a gene, and it reduces to the product formula when
    they do not.

    Parameters
    ----------
    drugs : sequence of str
        Normalised generic drug names.
    cohort : CohortSimulationResult
        A simulated cohort.
    pairs : pandas.DataFrame
        ``gene_drug_annotations``.

    Returns
    -------
    float
        Fraction of the cohort at actionable risk for at least one drug.
        ``0.0`` for an empty regimen, or for one whose drugs all lack
        primary-evidence pharmacogenomic pairs.
    """
    _, union, _ = _regimen_loci(drugs, cohort, pairs)
    return float(cohort.any_actionable(union).mean())


def _analytic_union(locus_risks: Mapping[str, float]) -> float:
    """Closed-form union over independent loci.

    Parameters
    ----------
    locus_risks : mapping of str to float
        Locus key to its marginal risk probability.

    Returns
    -------
    float
        ``1 - prod(1 - P_l)`` over the loci, which is exact under locus
        independence and is the quantity the empirical cohort figure estimates.
    """
    return independent_cumulative_risk([locus_risks[key] for key in sorted(locus_risks)])


def _bootstrap_regimen_ci(
    union: Sequence[str],
    locus_meta: pd.DataFrame,
    cfg: Config,
    rng: np.random.Generator,
) -> tuple[float, float, str]:
    """Confidence interval for a regimen risk, from source allele counts.

    Resamples each contributing locus's allele count binomially from the
    source's own sample size, maps each replicate through that locus's risk
    model, and combines across loci with the independent-union formula.

    Parameters
    ----------
    union : sequence of str
        Loci contributing to the regimen.
    locus_meta : pandas.DataFrame
        ``cohort.locus_risk_rates``, supplying ``q_lof``, ``risk_model`` and
        ``n_source_2n`` per locus.
    cfg : Config
        Active configuration.
    rng : numpy.random.Generator
        Seeded generator.

    Returns
    -------
    tuple
        ``(ci_low, ci_high, ci_method)``. When any contributing locus has no
        recorded source sample size the interval is ``(0.0, 1.0)``: the
        regimen's precision is bounded by its least-documented input, and
        narrowing it would overstate what is known.

    Notes
    -----
    The interval propagates **source sampling uncertainty**, consistent with
    Phase 3, not Monte Carlo noise. It is built on the analytic union rather
    than by re-simulating 100,000 patients per replicate, which would cost a
    thousandfold for an answer that agrees to within Monte Carlo error.
    """
    if not union:
        return (0.0, 0.0, CI_METHOD_BOOTSTRAP)

    n_boot = int(cfg.get("simulation.n_bootstrap"))
    ci_level = float(cfg.get("simulation.ci_level"))
    weight = float(cfg.get("simulation.intermediate_weight"))

    indexed = locus_meta.set_index("locus")
    sizes: list[int] = []
    frequencies: list[float] = []
    models: list[str] = []
    for locus in union:
        if locus not in indexed.index:  # pragma: no cover - defensive
            return (0.0, 1.0, CI_METHOD_UNINFORMATIVE)
        row = indexed.loc[locus]
        size = row["n_source_2n"]
        if pd.isna(size):
            return (0.0, 1.0, CI_METHOD_UNINFORMATIVE)
        sizes.append(int(size))
        frequencies.append(float(row["q_lof"]))
        models.append(str(row["risk_model"]))

    survival = np.ones(n_boot, dtype=float)
    for size, frequency, model in zip(sizes, frequencies, models, strict=True):
        resampled = rng.binomial(size, frequency, size=n_boot) / size
        risks = np.fromiter(
            (risk_probability(float(value), model, weight) for value in resampled),
            dtype=float,
            count=n_boot,
        )
        survival *= 1.0 - risks

    replicates = 1.0 - survival
    low_pct, high_pct = percentile_bounds(ci_level)
    low, high = np.percentile(replicates, [low_pct, high_pct])
    return (float(low), float(high), CI_METHOD_BOOTSTRAP)


@dataclass
class PolypharmacyResult:
    """Cumulative pharmacogenomic risk for one regimen in one cohort.

    Attributes
    ----------
    drugs : tuple of str
        The regimen, as assessed.
    cohort : str
        Cohort name.
    p_at_least_one : float
        **The reported answer**: empirical probability that a patient in this
        cohort has at least one actionable gene-drug interaction, counting each
        synthetic patient once.
    ci_low, ci_high : float
        Confidence interval propagating source allele-count uncertainty.
    ci_method : str
        How the interval was produced; ``uninformative_no_source_sample_size``
        when a contributing locus has no recorded sample size.
    p_naive_independent : float
        The product formula over per-drug risks, for comparison only.
    p_analytic_union : float
        Closed form over the union of loci; agrees with ``p_at_least_one`` to
        within Monte Carlo error and exists as an independent cross-check.
    correlation_correction : float
        ``p_naive_independent - p_at_least_one``. Strictly positive when drugs
        share a gene, and approximately zero otherwise.
    gene_groups : dict of str to list of str
        Gene to the regimen drugs depending on it.
    per_drug_risk : dict of str to float
        Per-drug empirical risk in this cohort.
    expected_n_interactions : float
        Sum of the per-drug risks: the expected *number* of actionable
        interactions, which exceeds ``p_at_least_one`` whenever more than one
        can occur in the same patient.
    drugs_without_pgx_evidence : list of str
        Regimen drugs with no primary-evidence pair. They contribute ``0.0``
        and are listed, never silently dropped.
    any_imputed_input : bool
        Whether any contributing locus rests on a proxy frequency.
    """

    drugs: tuple[str, ...]
    cohort: str
    p_at_least_one: float
    ci_low: float
    ci_high: float
    p_naive_independent: float
    correlation_correction: float
    gene_groups: dict[str, list[str]]
    per_drug_risk: dict[str, float]
    expected_n_interactions: float
    drugs_without_pgx_evidence: list[str]
    p_analytic_union: float = 0.0
    ci_method: str = CI_METHOD_BOOTSTRAP
    any_imputed_input: bool = True
    loci: tuple[str, ...] = field(default=())
    per_drug_loci: dict[str, list[str]] = field(default_factory=dict)

    @property
    def shared_gene_groups(self) -> dict[str, list[str]]:
        """Only the genes that more than one regimen drug depends on."""
        return {
            gene: members
            for gene, members in self.gene_groups.items()
            if len(members) > 1
        }

    @property
    def shared_locus_groups(self) -> dict[str, list[str]]:
        """Only the **loci** that more than one regimen drug depends on.

        This, not :attr:`shared_gene_groups`, is what creates the correlation
        correction. The two differ for HLA: allopurinol and carbamazepine both
        depend on ``HLA-B``, so they share a *gene*, but they act at
        ``HLA-B*58:01`` and ``HLA-B*15:02`` respectively -- different alleles,
        modelled as independent loci. Their risks genuinely do multiply, and
        claiming a correction there would be wrong.
        """
        by_locus: dict[str, list[str]] = {}
        for drug, loci in sorted(self.per_drug_loci.items()):
            for locus in loci:
                by_locus.setdefault(locus, []).append(drug)
        return {
            locus: members
            for locus, members in sorted(by_locus.items())
            if len(members) > 1
        }

    @property
    def correction_pct_of_naive(self) -> float:
        """Correction as a percentage of the naive estimate, or 0 when naive is 0."""
        if self.p_naive_independent == 0.0:
            return 0.0
        return 100.0 * self.correlation_correction / self.p_naive_independent

    def explain_sharing(self) -> str:
        """One sentence naming the shared gene and the size of the correction.

        Returns
        -------
        str
            The callout the Streamlit app renders, e.g. "Clopidogrel and
            omeprazole both depend on CYP2C19 ...". Empty when no gene is
            shared.
        """
        shared = self.shared_locus_groups
        if not shared:
            return ""
        parts = []
        for locus, members in shared.items():
            names = [member.capitalize() for member in members]
            joined = f"{', '.join(names[:-1])} and {names[-1]}"
            parts.append(f"{joined} both depend on {locus}" if len(names) == 2
                         else f"{joined} all depend on {locus}")
        return (
            f"{'; '.join(parts)}. The naive independent estimate of "
            f"{self.p_naive_independent * 100:.1f}% overstates the risk; the "
            f"correlation-corrected estimate is {self.p_at_least_one * 100:.1f}%."
        )


def assess_regimen(
    drugs: Sequence[str],
    cohort: CohortSimulationResult,
    pairs: pd.DataFrame,
    cfg: Config,
    rng: np.random.Generator,
) -> PolypharmacyResult:
    """Assess one regimen in one cohort, with the correlation correction.

    Parameters
    ----------
    drugs : sequence of str
        Normalised generic drug names.
    cohort : CohortSimulationResult
        A simulated cohort.
    pairs : pandas.DataFrame
        ``gene_drug_annotations``.
    cfg : Config
        Active configuration.
    rng : numpy.random.Generator
        Seeded generator for the confidence interval.

    Returns
    -------
    PolypharmacyResult
        The reported risk, the naive comparison, the correction and the
        provenance flags.
    """
    normalised = tuple(str(drug).strip().lower() for drug in drugs)
    per_drug_loci, union, without_evidence = _regimen_loci(normalised, cohort, pairs)

    per_drug_risk = {
        drug: float(cohort.any_actionable(loci).mean())
        for drug, loci in per_drug_loci.items()
    }
    empirical = float(cohort.any_actionable(union).mean())
    naive = independent_cumulative_risk(
        [per_drug_risk[drug] for drug in sorted(per_drug_risk)]
    )

    locus_marginals = {locus: cohort.risk_rate(locus) for locus in union}
    analytic = _analytic_union(locus_marginals)

    ci_low, ci_high, ci_method = _bootstrap_regimen_ci(
        union, cohort.locus_risk_rates, cfg, rng
    )
    # The point estimate is empirical while the interval is analytic, so Monte
    # Carlo noise can leave it a hair outside. Widening keeps the reported
    # interval honest about containing its estimate; the adjustment is bounded
    # by Monte Carlo error, which a test pins at under 0.005.
    if ci_method == CI_METHOD_BOOTSTRAP:
        ci_low = min(ci_low, empirical)
        ci_high = max(ci_high, empirical)

    imputed_by_locus = dict(
        zip(
            cohort.locus_risk_rates["locus"],
            cohort.locus_risk_rates["any_imputed_input"],
            strict=True,
        )
    )

    return PolypharmacyResult(
        drugs=normalised,
        cohort=cohort.cohort,
        p_at_least_one=empirical,
        ci_low=ci_low,
        ci_high=ci_high,
        p_naive_independent=naive,
        correlation_correction=naive - empirical,
        gene_groups=group_drugs_by_gene(normalised, pairs),
        per_drug_risk=per_drug_risk,
        expected_n_interactions=float(sum(per_drug_risk.values())),
        drugs_without_pgx_evidence=sorted(without_evidence),
        p_analytic_union=analytic,
        ci_method=ci_method,
        any_imputed_input=bool(
            any(imputed_by_locus.get(locus, True) for locus in union)
        )
        if union
        else False,
        loci=tuple(union),
        per_drug_loci=per_drug_loci,
    )


def assess_all_regimens(cfg: Config) -> pd.DataFrame:
    """Assess every canonical regimen in every cohort.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    pandas.DataFrame
        Columns :data:`REGIMEN_COLUMNS`, one row per ``(regimen, cohort)``,
        sorted deterministically.
    """
    from mypgx.config import rng as make_rng
    from mypgx.etl.build_warehouse import read_table
    from mypgx.polypharmacy.regimens import load_regimens
    from mypgx.simulation.monte_carlo import build_risk_loci, simulate_all_cohorts

    frequencies = read_table(cfg, "allele_frequencies")
    definitions = read_table(cfg, "cpic_allele_definitions")
    annotations = read_table(cfg, "gene_drug_annotations")

    loci = build_risk_loci(frequencies, definitions, annotations, cfg)
    cohorts = simulate_all_cohorts(cfg, loci)
    regimens = load_regimens(cfg=cfg)

    records: list[dict[str, object]] = []
    for regimen in sorted(regimens, key=lambda item: item.name):
        for cohort_name in cfg.cohorts:
            result = assess_regimen(
                regimen.drugs,
                cohorts[cohort_name],
                annotations,
                cfg,
                make_rng(cfg.seed),
            )
            records.append(
                {
                    "regimen": regimen.name,
                    "indication": regimen.indication,
                    "cohort": cohort_name,
                    "n_drugs": regimen.size,
                    "drugs": "|".join(regimen.drugs),
                    "p_at_least_one": result.p_at_least_one,
                    "ci_low": result.ci_low,
                    "ci_high": result.ci_high,
                    "ci_method": result.ci_method,
                    "p_naive_independent": result.p_naive_independent,
                    "p_analytic_union": result.p_analytic_union,
                    "correlation_correction": result.correlation_correction,
                    "correction_pct_of_naive": result.correction_pct_of_naive,
                    "expected_n_interactions": result.expected_n_interactions,
                    "shared_locus_groups": ";".join(
                        f"{locus}:{'+'.join(members)}"
                        for locus, members in result.shared_locus_groups.items()
                    ),
                    "shared_gene_groups": ";".join(
                        f"{gene}:{'+'.join(members)}"
                        for gene, members in result.shared_gene_groups.items()
                    ),
                    "gene_groups": ";".join(
                        f"{gene}:{'+'.join(members)}"
                        for gene, members in result.gene_groups.items()
                    ),
                    "n_drugs_with_evidence": regimen.size
                    - len(result.drugs_without_pgx_evidence),
                    "drugs_without_pgx_evidence": "|".join(
                        result.drugs_without_pgx_evidence
                    ),
                    "any_imputed_input": result.any_imputed_input,
                    "data_mode": cfg.data_mode,
                }
            )

    frame: pd.DataFrame = pd.DataFrame.from_records(
        records, columns=list(REGIMEN_COLUMNS)
    )
    logger.info(
        "Assessed %d regimen-cohort combinations (%d with a shared locus, "
        "%d with a shared gene)",
        len(frame),
        int((frame["shared_locus_groups"].astype(str) != "").sum()),
        int((frame["shared_gene_groups"].astype(str) != "").sum()),
    )
    ordered: pd.DataFrame = frame.sort_values(
        ["regimen", "cohort"], kind="stable"
    ).reset_index(drop=True)
    return ordered


def build(cfg: Config) -> dict[str, object]:
    """Run the Phase 4 stage and write its outputs.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    dict
        Summary counts and the elapsed time in milliseconds.
    """
    import time

    from mypgx.logging_utils import write_run_manifest
    from mypgx.polypharmacy.regimens import load_regimens, regimens_to_frame

    started = time.perf_counter()
    frame = assess_all_regimens(cfg)
    regimens = load_regimens(cfg=cfg)

    processed = cfg.path("data_processed")
    tables = cfg.path("tables")
    frame.to_parquet(
        processed / "polypharmacy_regimens.parquet", index=False, compression="snappy"
    )
    frame.to_csv(tables / "polypharmacy_regimens.csv", index=False, lineterminator="\n")
    regimens_to_frame(regimens).to_csv(
        tables / "regimens.csv", index=False, lineterminator="\n"
    )

    shared = frame.loc[frame["shared_locus_groups"].astype(str) != ""]
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    write_run_manifest(
        processed,
        stage="polypharmacy",
        config=cfg,
        inputs={
            "allele_frequencies": str(processed / "allele_frequencies.parquet"),
            "gene_drug_annotations": str(processed / "gene_drug_annotations.parquet"),
        },
        extra={
            "n_regimens": len(regimens),
            "n_rows": len(frame),
            "rows_with_shared_locus": len(shared),
            "max_correlation_correction": float(frame["correlation_correction"].max())
            if not frame.empty
            else 0.0,
            "elapsed_ms": elapsed_ms,
        },
    )

    return {
        "regimens": len(regimens),
        "cohorts": len(cfg.cohorts),
        "rows": len(frame),
        "rows_with_shared_locus": len(shared),
        "_elapsed_ms": elapsed_ms,
    }
