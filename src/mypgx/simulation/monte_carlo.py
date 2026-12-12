"""Monte Carlo synthetic cohort simulation, one cohort per ethnic group.

Draws ``n_patients`` independent genotypes per risk locus from the
Hardy-Weinberg expectation for that cohort. The cohorts exist for one reason the
analytic formulas cannot serve: Phase 4 must count a patient **once** when
several of their drugs depend on the same gene, which requires patient-level
genotypes rather than marginal probabilities.

Two structural decisions are made here.

**The simulation unit is a risk locus, not a gene.** For the cytochrome genes a
locus is the whole gene, with its no-function alleles collapsed into one
functional class — standard for phenotype-level pharmacogenomic risk. For HLA-B
each risk allele is its **own** locus, because the clinical association is
allele-specific: a patient carrying ``HLA-B*58:01`` is at risk from allopurinol
but not from carbamazepine. Pooling HLA-B alleles into one gene-level frequency
would attribute carbamazepine risk to allopurinol carriers and vice versa.

**Actionable risk is binary per patient.** Under ``additive_intermediate`` the
configured ``intermediate_weight`` is interpreted as the probability that an
intermediate metaboliser's genotype is clinically actionable, realised as an
explicit seeded Bernoulli draw. Carrying a fractional risk per patient would
make "count each patient at most once" meaningless in Phase 4. The resulting
cohort rate converges to the analytic ``q**2 + w * 2pq``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from mypgx.constants import GenotypeCode, RiskModel, VariantFunction
from mypgx.logging_utils import get_logger
from mypgx.simulation.hardy_weinberg import (
    combined_lof_frequency,
    hwe_genotype_frequencies,
    risk_probability,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config

__all__ = [
    "LOCUS_COLUMNS",
    "CohortSimulationResult",
    "build_risk_loci",
    "drug_locus_map",
    "drug_risk_rates",
    "simulate_all_cohorts",
    "simulate_cohort",
]

logger = get_logger(__name__)

#: CPIC allele functions that place an allele in the actionable risk class.
#: ``increased`` is deliberately excluded: CYP2C19*17 moves metabolism in the
#: opposite direction, and summing it into q_LoF would inflate poor-metaboliser
#: prevalence with rapid metabolisers.
RISK_ALLELE_FUNCTIONS: frozenset[str] = frozenset(
    {VariantFunction.NO_FUNCTION.value, VariantFunction.DECREASED.value}
)

#: Canonical column order of the risk-locus table.
LOCUS_COLUMNS: tuple[str, ...] = (
    "locus", "gene", "population", "alleles", "n_alleles", "q_lof", "risk_model",
    "any_imputed_input", "n_source_2n",
)


@dataclass
class CohortSimulationResult:
    """One simulated cohort.

    Attributes
    ----------
    cohort : str
        Cohort name, e.g. ``"malay"``.
    n_patients : int
        Number of synthetic patients drawn.
    genotypes : pandas.DataFrame
        One row per synthetic patient, one ``int8`` column per risk locus,
        coded by :class:`~mypgx.constants.GenotypeCode` (0 wild type,
        1 heterozygous, 2 homozygous variant).
    actionable : pandas.DataFrame
        Same shape, boolean: whether that patient's genotype at that locus is
        clinically actionable under the locus's risk model.
    locus_risk_rates : pandas.DataFrame
        Per locus: the analytic and simulated risk probabilities, the
        contributing alleles, and the provenance flags.
    seed : int
        Seed used, recorded so a result can be reproduced exactly.

    Notes
    -----
    There is no patient identifier column and never will be. The system outputs
    population statistical probabilities and holds nothing that could be read as
    an individual genetic diagnosis; ``tests/test_monte_carlo.py`` asserts this.
    """

    cohort: str
    n_patients: int
    genotypes: pd.DataFrame
    actionable: pd.DataFrame
    locus_risk_rates: pd.DataFrame
    seed: int
    loci: tuple[str, ...] = field(default=())

    def risk_rate(self, locus: str) -> float:
        """Simulated fraction of the cohort at actionable risk at one locus.

        Parameters
        ----------
        locus : str
            Risk locus key.

        Returns
        -------
        float
            Fraction in ``[0, 1]``.

        Raises
        ------
        KeyError
            If the locus was not simulated.
        """
        if locus not in self.actionable.columns:
            raise KeyError(
                f"Locus {locus!r} was not simulated for cohort {self.cohort!r}. "
                f"Available: {sorted(self.actionable.columns)}"
            )
        return float(self.actionable[locus].to_numpy().mean())

    def any_actionable(self, loci: Sequence[str]) -> np.ndarray:
        """Per-patient indicator of actionable risk at **any** of ``loci``.

        This is the primitive the polypharmacy engine is built on: it counts a
        patient once however many of the listed loci they carry risk at.

        Parameters
        ----------
        loci : sequence of str
            Risk locus keys.

        Returns
        -------
        numpy.ndarray
            Boolean array of length ``n_patients``. An empty ``loci`` gives an
            all-``False`` array, so a regimen with no pharmacogenomic evidence
            contributes zero risk rather than raising.
        """
        known = [locus for locus in loci if locus in self.actionable.columns]
        if not known:
            return np.zeros(self.n_patients, dtype=bool)
        flags: np.ndarray = self.actionable.loc[:, known].to_numpy().any(axis=1)
        return flags


def build_risk_loci(
    freqs: pd.DataFrame,
    allele_definitions: pd.DataFrame,
    pairs: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    """Derive the risk-locus table from frequencies, allele functions and pairs.

    Parameters
    ----------
    freqs : pandas.DataFrame
        The harmonised ``allele_frequencies`` table.
    allele_definitions : pandas.DataFrame
        CPIC allele definitions, supplying ``allele_function`` per allele.
    pairs : pandas.DataFrame
        ``gene_drug_annotations``; HLA risk alleles are taken from the
        ``variant`` column of its primary-evidence rows, because HLA risk is
        allele-specific and CPIC assigns these alleles no functional status.
    cfg : Config
        Active configuration, for the gene list and per-gene risk models.

    Returns
    -------
    pandas.DataFrame
        Columns :data:`LOCUS_COLUMNS`, one row per ``(locus, population)``,
        sorted deterministically. ``q_lof`` is the combined risk allele
        frequency; ``n_source_2n`` is the **smallest** contributing sample size,
        which is the conservative choice for propagating sampling uncertainty.

    Notes
    -----
    A locus with ``q_lof == 0`` for a cohort is retained rather than dropped, so
    that a genuine "no risk alleles recorded" is visible in the output instead
    of the locus silently disappearing.
    """
    genes = set(cfg.genes)
    risk_models = cfg.gene_risk_models

    functional = allele_definitions.loc[
        allele_definitions["allele_function"].isin(RISK_ALLELE_FUNCTIONS)
    ]
    # Match on allele name or rsID: gnomAD and CPIC name the same variant
    # differently at non-star loci, and matching on only one of them would
    # silently drop a locus.
    risk_alleles: dict[str, set[str]] = {}
    for row in functional.itertuples(index=False):
        if str(row.gene) not in genes:
            continue
        keys = risk_alleles.setdefault(str(row.gene), set())
        keys.add(str(row.allele))
        if row.rsid is not None and not pd.isna(row.rsid):
            keys.add(str(row.rsid))

    hla_alleles: dict[str, set[str]] = {}
    primary = pairs.loc[pairs["is_primary_evidence"].astype("boolean").fillna(False)]
    for row in primary.itertuples(index=False):
        gene = str(row.gene)
        if gene not in genes or not gene.startswith("HLA"):
            continue
        variant = str(row.variant or "").strip()
        if variant:
            hla_alleles.setdefault(gene, set()).add(variant)

    records: list[dict[str, object]] = []
    for gene in sorted(genes):
        model = risk_models.get(gene)
        if model is None:
            raise KeyError(
                f"No risk model configured for gene {gene!r}. Add it under "
                "config.yaml:simulation.risk_models; defaulting would silently "
                "pick the wrong genetic model."
            )
        gene_freqs = freqs.loc[freqs["gene"] == gene]
        if gene_freqs.empty:
            logger.warning("No allele frequencies for gene %s; locus skipped", gene)
            continue

        if gene.startswith("HLA"):
            # One locus per risk allele: HLA associations are allele-specific.
            locus_specs: list[tuple[str, tuple[str, ...]]] = [
                (allele, (allele,)) for allele in sorted(hla_alleles.get(gene, set()))
            ]
            if not locus_specs:
                logger.warning(
                    "No primary-evidence HLA risk alleles found for %s; locus skipped",
                    gene,
                )
                continue
        else:
            selected = sorted(risk_alleles.get(gene, set()))
            if not selected:
                logger.warning("No risk alleles defined for gene %s; locus skipped", gene)
                continue
            locus_specs = [(gene, tuple(selected))]

        for locus_key, wanted in locus_specs:
            for population in sorted(gene_freqs["population"].dropna().unique()):
                subset = gene_freqs.loc[
                    (gene_freqs["population"] == population)
                    & (
                        gene_freqs["allele"].isin(wanted)
                        | gene_freqs["rsid"].isin(wanted)
                    )
                ]
                contributing = {
                    str(row.allele): float(row.frequency)
                    for row in subset.itertuples(index=False)
                }
                sizes = subset["sample_size_2n"].dropna()
                records.append(
                    {
                        "locus": locus_key,
                        "gene": gene,
                        "population": str(population),
                        "alleles": "|".join(sorted(contributing)),
                        "n_alleles": len(contributing),
                        "q_lof": combined_lof_frequency(contributing),
                        "risk_model": model,
                        "any_imputed_input": bool(
                            subset["is_imputed"].astype("boolean").fillna(True).any()
                        )
                        if not subset.empty
                        else True,
                        "n_source_2n": int(sizes.min()) if not sizes.empty else None,
                    }
                )

    frame: pd.DataFrame = pd.DataFrame.from_records(
        records, columns=list(LOCUS_COLUMNS)
    )
    if frame.empty:  # pragma: no cover - defensive
        return frame
    frame = frame.astype({"n_source_2n": "Int64", "any_imputed_input": "boolean"})
    logger.info(
        "Built %d risk-locus rows across %d loci",
        len(frame),
        frame["locus"].nunique(),
    )
    ordered: pd.DataFrame = frame.sort_values(
        ["locus", "population"], kind="stable"
    ).reset_index(drop=True)
    return ordered


def simulate_cohort(
    freqs: pd.DataFrame,
    cohort: str,
    n_patients: int,
    gene_risk_models: Mapping[str, str],
    rng: np.random.Generator,
    *,
    intermediate_weight: float = 0.5,
    seed: int = -1,
) -> CohortSimulationResult:
    """Draw ``n_patients`` independent genotypes per locus for one cohort.

    Parameters
    ----------
    freqs : pandas.DataFrame
        The **risk-locus** table from :func:`build_risk_loci`, not the raw
        allele frequency table.
    cohort : str
        Cohort to simulate; rows for other populations are ignored.
    n_patients : int
        Number of synthetic patients. Must be positive.
    gene_risk_models : mapping of str to str
        Gene symbol to risk model name, from ``cfg.gene_risk_models``.
    rng : numpy.random.Generator
        Seeded generator. Every draw comes from this generator, so the result is
        reproducible from the seed alone.
    intermediate_weight : float, optional
        Probability that a heterozygote is actionable under
        ``additive_intermediate``. Default 0.5.
    seed : int, optional
        Seed to record on the result, for provenance. Passed explicitly rather
        than read back off ``rng``: a generator seeded from a sequence has a
        list-valued entropy, so introspection is not a reliable way to recover
        "the seed" and would misreport it.

    Returns
    -------
    CohortSimulationResult
        Genotype codes, per-patient actionable flags and per-locus rates.

    Raises
    ------
    ValueError
        If ``n_patients`` is not positive, or the cohort has no loci.

    Notes
    -----
    Genotypes are drawn as ``Binomial(2, q)``, which **is** the Hardy-Weinberg
    multinomial: two independent haplotypes each carry the risk allele with
    probability ``q``, giving ``p**2``, ``2pq`` and ``q**2`` exactly. Drawing
    from an explicit three-way probability vector would be equivalent but
    sensitive to that vector not summing to 1 in floating point.

    Stored as ``int8`` categorical codes, so 100,000 patients across a handful
    of loci costs well under a megabyte.
    """
    if n_patients <= 0:
        raise ValueError(f"n_patients must be positive, got {n_patients}")

    subset = freqs.loc[freqs["population"] == cohort].sort_values("locus", kind="stable")
    if subset.empty:
        raise ValueError(
            f"No risk loci for cohort {cohort!r}. Available cohorts: "
            f"{sorted(freqs['population'].dropna().unique())}"
        )

    genotype_columns: dict[str, np.ndarray] = {}
    actionable_columns: dict[str, np.ndarray] = {}
    rate_records: list[dict[str, object]] = []

    for row in subset.itertuples(index=False):
        locus = str(row.locus)
        gene = str(row.gene)
        model_name = gene_risk_models.get(gene, str(row.risk_model))
        q = float(row.q_lof)

        genotypes = rng.binomial(2, q, size=n_patients).astype(np.int8)
        model = RiskModel(model_name)
        if model is RiskModel.RECESSIVE:
            flags = genotypes == GenotypeCode.HOMOZYGOUS_VARIANT
        elif model is RiskModel.DOMINANT_CARRIER:
            flags = genotypes >= GenotypeCode.HETEROZYGOUS
        else:
            # The intermediate weight is a per-patient probability, realised as
            # a seeded Bernoulli draw so that patient-level risk stays binary.
            heterozygous = genotypes == GenotypeCode.HETEROZYGOUS
            draws = rng.random(n_patients) < intermediate_weight
            flags = (genotypes == GenotypeCode.HOMOZYGOUS_VARIANT) | (
                heterozygous & draws
            )

        genotype_columns[locus] = genotypes
        actionable_columns[locus] = flags

        p_sq, two_pq, q_sq = hwe_genotype_frequencies(q)
        rate_records.append(
            {
                "cohort": cohort,
                "locus": locus,
                "gene": gene,
                "risk_model": model_name,
                "q_lof": q,
                "alleles": row.alleles,
                "p_wildtype": p_sq,
                "p_heterozygous": two_pq,
                "p_homozygous_variant": q_sq,
                "analytic_risk_prob": risk_probability(q, model_name, intermediate_weight),
                "simulated_risk_prob": float(flags.mean()),
                "n_at_risk": int(flags.sum()),
                "n_patients": n_patients,
                "any_imputed_input": bool(row.any_imputed_input),
                "n_source_2n": row.n_source_2n,
            }
        )

    genotypes_frame = pd.DataFrame(genotype_columns, dtype=np.int8)
    actionable_frame = pd.DataFrame(actionable_columns, dtype=bool)
    rates = pd.DataFrame.from_records(rate_records).sort_values(
        "locus", kind="stable"
    ).reset_index(drop=True)

    return CohortSimulationResult(
        cohort=cohort,
        n_patients=n_patients,
        genotypes=genotypes_frame,
        actionable=actionable_frame,
        locus_risk_rates=rates,
        seed=seed,
        loci=tuple(genotypes_frame.columns),
    )


def simulate_all_cohorts(
    cfg: Config, freqs: pd.DataFrame
) -> dict[str, CohortSimulationResult]:
    """Simulate every configured cohort with a deterministic per-cohort stream.

    Parameters
    ----------
    cfg : Config
        Active configuration.
    freqs : pandas.DataFrame
        The risk-locus table from :func:`build_risk_loci`.

    Returns
    -------
    dict of str to CohortSimulationResult
        Keyed by cohort name, in configuration order.

    Notes
    -----
    Each cohort gets its own generator seeded from ``[cfg.seed, index]``, where
    ``index`` is the cohort's position in the configured list. Reusing one
    generator across cohorts would make every cohort's draws depend on how many
    loci the previous cohort had, so adding a gene would silently change an
    unrelated cohort's numbers.
    """
    n_patients = int(cfg.get("simulation.n_patients_per_cohort"))
    weight = float(cfg.get("simulation.intermediate_weight"))
    models = cfg.gene_risk_models

    results: dict[str, CohortSimulationResult] = {}
    for index, cohort in enumerate(cfg.cohorts):
        generator = np.random.default_rng([cfg.seed, index])
        result = simulate_cohort(
            freqs,
            cohort,
            n_patients,
            models,
            generator,
            intermediate_weight=weight,
            seed=cfg.seed,
        )
        results[cohort] = result
        logger.info(
            "Simulated cohort %s: %d patients x %d loci",
            cohort,
            n_patients,
            len(result.loci),
        )
    return results


def drug_locus_map(pairs: pd.DataFrame, loci: Sequence[str]) -> dict[str, list[str]]:
    """Resolve each drug to the risk loci it depends on.

    Parameters
    ----------
    pairs : pandas.DataFrame
        ``gene_drug_annotations``; only primary-evidence rows are used, because
        the simulation layer is anchored on PharmGKB 1A/1B/2A/2B and CPIC A/B.
    loci : sequence of str
        Locus keys that were actually simulated.

    Returns
    -------
    dict of str to list of str
        Drug (normalised generic name) to sorted locus keys. Drugs whose genes
        were not simulated map to an empty list rather than being omitted, so a
        caller can tell "no pharmacogenomic evidence" apart from "drug unknown".
    """
    available = set(loci)
    mapping: dict[str, list[str]] = {}
    primary = pairs.loc[pairs["is_primary_evidence"].astype("boolean").fillna(False)]

    for row in primary.itertuples(index=False):
        drug = str(row.drug)
        gene = str(row.gene)
        variant = str(row.variant or "").strip()
        resolved = mapping.setdefault(drug, [])
        # HLA risk is allele-specific, so the locus is the variant itself;
        # elsewhere the whole gene is one functional class.
        candidate = variant if gene.startswith("HLA") and variant in available else gene
        if candidate in available and candidate not in resolved:
            resolved.append(candidate)

    return {drug: sorted(found) for drug, found in sorted(mapping.items())}


def drug_risk_rates(result: CohortSimulationResult, pairs: pd.DataFrame) -> pd.DataFrame:
    """Per drug, the fraction of the cohort carrying actionable risk for it.

    Parameters
    ----------
    result : CohortSimulationResult
        A simulated cohort.
    pairs : pandas.DataFrame
        ``gene_drug_annotations``.

    Returns
    -------
    pandas.DataFrame
        Columns: ``cohort``, ``drug``, ``loci``, ``n_loci``, ``risk_prob``,
        ``n_at_risk``, ``n_patients``, ``any_imputed_input``. One row per drug,
        sorted by drug.

    Notes
    -----
    A drug resolving to several loci (warfarin, via ``VKORC1`` and ``CYP2C9``)
    is counted **empirically**: a patient at risk at either locus is counted
    once. Multiplying the two marginal probabilities would double-count the
    overlap.
    """
    mapping = drug_locus_map(pairs, result.loci)
    imputed_by_locus = dict(
        zip(
            result.locus_risk_rates["locus"],
            result.locus_risk_rates["any_imputed_input"],
            strict=True,
        )
    )

    records: list[dict[str, object]] = []
    for drug, loci in mapping.items():
        flags = result.any_actionable(loci)
        records.append(
            {
                "cohort": result.cohort,
                "drug": drug,
                "loci": "|".join(loci),
                "n_loci": len(loci),
                "risk_prob": float(flags.mean()),
                "n_at_risk": int(flags.sum()),
                "n_patients": result.n_patients,
                "any_imputed_input": bool(
                    any(imputed_by_locus.get(locus, True) for locus in loci)
                )
                if loci
                else True,
            }
        )

    frame = pd.DataFrame.from_records(
        records,
        columns=[
            "cohort", "drug", "loci", "n_loci", "risk_prob", "n_at_risk",
            "n_patients", "any_imputed_input",
        ],
    )
    ordered: pd.DataFrame = frame.sort_values("drug", kind="stable").reset_index(
        drop=True
    )
    return ordered
