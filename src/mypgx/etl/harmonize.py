"""Join PharmGKB, CPIC and the frequency sources into the warehouse tables.

Two harmonisation decisions are made here and nowhere else.

**Evidence is flagged, never filtered.** Every annotation row survives into
``gene_drug_annotations`` carrying ``is_primary_evidence`` — PharmGKB level in
``{1A, 1B, 2A, 2B}`` *or* CPIC level in ``{A, B}``, both read from
``config.yaml``. The simulations consume only primary evidence; the ML layer
needs the levels 2A-4 rows as its negative class. Filtering here would quietly
make Phase 5 untrainable.

**Frequencies are harmonised then imputed, in that order.** All real
measurements are collected first, so that :func:`impute_missing_subpopulations`
can only ever fill a genuine gap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from mypgx.etl.load_allele_freq import impute_missing_subpopulations
from mypgx.etl.normalize_drugs import normalize_allele, normalize_gene_symbol
from mypgx.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config

__all__ = [
    "ANNOTATION_COLUMNS",
    "build_allele_frequency_table",
    "build_gene_drug_annotations",
    "normalize_seed_pairs",
    "unmapped_drugs",
]

logger = get_logger(__name__)

#: Canonical column order of ``gene_drug_annotations``, matching
#: :class:`~mypgx.schemas.GeneDrugAnnotationSchema`.
ANNOTATION_COLUMNS: tuple[str, ...] = (
    "gene", "drug", "variant", "rsid", "pharmgkb_level", "cpic_level",
    "phenotype_category", "is_primary_evidence", "has_fda_label_flag",
    # Phase 5 leakage-audit columns. Carried, never used by the primary model.
    "n_publications", "evidence_count",
    "source", "source_url", "retrieved_date",
)


def build_gene_drug_annotations(
    pharmgkb: pd.DataFrame,
    cpic: pd.DataFrame,
    drug_labels: pd.DataFrame,
    cfg: Config,
    *,
    retrieved_date: str,
) -> pd.DataFrame:
    """Join PharmGKB annotations to CPIC levels and regulator label flags.

    Rows are keyed on ``(gene, drug, variant)``. CPIC pairs that PharmGKB does
    not annotate are retained as rows with a null ``pharmgkb_level``: a CPIC
    level A pair is actionable whether or not PharmGKB has catalogued it, and
    dropping it would understate the screening case.

    Parameters
    ----------
    pharmgkb : pandas.DataFrame
        Output of :func:`~mypgx.etl.load_pharmgkb.load_clinical_annotations`.
    cpic : pandas.DataFrame
        Output of :func:`~mypgx.etl.load_cpic.load_gene_drug_pairs`.
    drug_labels : pandas.DataFrame
        Output of :func:`~mypgx.etl.load_pharmgkb.load_drug_labels`.
    cfg : Config
        Active configuration, for the primary-evidence level lists.
    retrieved_date : str
        ISO-8601 date to stamp on rows whose source file carries no per-row date.

    Returns
    -------
    pandas.DataFrame
        Frame with :data:`ANNOTATION_COLUMNS`, sorted by
        ``(gene, drug, variant)``.
    """
    pharmgkb_levels = {str(level) for level in cfg.get("evidence.pharmgkb_levels_primary")}
    cpic_levels = {str(level) for level in cfg.get("evidence.cpic_levels_primary")}

    cpic_lookup = (
        cpic.loc[:, ["gene", "drug", "cpic_level", "guideline_url"]]
        .drop_duplicates(subset=["gene", "drug"], keep="first")
        .set_index(["gene", "drug"])
    )
    label_flags = (
        drug_labels.groupby("drug", sort=True)["has_fda_label_flag"].any()
        if not drug_labels.empty
        else pd.Series(dtype=bool)
    )

    records: list[dict[str, object]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for row in pharmgkb.itertuples(index=False):
        key = (row.gene, row.drug)
        cpic_level = ""
        guideline = ""
        if key in cpic_lookup.index:
            matched = cpic_lookup.loc[key]
            cpic_level = str(matched["cpic_level"] or "")
            guideline = str(matched["guideline_url"] or "")
        records.append(
            {
                "gene": row.gene,
                "drug": row.drug,
                "variant": row.variant,
                "rsid": row.rsid,
                "pharmgkb_level": row.pharmgkb_level or None,
                "cpic_level": cpic_level or None,
                "phenotype_category": row.phenotype_category,
                "is_primary_evidence": (
                    row.pharmgkb_level in pharmgkb_levels or cpic_level in cpic_levels
                ),
                "has_fda_label_flag": bool(label_flags.get(row.drug, False)),
                "n_publications": row.n_publications,
                "evidence_count": row.evidence_count,
                "source": "PharmGKB",
                "source_url": row.source_url or guideline or None,
                "retrieved_date": retrieved_date,
            }
        )
        seen_pairs.add((str(row.gene), str(row.drug)))

    # CPIC-only pairs: actionable on CPIC's assignment even without a PharmGKB
    # clinical annotation.
    for row in cpic.itertuples(index=False):
        if (str(row.gene), str(row.drug)) in seen_pairs:
            continue
        seen_pairs.add((str(row.gene), str(row.drug)))
        records.append(
            {
                "gene": row.gene,
                "drug": row.drug,
                "variant": "",
                "rsid": None,
                "pharmgkb_level": row.cpic_pharmgkb_level or None,
                "cpic_level": row.cpic_level or None,
                "phenotype_category": "other",
                "is_primary_evidence": (
                    row.cpic_level in cpic_levels
                    or row.cpic_pharmgkb_level in pharmgkb_levels
                ),
                "has_fda_label_flag": bool(label_flags.get(row.drug, False)),
                # No PharmGKB clinical annotation behind a CPIC-only pair, so
                # there is no publication count to report. Null, never zero: a
                # zero would assert "no supporting publications", which is a
                # different and false claim.
                "n_publications": None,
                "evidence_count": None,
                "source": "CPIC",
                "source_url": row.guideline_url or None,
                "retrieved_date": retrieved_date,
            }
        )

    frame = pd.DataFrame.from_records(records, columns=list(ANNOTATION_COLUMNS))
    frame = frame.astype(
        {
            "gene": "string",
            "drug": "string",
            "variant": "string",
            "rsid": "string",
            "pharmgkb_level": "string",
            "cpic_level": "string",
            "phenotype_category": "string",
            "is_primary_evidence": "boolean",
            "has_fda_label_flag": "boolean",
            "n_publications": "Int64",
            "evidence_count": "Int64",
            "source": "string",
            "source_url": "string",
            "retrieved_date": "string",
        }
    )
    frame = frame.drop_duplicates(subset=["gene", "drug", "variant"], keep="first")
    logger.info(
        "Built %d gene-drug annotations (%d primary evidence)",
        len(frame),
        int(frame["is_primary_evidence"].sum()),
    )
    ordered: pd.DataFrame = frame.sort_values(
        ["gene", "drug", "variant"], kind="stable"
    ).reset_index(drop=True)
    return ordered


def build_allele_frequency_table(
    afnd: pd.DataFrame,
    gnomad: pd.DataFrame,
    cpic_frequencies: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    """Combine the three frequency sources, then impute missing sub-populations.

    Source precedence when the same ``(gene, allele, population)`` appears more
    than once: AFND (a named Malaysian sample set) over gnomAD (a continental
    group) over CPIC (a biogeographic aggregate). Measured rows always beat
    imputed ones regardless of source.

    Parameters
    ----------
    afnd, gnomad, cpic_frequencies : pandas.DataFrame
        Harmonised frames from the frequency loaders.
    cfg : Config
        Active configuration.

    Returns
    -------
    pandas.DataFrame
        The harmonised frequency table, imputation included. Validated against
        :class:`~mypgx.schemas.AlleleFrequencySchema` by the caller.
    """
    frames = [f for f in (afnd, gnomad, cpic_frequencies) if not f.empty]
    if not frames:
        return afnd
    combined = pd.concat(frames, ignore_index=True)

    # Deterministic precedence: rank sources, prefer measured over imputed, then
    # keep the first row per (gene, allele, population).
    precedence = {"AFND": 0, "gnomAD": 1, "CPIC": 2, "SYNTHETIC_SAMPLE": 3}
    combined["_source_rank"] = combined["source"].map(precedence).fillna(9).astype(int)
    combined["_imputed_rank"] = combined["is_imputed"].fillna(True).astype(int)
    combined = combined.sort_values(
        ["gene", "allele", "population", "_imputed_rank", "_source_rank", "cohort_label"],
        kind="stable",
    )
    before = len(combined)
    combined = combined.drop_duplicates(
        subset=["gene", "allele", "population"], keep="first"
    ).drop(columns=["_source_rank", "_imputed_rank"])
    if before != len(combined):
        logger.info(
            "Resolved %d duplicate (gene, allele, population) frequency rows by "
            "source precedence",
            before - len(combined),
        )

    result = impute_missing_subpopulations(combined.reset_index(drop=True), cfg)
    logger.info(
        "Allele frequency table: %d rows, %d imputed",
        len(result),
        int(result["is_imputed"].fillna(False).sum()),
    )
    return result


def normalize_seed_pairs(seed: pd.DataFrame) -> pd.DataFrame:
    """Normalise the committed seed table's join keys.

    Parameters
    ----------
    seed : pandas.DataFrame
        Contents of ``data/seed/seed_gene_drug_pairs.csv``.

    Returns
    -------
    pandas.DataFrame
        Same rows with ``gene`` normalised to HGNC form and an added
        ``alleles_normalized`` column holding pipe-separated normalised alleles,
        so the seed table joins to ``allele_frequencies`` on ``(gene, allele)``.
    """
    result = seed.copy()
    result["gene"] = result["gene"].map(normalize_gene_symbol)
    result["alleles_normalized"] = [
        "|".join(
            normalize_allele(allele, gene)
            for allele in str(alleles).split("|")
            if allele.strip()
        )
        for alleles, gene in zip(result["alleles"], result["gene"], strict=True)
    ]
    ordered: pd.DataFrame = result.sort_values(
        ["drug", "gene"], kind="stable"
    ).reset_index(drop=True)
    return ordered


def unmapped_drugs(vocabulary: pd.DataFrame) -> pd.DataFrame:
    """Select the vocabulary rows that failed to map, for review.

    Parameters
    ----------
    vocabulary : pandas.DataFrame
        Output of :func:`~mypgx.etl.normalize_drugs.map_to_vocabulary`.

    Returns
    -------
    pandas.DataFrame
        Unmatched rows with ``raw_name`` and the normalised form that was tried.
        Written to ``outputs/tables/unmapped_drugs.csv`` rather than dropped:
        a drug that fails to map becomes a missing risk estimate that looks
        exactly like a zero.
    """
    unmatched = vocabulary.loc[~vocabulary["matched"].astype(bool)]
    report: pd.DataFrame = (
        unmatched.loc[:, ["raw_name", "generic_name"]]
        .rename(columns={"generic_name": "normalized_name"})
        .sort_values("raw_name", kind="stable")
        .reset_index(drop=True)
    )
    return report
