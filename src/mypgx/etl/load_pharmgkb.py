"""Load PharmGKB clinical annotations, allele annotations and drug labels.

Reads files already on disk — see ``data/raw/README.md``. Every loader returns a
snake_case frame with normalised join keys and the provenance columns attached
from ``provenance.csv``, so that no downstream stage has to guess where a row
came from.

**All evidence levels are retained.** Filtering to primary evidence happens once,
in :mod:`mypgx.etl.harmonize`, as a boolean column: the simulations use only
primary evidence, while the ML layer needs levels 2A-4 as its negative class.
Dropping them here would make the classifier impossible to train.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mypgx.constants import PhenotypeCategory
from mypgx.etl.normalize_drugs import (
    normalize_gene_symbol,
    normalize_rsid,
    parse_int,
    split_combination,
)
from mypgx.logging_utils import get_logger

__all__ = [
    "LABEL_TESTING_FLAGS",
    "load_clinical_ann_alleles",
    "load_clinical_annotations",
    "load_drug_labels",
    "map_phenotype_category",
]

logger = get_logger(__name__)

#: ``Testing Level`` values on a regulator label that constitute a dosing or
#: testing requirement or recommendation. Phase 5's actionability label treats
#: any of these as sufficient evidence on its own.
LABEL_TESTING_FLAGS: frozenset[str] = frozenset(
    {"testing required", "testing recommended", "actionable pgx"}
)

#: PharmGKB phenotype category strings mapped onto the project's closed
#: vocabulary. Unrecognised values fall through to ``other`` rather than
#: creating a new category by typo.
_PHENOTYPE_MAP: dict[str, PhenotypeCategory] = {
    "toxicity": PhenotypeCategory.TOXICITY,
    "toxicity/adr": PhenotypeCategory.TOXICITY,
    "efficacy": PhenotypeCategory.EFFICACY,
    "dosage": PhenotypeCategory.DOSAGE,
    "metabolism/pk": PhenotypeCategory.METABOLISM_PK,
    "metabolism/pharmacokinetics": PhenotypeCategory.METABOLISM_PK,
    "pk": PhenotypeCategory.METABOLISM_PK,
    "other": PhenotypeCategory.OTHER,
}

#: Characters PharmGKB uses to pack several drugs or genes into one cell.
_MULTI_VALUE_SEPARATORS = (";", ",")


def map_phenotype_category(raw: object) -> str:
    """Map a PharmGKB phenotype category onto the project's vocabulary.

    Parameters
    ----------
    raw : object
        Source value, e.g. ``"Toxicity"`` or ``"Metabolism/PK"``. Missing values
        are accepted.

    Returns
    -------
    str
        One of the :class:`~mypgx.constants.PhenotypeCategory` values.
    """
    if raw is None or pd.isna(raw):
        return PhenotypeCategory.OTHER.value
    key = str(raw).strip().lower()
    return _PHENOTYPE_MAP.get(key, PhenotypeCategory.OTHER).value


def _split_multi_value(raw: object) -> list[str]:
    """Split a PharmGKB multi-value cell into its parts.

    Parameters
    ----------
    raw : object
        Cell contents, possibly ``"drug a;drug b"``.

    Returns
    -------
    list of str
        Stripped non-empty parts, or an empty list for a missing cell.
    """
    if raw is None or pd.isna(raw):
        return []
    text = str(raw)
    for separator in _MULTI_VALUE_SEPARATORS[1:]:
        text = text.replace(separator, _MULTI_VALUE_SEPARATORS[0])
    return [part.strip() for part in text.split(_MULTI_VALUE_SEPARATORS[0]) if part.strip()]


def _first_gene(raw: object) -> str:
    """Return the first normalised gene symbol from a multi-gene cell.

    PharmGKB occasionally lists several genes for one annotation. The project
    models a variant-drug pair at a single locus, so the first symbol is taken
    and the behaviour is documented rather than silently averaged.

    Parameters
    ----------
    raw : object
        Gene cell contents.

    Returns
    -------
    str
        Normalised HGNC symbol, or ``""`` when absent.
    """
    parts = _split_multi_value(raw)
    return normalize_gene_symbol(parts[0]) if parts else ""


def load_clinical_annotations(path: Path) -> pd.DataFrame:
    """Load ``clinical_annotations.tsv`` into one row per annotation-drug pair.

    PharmGKB packs several drugs into one ``Drug(s)`` cell, and combination
    products into one drug name. Both are expanded here, so that the unit of
    analysis downstream is a single variant-drug pair.

    Parameters
    ----------
    path : Path
        Path to the TSV.

    Returns
    -------
    pandas.DataFrame
        Columns: ``clinical_annotation_id``, ``gene``, ``variant``, ``rsid``,
        ``drug`` (normalised generic), ``drug_raw`` (verbatim source spelling),
        ``pharmgkb_level``, ``phenotype_category``, ``n_publications``,
        ``evidence_count``, ``phenotypes``, ``source_url``. Sorted by
        ``(clinical_annotation_id, drug)`` for byte-stable output.

    Notes
    -----
    ``n_publications`` is retained for the Phase 5 **leakage audit model only**.
    PharmGKB's level of evidence is partly a function of publication count, so
    this column is a proxy for the label.
    """
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=True)
    records: list[dict[str, object]] = []

    # to_dict("records") rather than itertuples: itertuples renames any column
    # whose header is not a valid identifier ("Allele Frequency") to a
    # positional "_3", so lookups by the publisher's own header silently return
    # None and every field comes out empty.
    for values in frame.to_dict("records"):
        gene = _first_gene(values.get("Gene"))
        variant = str(values.get("Variant/Haplotypes") or "").strip()
        for drug_raw in _split_multi_value(values.get("Drug(s)")):
            for component in split_combination(drug_raw) or [""]:
                if not component:
                    continue
                records.append(
                    {
                        "clinical_annotation_id": str(
                            values.get("Clinical Annotation ID") or ""
                        ),
                        "gene": gene,
                        "variant": variant,
                        "rsid": normalize_rsid(variant),
                        "drug": component,
                        "drug_raw": drug_raw,
                        "pharmgkb_level": str(values.get("Level of Evidence") or "").strip(),
                        "phenotype_category": map_phenotype_category(
                            values.get("Phenotype Category")
                        ),
                        "n_publications": parse_int(values.get("PMID Count")),
                        "evidence_count": parse_int(values.get("Evidence Count")),
                        "phenotypes": str(values.get("Phenotype(s)") or ""),
                        "source_url": str(values.get("URL") or ""),
                    }
                )

    result = pd.DataFrame.from_records(
        records,
        columns=[
            "clinical_annotation_id", "gene", "variant", "rsid", "drug", "drug_raw",
            "pharmgkb_level", "phenotype_category", "n_publications", "evidence_count",
            "phenotypes", "source_url",
        ],
    )
    logger.info("Loaded %d PharmGKB clinical annotation rows from %s", len(result), path.name)
    ordered: pd.DataFrame = result.sort_values(
        ["clinical_annotation_id", "drug"], kind="stable"
    ).reset_index(drop=True)
    return ordered


def load_clinical_ann_alleles(path: Path) -> pd.DataFrame:
    """Load ``clinical_ann_alleles.tsv``: per-genotype annotation text.

    Parameters
    ----------
    path : Path
        Path to the TSV.

    Returns
    -------
    pandas.DataFrame
        Columns: ``clinical_annotation_id``, ``genotype_allele``,
        ``annotation_text``, ``allele_function``. Sorted for stability.
    """
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=True)
    result = pd.DataFrame(
        {
            "clinical_annotation_id": frame["Clinical Annotation ID"].fillna("").astype(str),
            "genotype_allele": frame["Genotype/Allele"].fillna("").astype(str),
            "annotation_text": frame.get(
                "Annotation Text", pd.Series(dtype=str)
            ).reindex(frame.index).fillna("").astype(str),
            "allele_function": (
                frame.get("Allele Function", pd.Series(dtype=str))
                .reindex(frame.index)
                .fillna("unknown")
                .astype(str)
                .str.strip()
                .str.lower()
            ),
        }
    )
    logger.info("Loaded %d PharmGKB allele annotation rows from %s", len(result), path.name)
    ordered: pd.DataFrame = result.sort_values(
        ["clinical_annotation_id", "genotype_allele"], kind="stable"
    ).reset_index(drop=True)
    return ordered


def load_drug_labels(path: Path) -> pd.DataFrame:
    """Load ``drugLabels.tsv`` into one row per label-drug pair.

    Parameters
    ----------
    path : Path
        Path to the TSV.

    Returns
    -------
    pandas.DataFrame
        Columns: ``label_id``, ``label_name``, ``label_source``, ``drug``,
        ``drug_raw``, ``testing_level``, ``biomarker_flag``,
        ``has_dosing_info``, ``has_fda_label_flag``, ``genes``. Sorted by
        ``(drug, label_id)``.

    Notes
    -----
    ``has_fda_label_flag`` is ``True`` when ``testing_level`` is one of
    :data:`LABEL_TESTING_FLAGS`. Phase 5 uses it to construct the actionability
    label, which makes it a **leakage-audit-only feature** — it must not appear
    in the primary model's feature matrix.
    """
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=True)
    records: list[dict[str, object]] = []

    for values in frame.to_dict("records"):
        testing_level = str(values.get("Testing Level") or "").strip()
        has_flag = testing_level.lower() in LABEL_TESTING_FLAGS
        dosing = str(values.get("Has Dosing Info") or "").strip().lower() in {
            "true", "yes", "y", "1"
        }
        for drug_raw in _split_multi_value(values.get("Chemicals")):
            for component in split_combination(drug_raw):
                records.append(
                    {
                        "label_id": str(values.get("PharmGKB ID") or ""),
                        "label_name": str(values.get("Name") or ""),
                        "label_source": str(values.get("Source") or ""),
                        "drug": component,
                        "drug_raw": drug_raw,
                        "testing_level": testing_level,
                        "biomarker_flag": str(values.get("Biomarker Flag") or "").strip(),
                        "has_dosing_info": dosing,
                        "has_fda_label_flag": has_flag,
                        "genes": ";".join(
                            normalize_gene_symbol(g)
                            for g in _split_multi_value(values.get("Genes"))
                        ),
                    }
                )

    result = pd.DataFrame.from_records(
        records,
        columns=[
            "label_id", "label_name", "label_source", "drug", "drug_raw",
            "testing_level", "biomarker_flag", "has_dosing_info",
            "has_fda_label_flag", "genes",
        ],
    )
    if not result.empty:
        result = result.astype({"has_dosing_info": bool, "has_fda_label_flag": bool})
    logger.info("Loaded %d PharmGKB drug label rows from %s", len(result), path.name)
    ordered: pd.DataFrame = result.sort_values(
        ["drug", "label_id"], kind="stable"
    ).reset_index(drop=True)
    return ordered
