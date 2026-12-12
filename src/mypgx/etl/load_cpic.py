"""Load CPIC gene-drug pairs and per-gene allele definition tables.

CPIC publishes the per-gene tables as spreadsheets; ``data/raw/README.md``
documents the manual export-to-CSV step that precedes this loader, so that every
pipeline input is plain text and therefore hashable and diffable.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mypgx.constants import VariantFunction
from mypgx.etl.normalize_drugs import (
    normalize_allele,
    normalize_gene_symbol,
    normalize_rsid,
    parse_float,
    split_combination,
)
from mypgx.logging_utils import get_logger

__all__ = [
    "load_allele_definitions",
    "load_gene_drug_pairs",
    "normalize_allele_function",
]

logger = get_logger(__name__)

#: CPIC allele function strings mapped onto the project's closed vocabulary.
_FUNCTION_MAP: dict[str, VariantFunction] = {
    "no function": VariantFunction.NO_FUNCTION,
    "no_function": VariantFunction.NO_FUNCTION,
    "none": VariantFunction.NO_FUNCTION,
    "decreased function": VariantFunction.DECREASED,
    "decreased": VariantFunction.DECREASED,
    "possible decreased function": VariantFunction.DECREASED,
    "normal function": VariantFunction.NORMAL,
    "normal": VariantFunction.NORMAL,
    "increased function": VariantFunction.INCREASED,
    "increased": VariantFunction.INCREASED,
    "uncertain function": VariantFunction.UNKNOWN,
    "unknown function": VariantFunction.UNKNOWN,
    "unknown": VariantFunction.UNKNOWN,
}


def normalize_allele_function(raw: object) -> str:
    """Map a CPIC allele function string onto the project's vocabulary.

    Parameters
    ----------
    raw : object
        Source value, e.g. ``"No function"`` or ``"Decreased function"``.

    Returns
    -------
    str
        One of the :class:`~mypgx.constants.VariantFunction` values; unknown
        strings map to ``unknown`` rather than creating a new category.
    """
    if raw is None or pd.isna(raw):
        return VariantFunction.UNKNOWN.value
    return _FUNCTION_MAP.get(str(raw).strip().lower(), VariantFunction.UNKNOWN).value


def load_gene_drug_pairs(path: Path) -> pd.DataFrame:
    """Load ``cpic_gene-drug_pairs.csv``.

    Parameters
    ----------
    path : Path
        Path to the CSV.

    Returns
    -------
    pandas.DataFrame
        Columns: ``gene``, ``drug``, ``drug_raw``, ``cpic_level``,
        ``cpic_pharmgkb_level``, ``guideline_url``, ``pgx_on_fda_label``.
        Sorted by ``(gene, drug)``.
    """
    frame = pd.read_csv(path, dtype=str, keep_default_na=True)
    records: list[dict[str, object]] = []

    # to_dict("records") rather than itertuples: itertuples renames any column
    # whose header is not a valid identifier ("Allele Frequency") to a
    # positional "_3", so lookups by the publisher's own header silently return
    # None and every field comes out empty.
    for values in frame.to_dict("records"):
        gene = normalize_gene_symbol(str(values.get("Gene") or ""))
        drug_raw = str(values.get("Drug") or "").strip()
        for component in split_combination(drug_raw):
            records.append(
                {
                    "gene": gene,
                    "drug": component,
                    "drug_raw": drug_raw,
                    "cpic_level": str(values.get("CPIC Level") or "").strip().upper(),
                    "cpic_pharmgkb_level": str(
                        values.get("PharmGKB Level of Evidence") or ""
                    ).strip(),
                    "guideline_url": str(values.get("Guideline") or ""),
                    "pgx_on_fda_label": str(values.get("PGx on FDA Label") or "").strip(),
                }
            )

    result = pd.DataFrame.from_records(
        records,
        columns=[
            "gene", "drug", "drug_raw", "cpic_level", "cpic_pharmgkb_level",
            "guideline_url", "pgx_on_fda_label",
        ],
    )
    logger.info("Loaded %d CPIC gene-drug pairs from %s", len(result), path.name)
    ordered: pd.DataFrame = result.sort_values(
        ["gene", "drug"], kind="stable"
    ).reset_index(drop=True)
    return ordered


def load_allele_definitions(dir_path: Path, genes: list[str]) -> pd.DataFrame:
    """Load per-gene allele definition tables for the configured genes.

    Parameters
    ----------
    dir_path : Path
        Directory holding ``<GENE>_allele_definition_table.csv`` files.
    genes : list of str
        Gene symbols to load, from ``config.yaml:genes``.

    Returns
    -------
    pandas.DataFrame
        Columns: ``gene``, ``allele``, ``rsid``, ``allele_function``,
        ``activity_value``. Sorted by ``(gene, allele)``.

    Raises
    ------
    FileNotFoundError
        If a configured gene has no definition table. A silently missing gene
        would produce a cohort with no risk at that locus, which reads as "no
        risk" rather than "no data".
    """
    frames: list[pd.DataFrame] = []
    for gene in genes:
        path = dir_path / f"{gene}_allele_definition_table.csv"
        if not path.is_file():
            raise FileNotFoundError(
                f"CPIC allele definition table for {gene} not found at {path}. "
                "See data/raw/README.md section 2b."
            )
        frame = pd.read_csv(path, dtype=str, keep_default_na=True)
        normalised_gene = normalize_gene_symbol(gene)
        frames.append(
            pd.DataFrame(
                {
                    "gene": normalised_gene,
                    "allele": [
                        normalize_allele(a, normalised_gene) for a in frame["allele"]
                    ],
                    "rsid": [normalize_rsid(r) for r in frame["rsid"]],
                    "allele_function": [
                        normalize_allele_function(f) for f in frame["allele_function"]
                    ],
                    "activity_value": [
                        parse_float(v) for v in frame.get("activity_value", [None] * len(frame))
                    ],
                }
            )
        )

    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["gene", "allele", "rsid", "allele_function", "activity_value"]
    )
    logger.info(
        "Loaded %d CPIC allele definitions for %d gene(s)", len(result), len(genes)
    )
    ordered: pd.DataFrame = result.sort_values(
        ["gene", "allele"], kind="stable"
    ).reset_index(drop=True)
    return ordered
