"""Harmonise AFND, gnomAD and CPIC allele frequencies, and impute missing groups.

The three sources describe populations differently: AFND names a verbatim sample
set ("Malaysia Peninsular Malay"), gnomAD names a genetic ancestry group
(``eas``), CPIC names a biogeographic group ("East Asian"). This module maps all
three onto the project's closed cohort vocabulary, attaches provenance from
``provenance.csv``, and fills the gaps.

Only AFND supplies frequencies for Malaysian ethnic groups directly, and only for
HLA-B. For the autosomal pharmacogenes, Malaysian figures are **always**
continental proxies, flagged as such. That is not a shortcoming of the code: it
is the open-data gap this project exists to quantify, and the alternative —
presenting an East Asian frequency as a Malay measurement — is exactly what the
provenance columns forbid.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from mypgx.constants import IMPUTATION_PROXY, Cohort, DataSource
from mypgx.etl.download_check import GNOMAD_VARIANTS
from mypgx.etl.normalize_drugs import (
    normalize_allele,
    normalize_gene_symbol,
    normalize_rsid,
    parse_float,
    parse_int,
)
from mypgx.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config

__all__ = [
    "CPIC_GROUP_TO_COHORT",
    "FREQUENCY_COLUMNS",
    "GNOMAD_GROUP_TO_COHORT",
    "impute_missing_subpopulations",
    "load_afnd",
    "load_cpic_frequencies",
    "load_gnomad",
    "load_provenance",
]

logger = get_logger(__name__)

#: Canonical column order of the harmonised allele frequency table. Fixed so
#: that Parquet output is byte-stable between runs.
FREQUENCY_COLUMNS: tuple[str, ...] = (
    "gene", "allele", "rsid", "population", "cohort_label", "frequency",
    "sample_size_2n", "source", "source_url", "retrieved_date", "is_imputed",
    "imputation_note",
)

#: gnomAD genetic ancestry group identifiers mapped onto project cohorts.
#: Groups outside this mapping (``afr``, ``amr``, ``mid``, ``asj``, ``fin``) are
#: dropped: they are neither modelled cohorts nor imputation proxies, and
#: carrying them would let an unmodelled population leak into a national figure.
GNOMAD_GROUP_TO_COHORT: dict[str, str] = {
    "eas": Cohort.EAS.value,
    "sas": Cohort.SAS.value,
    "nfe": Cohort.EUROPEAN.value,
    "eur": Cohort.EUROPEAN.value,
}

#: CPIC biogeographic group labels mapped onto project cohorts.
CPIC_GROUP_TO_COHORT: dict[str, str] = {
    "east asian": Cohort.EAS.value,
    "south asian": Cohort.SAS.value,
    "european": Cohort.EUROPEAN.value,
}

#: AFND sample-set names contain the ethnic group; matched case-insensitively.
_AFND_COHORT_KEYWORDS: dict[str, str] = {
    "malay": Cohort.MALAY.value,
    "chinese": Cohort.CHINESE.value,
    "indian": Cohort.INDIAN.value,
}


def load_provenance(path: Path) -> pd.DataFrame:
    """Read the ``provenance.csv`` sidecar that accompanies the downloads.

    Parameters
    ----------
    path : Path
        Path to ``provenance.csv`` inside the input directory.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``file`` (path relative to the input directory), with columns
        ``source``, ``source_url``, ``retrieved_date``, ``source_version``,
        ``cohort_label``, ``sample_size_2n``, ``licence_note``.

    Raises
    ------
    FileNotFoundError
        If the sidecar is absent. Without it there is no retrieval date and no
        sample size, so every confidence interval the project reports would be
        silently too narrow. Refusing to proceed is the point.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"provenance.csv not found at {path}. It records the source URL, "
            "retrieval date and sample size (2n) of every downloaded file; the "
            "Phase 3 bootstrap needs the sample size to propagate source "
            "uncertainty. See data/raw/README.md."
        )
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame["sample_size_2n"] = pd.to_numeric(
        frame["sample_size_2n"].replace("", None), errors="coerce"
    ).astype("Int64")
    indexed: pd.DataFrame = frame.set_index("file", drop=False)
    return indexed


def _provenance_row(provenance: pd.DataFrame, relative_path: str) -> dict[str, object]:
    """Look up one file's provenance, falling back to explicit unknowns.

    Parameters
    ----------
    provenance : pandas.DataFrame
        Output of :func:`load_provenance`.
    relative_path : str
        Path of the file relative to the input directory, forward-slashed.

    Returns
    -------
    dict
        ``source``, ``source_url``, ``retrieved_date``, ``cohort_label`` and
        ``sample_size_2n`` for that file.

    Raises
    ------
    KeyError
        If the file is not listed. An unlisted file has no provenance, and a
        frequency without provenance must not enter the pipeline.
    """
    if relative_path not in provenance.index:
        raise KeyError(
            f"{relative_path} is not listed in provenance.csv. Add a row giving "
            "its source, URL, retrieval date and sample size (2n)."
        )
    row = provenance.loc[relative_path]
    if isinstance(row, pd.DataFrame):  # pragma: no cover - duplicate file rows
        row = row.iloc[0]
    size = row["sample_size_2n"]
    return {
        "source": str(row["source"]),
        "source_url": str(row["source_url"]),
        "retrieved_date": str(row["retrieved_date"]),
        "cohort_label": str(row["cohort_label"]) or "",
        "sample_size_2n": None if pd.isna(size) else int(size),
    }


def _afnd_cohort(sample_set_name: str, filename: str = "") -> str | None:
    """Resolve an AFND export to a project cohort.

    The **filename** is authoritative, because ``data/raw/README.md`` mandates
    the ``afnd_hlab_<population>.csv`` convention and the human who ran the query
    chose it deliberately. The sample-set name is only a fallback.

    Parameters
    ----------
    sample_set_name : str
        Verbatim AFND population name, e.g.
        ``"Malaysia Peninsular Malay"``.
    filename : str, optional
        Export filename, e.g. ``"afnd_hlab_chinese.csv"``.

    Returns
    -------
    str or None
        The cohort, or ``None`` when neither source names a modelled ethnic
        group — in which case the rows are skipped with a warning rather than
        being assigned to a cohort by guesswork.

    Notes
    -----
    Substring matching on the sample-set name alone is **wrong**: ``"malay"`` is
    a substring of ``"Malaysia"``, so ``"Malaysia Chinese"`` matches the Malay
    keyword and every Malaysian export collapses onto one cohort. The country
    name is therefore stripped before keyword matching, and whole-word
    boundaries are required.
    """
    stem = Path(filename).stem.lower() if filename else ""
    suffix = stem.removeprefix("afnd_hlab_")
    if suffix in _AFND_COHORT_KEYWORDS:
        return _AFND_COHORT_KEYWORDS[suffix]

    # Strip the country name so "Malaysia" cannot match the "malay" keyword.
    lowered = re.sub(r"\bmalaysian?\b", " ", sample_set_name.lower())
    for keyword, cohort in _AFND_COHORT_KEYWORDS.items():
        if re.search(rf"\b{keyword}\b", lowered):
            return cohort
    return None


def load_afnd(dir_path: Path, provenance: pd.DataFrame) -> pd.DataFrame:
    """Load every AFND HLA-B frequency export in a directory.

    AFND reports **individuals** (``Sample Size``); the bootstrap needs
    **chromosomes**. The 2n value is taken from ``provenance.csv`` where the
    human recorded it, and derived as ``2 x n`` only as a fallback — with the
    derivation noted, because an assumed ploidy is an assumption.

    Parameters
    ----------
    dir_path : Path
        Directory holding ``afnd_hlab_*.csv`` exports.
    provenance : pandas.DataFrame
        Output of :func:`load_provenance`.

    Returns
    -------
    pandas.DataFrame
        Frame with :data:`FREQUENCY_COLUMNS`, sorted deterministically.
    """
    records: list[dict[str, object]] = []
    for path in sorted(dir_path.glob("afnd_hlab_*.csv")):
        relative = f"afnd/{path.name}"
        meta = _provenance_row(provenance, relative)
        frame = pd.read_csv(path, dtype=str, keep_default_na=True)

        # to_dict("records") rather than itertuples: itertuples renames any
        # header that is not a valid identifier ("Allele Frequency") to a
        # positional "_3", so lookups by the publisher's own header return None.
        for values in frame.to_dict("records"):
            sample_set = str(values.get("Population") or meta["cohort_label"])
            cohort = _afnd_cohort(sample_set, path.name)
            if cohort is None:
                logger.warning(
                    "Skipping AFND sample set %r in %s: names no modelled ethnic group",
                    sample_set,
                    path.name,
                )
                continue
            size = meta["sample_size_2n"]
            if size is None:
                individuals = parse_int(values.get("Sample Size"))
                size = None if individuals is None else individuals * 2
            records.append(
                {
                    "gene": "HLA-B",
                    "allele": normalize_allele(str(values.get("Allele")), "HLA-B"),
                    "rsid": None,
                    "population": cohort,
                    "cohort_label": sample_set,
                    "frequency": parse_float(values.get("Allele Frequency")),
                    "sample_size_2n": size,
                    "source": meta["source"],
                    "source_url": meta["source_url"],
                    "retrieved_date": meta["retrieved_date"],
                    "is_imputed": meta["source"] == DataSource.SYNTHETIC_SAMPLE.value,
                    "imputation_note": (
                        "synthetic placeholder, not a measurement"
                        if meta["source"] == DataSource.SYNTHETIC_SAMPLE.value
                        else None
                    ),
                }
            )

    result = pd.DataFrame.from_records(records, columns=list(FREQUENCY_COLUMNS))
    logger.info("Loaded %d AFND frequency rows", len(result))
    return _finalise(result)


def load_gnomad(dir_path: Path, provenance: pd.DataFrame) -> pd.DataFrame:
    """Load every gnomAD per-variant frequency export in a directory.

    Parameters
    ----------
    dir_path : Path
        Directory holding ``gnomad_rs*.csv`` exports.
    provenance : pandas.DataFrame
        Output of :func:`load_provenance`.

    Returns
    -------
    pandas.DataFrame
        Frame with :data:`FREQUENCY_COLUMNS`. ``allele_number`` is carried
        through as ``sample_size_2n`` unchanged, because it already counts
        chromosomes.
    """
    records: list[dict[str, object]] = []
    for path in sorted(dir_path.glob("gnomad_rs*.csv")):
        relative = f"gnomad/{path.name}"
        meta = _provenance_row(provenance, relative)
        frame = pd.read_csv(path, dtype=str, keep_default_na=True)

        for values in frame.to_dict("records"):
            group = str(values.get("genetic_ancestry_group") or "").strip().lower()
            cohort = GNOMAD_GROUP_TO_COHORT.get(group)
            if cohort is None:
                continue
            gene = normalize_gene_symbol(str(values.get("gene") or ""))
            rsid = normalize_rsid(values.get("rsid"))
            allele_number = parse_int(values.get("allele_number"))
            records.append(
                {
                    "gene": gene,
                    "allele": _allele_for_rsid(rsid, gene),
                    "rsid": rsid,
                    "population": cohort,
                    "cohort_label": f"gnomAD {group}",
                    "frequency": parse_float(values.get("allele_frequency")),
                    "sample_size_2n": allele_number,
                    "source": meta["source"],
                    "source_url": meta["source_url"],
                    "retrieved_date": meta["retrieved_date"],
                    "is_imputed": meta["source"] == DataSource.SYNTHETIC_SAMPLE.value,
                    "imputation_note": (
                        "synthetic placeholder, not a measurement"
                        if meta["source"] == DataSource.SYNTHETIC_SAMPLE.value
                        else None
                    ),
                }
            )

    result = pd.DataFrame.from_records(records, columns=list(FREQUENCY_COLUMNS))
    logger.info("Loaded %d gnomAD frequency rows", len(result))
    return _finalise(result)


def load_cpic_frequencies(
    dir_path: Path, genes: list[str], provenance: pd.DataFrame
) -> pd.DataFrame:
    """Load CPIC per-gene allele frequency tables for the configured genes.

    Parameters
    ----------
    dir_path : Path
        Directory holding ``<GENE>_frequency_table.csv`` files.
    genes : list of str
        Gene symbols from ``config.yaml:genes``.
    provenance : pandas.DataFrame
        Output of :func:`load_provenance`.

    Returns
    -------
    pandas.DataFrame
        Frame with :data:`FREQUENCY_COLUMNS`.
    """
    records: list[dict[str, object]] = []
    for gene in genes:
        path = dir_path / f"{gene}_frequency_table.csv"
        if not path.is_file():
            logger.warning("No CPIC frequency table for %s at %s", gene, path)
            continue
        meta = _provenance_row(provenance, f"cpic/{path.name}")
        frame = pd.read_csv(path, dtype=str, keep_default_na=True)
        normalised_gene = normalize_gene_symbol(gene)

        for values in frame.to_dict("records"):
            group = str(values.get("population_group") or "").strip().lower()
            cohort = CPIC_GROUP_TO_COHORT.get(group)
            if cohort is None:
                continue
            size = parse_int(values.get("sample_size_2n"))
            records.append(
                {
                    "gene": normalised_gene,
                    "allele": normalize_allele(str(values.get("allele")), normalised_gene),
                    "rsid": None,
                    "population": cohort,
                    "cohort_label": f"CPIC {values.get('population_group')}",
                    "frequency": parse_float(values.get("frequency")),
                    "sample_size_2n": size,
                    "source": meta["source"],
                    "source_url": meta["source_url"],
                    "retrieved_date": meta["retrieved_date"],
                    "is_imputed": meta["source"] == DataSource.SYNTHETIC_SAMPLE.value,
                    "imputation_note": (
                        "synthetic placeholder, not a measurement"
                        if meta["source"] == DataSource.SYNTHETIC_SAMPLE.value
                        else None
                    ),
                }
            )

    result = pd.DataFrame.from_records(records, columns=list(FREQUENCY_COLUMNS))
    logger.info("Loaded %d CPIC frequency rows", len(result))
    return _finalise(result)


def _allele_for_rsid(rsid: str | None, gene: str) -> str:
    """Name the star allele a gnomAD variant defines.

    Parameters
    ----------
    rsid : str or None
        Normalised dbSNP identifier.
    gene : str
        Normalised gene symbol.

    Returns
    -------
    str
        The star allele from the variant registry, or the rsID itself when the
        variant defines no named star allele (VKORC1's promoter variant).
    """
    if rsid and rsid in GNOMAD_VARIANTS:
        registered_gene, allele = GNOMAD_VARIANTS[rsid]
        if normalize_gene_symbol(registered_gene) == gene:
            return allele
    return rsid or ""


def _finalise(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the canonical dtypes and sort order to a frequency frame.

    Parameters
    ----------
    frame : pandas.DataFrame
        Frame with :data:`FREQUENCY_COLUMNS`.

    Returns
    -------
    pandas.DataFrame
        Same frame with nullable dtypes and a deterministic row order.
    """
    if frame.empty:
        empty: pd.DataFrame = frame.astype(
            {
                "frequency": "float64",
                "sample_size_2n": "Int64",
                "is_imputed": "boolean",
            }
        )
        return empty
    result = frame.astype(
        {
            "gene": "string",
            "allele": "string",
            "rsid": "string",
            "population": "string",
            "cohort_label": "string",
            "frequency": "float64",
            "sample_size_2n": "Int64",
            "source": "string",
            "source_url": "string",
            "retrieved_date": "string",
            "is_imputed": "boolean",
            "imputation_note": "string",
        }
    )
    ordered: pd.DataFrame = result.sort_values(
        ["gene", "allele", "population", "source"], kind="stable"
    ).reset_index(drop=True)
    return ordered


def impute_missing_subpopulations(freq: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Fill missing Malaysian sub-population frequencies with continental proxies.

    For each ``(gene, allele)`` and each Malaysian ethnic cohort, if no row
    exists, one is synthesised from the proxy population named in
    :data:`~mypgx.constants.IMPUTATION_PROXY` — gnomAD East Asian for Malay and
    Chinese, South Asian for Indian.

    Three guarantees, each covered by a test:

    1. **A real value is never overwritten.** Only absent ``(gene, allele,
       cohort)`` combinations are filled.
    2. **Every imputed row names its proxy** in ``imputation_note``, e.g.
       ``"gnomAD EAS proxy for malay"``. The schema rejects an imputed row that
       does not.
    3. **Imputed rows are excludable by one flag** — ``is_imputed`` — in every
       downstream consumer.

    Parameters
    ----------
    freq : pandas.DataFrame
        Harmonised frequency rows from the loaders.
    cfg : Config
        Active configuration, for the Malaysian cohort list.

    Returns
    -------
    pandas.DataFrame
        The input rows plus any proxy rows, sorted deterministically.
    """
    if freq.empty:
        return freq

    malaysian = [str(c) for c in cfg.get("cohorts.malaysian")]
    existing = set(
        zip(freq["gene"], freq["allele"], freq["population"], strict=True)
    )
    proxy_rows = freq.loc[freq["population"].isin(set(IMPUTATION_PROXY.values()))]

    additions: list[dict[str, object]] = []
    for cohort in malaysian:
        proxy_population = IMPUTATION_PROXY.get(cohort)
        if proxy_population is None:  # pragma: no cover - config guard
            continue
        candidates = proxy_rows.loc[proxy_rows["population"] == proxy_population]
        for row in candidates.itertuples(index=False):
            key = (row.gene, row.allele, cohort)
            if key in existing:
                continue  # never overwrite a real measurement with a proxy
            existing.add(key)
            additions.append(
                {
                    "gene": row.gene,
                    "allele": row.allele,
                    "rsid": row.rsid,
                    "population": cohort,
                    "cohort_label": row.cohort_label,
                    "frequency": row.frequency,
                    "sample_size_2n": row.sample_size_2n,
                    "source": row.source,
                    "source_url": row.source_url,
                    "retrieved_date": row.retrieved_date,
                    "is_imputed": True,
                    "imputation_note": (
                        f"{row.source} {proxy_population.upper()} proxy for {cohort}"
                    ),
                }
            )

    if not additions:
        logger.info("Imputation added no rows: every cohort already has a frequency")
        return _finalise(freq)

    imputed = pd.DataFrame.from_records(additions, columns=list(FREQUENCY_COLUMNS))
    logger.info(
        "Imputed %d sub-population frequencies from continental proxies", len(imputed)
    )
    return _finalise(pd.concat([freq, _finalise(imputed)], ignore_index=True))
