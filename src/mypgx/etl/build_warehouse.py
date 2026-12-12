"""Write the harmonised tables to Parquet and into the DuckDB warehouse.

Every table is written twice: as Parquet under ``data/processed/`` so that each
stage's output is inspectable without a database, and into the single-file DuckDB
warehouse so that the API and the app can query across tables.

**Byte-identical output is a hard requirement.** Two runs of ``mypgx etl`` on the
same inputs must produce Parquet files with identical SHA-256 digests. That is
achieved by sorting every table on an explicit key before writing, never relying
on dict or groupby ordering, writing without the pandas index, and pinning the
compression codec. The DuckDB file itself is *not* byte-stable — it carries
internal allocation state — so the reproducibility proof hashes the Parquet
files, which are the actual data.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import pandas as pd

from mypgx.etl.download_check import check_inputs
from mypgx.etl.harmonize import (
    build_allele_frequency_table,
    build_gene_drug_annotations,
    normalize_seed_pairs,
    unmapped_drugs,
)
from mypgx.etl.load_allele_freq import (
    load_afnd,
    load_cpic_frequencies,
    load_gnomad,
    load_provenance,
)
from mypgx.etl.load_cpic import load_allele_definitions, load_gene_drug_pairs
from mypgx.etl.load_pharmgkb import (
    load_clinical_ann_alleles,
    load_clinical_annotations,
    load_drug_labels,
)
from mypgx.etl.load_prevalence import load_ncd_prevalence, load_population_shares
from mypgx.etl.normalize_drugs import load_synonyms, map_to_vocabulary
from mypgx.logging_utils import get_logger, write_run_manifest
from mypgx.schemas import (
    AlleleFrequencySchema,
    GeneDrugAnnotationSchema,
    validate,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config

__all__ = [
    "PARQUET_COMPRESSION",
    "SORT_KEYS",
    "build",
    "connect",
    "read_table",
    "write_table",
]

logger = get_logger(__name__)

#: Fixed codec, so output bytes do not change with a pyarrow default change.
PARQUET_COMPRESSION = "snappy"

#: Sort key per warehouse table. Every table is sorted before writing; a table
#: without a declared key would be at the mercy of groupby/merge ordering, which
#: is exactly how byte-identical output gets silently lost.
SORT_KEYS: dict[str, list[str]] = {
    "gene_drug_annotations": ["gene", "drug", "variant"],
    "allele_frequencies": ["gene", "allele", "population", "source"],
    "cpic_pairs": ["gene", "drug"],
    "cpic_allele_definitions": ["gene", "allele"],
    "drug_labels": ["drug", "label_id"],
    "drug_vocabulary": ["raw_name"],
    "clinical_ann_alleles": ["clinical_annotation_id", "genotype_allele"],
    "ncd_prevalence": ["indication", "population"],
    "population_shares": ["population"],
    "seed_gene_drug_pairs": ["drug", "gene"],
    "severity_weights": ["severity_category"],
}

#: DuckDB view joining annotations to frequencies, restricted to primary
#: evidence. This is what the simulation layer reads.
_PRIMARY_PAIRS_VIEW = """
CREATE OR REPLACE VIEW v_primary_pairs AS
SELECT
    a.gene,
    a.drug,
    a.variant,
    a.rsid,
    a.pharmgkb_level,
    a.cpic_level,
    a.phenotype_category,
    a.has_fda_label_flag,
    f.allele,
    f.population,
    f.cohort_label,
    f.frequency,
    f.sample_size_2n,
    f.source           AS frequency_source,
    f.is_imputed,
    f.imputation_note
FROM gene_drug_annotations AS a
INNER JOIN allele_frequencies AS f
    ON a.gene = f.gene
WHERE a.is_primary_evidence
ORDER BY a.gene, a.drug, f.population, f.allele
"""


def read_table(cfg: Config, name: str) -> pd.DataFrame:
    """Read one warehouse table back from Parquet.

    Parquet rather than DuckDB so that a later stage can run against the files a
    reviewer can inspect, and so that reading does not need a write lock on the
    database.

    Parameters
    ----------
    cfg : Config
        Active configuration.
    name : str
        Logical table name, e.g. ``"allele_frequencies"``.

    Returns
    -------
    pandas.DataFrame
        The table as written.

    Raises
    ------
    FileNotFoundError
        If the table is absent, with the command that produces it.
    """
    path = cfg.path("data_processed") / f"{name}.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"Warehouse table {name!r} not found at {path}. Run 'mypgx etl' first."
        )
    frame: pd.DataFrame = pd.read_parquet(path)
    return frame


def _display_path(path: Path, root: Path) -> str:
    """Render a path relative to the project root where possible.

    Parameters
    ----------
    path : Path
        Absolute path to an artifact.
    root : Path
        Project root.

    Returns
    -------
    str
        Forward-slashed path relative to ``root``, or the absolute path when the
        artifact lives outside it — which happens whenever ``paths.outputs`` is
        redirected, as the tests do.
    """
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def write_table(frame: pd.DataFrame, name: str, out_dir: Path) -> Path:
    """Write one table to Parquet deterministically.

    Parameters
    ----------
    frame : pandas.DataFrame
        Table to write.
    name : str
        Logical table name; also the filename stem and the :data:`SORT_KEYS` key.
    out_dir : Path
        Directory to write into.

    Returns
    -------
    Path
        Path to the written Parquet file.

    Raises
    ------
    KeyError
        If ``name`` has no declared sort key. Writing an unsorted table would
        break the byte-identical guarantee, so this is an error rather than a
        silent fallback to input order.
    """
    if name not in SORT_KEYS:
        raise KeyError(
            f"No sort key declared for table {name!r} in SORT_KEYS. Every table "
            "must be sorted before writing or Parquet output is not byte-stable."
        )
    keys = [key for key in SORT_KEYS[name] if key in frame.columns]
    ordered = (
        frame.sort_values(keys, kind="stable").reset_index(drop=True)
        if keys
        else frame.reset_index(drop=True)
    )
    target = out_dir / f"{name}.parquet"
    ordered.to_parquet(target, index=False, compression=PARQUET_COMPRESSION)
    return target


def connect(cfg: Config, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the DuckDB warehouse.

    Parameters
    ----------
    cfg : Config
        Active configuration.
    read_only : bool, optional
        Open without write access, for the API and the app.

    Returns
    -------
    duckdb.DuckDBPyConnection
        Connection to ``data/processed/mypgx.duckdb``.
    """
    return duckdb.connect(str(cfg.path("duckdb")), read_only=read_only)


def _load_duckdb(cfg: Config, tables: dict[str, Path]) -> None:
    """Load the written Parquet files into DuckDB and create the views.

    Parameters
    ----------
    cfg : Config
        Active configuration.
    tables : dict of str to Path
        Mapping of table name to its Parquet file.
    """
    database = cfg.path("duckdb")
    # Rebuild from scratch: an incremental load would leave rows from a previous
    # run of a different configuration sitting in the warehouse.
    if database.exists():
        database.unlink()

    with duckdb.connect(str(database)) as connection:
        for name in sorted(tables):
            path = tables[name].as_posix()
            connection.execute(
                f'CREATE OR REPLACE TABLE "{name}" AS '
                f"SELECT * FROM read_parquet('{path}')"
            )
        connection.execute(_PRIMARY_PAIRS_VIEW)
        connection.execute(
            "CREATE OR REPLACE VIEW v_measured_frequencies AS "
            "SELECT * FROM allele_frequencies WHERE NOT is_imputed "
            "ORDER BY gene, allele, population"
        )
    logger.info("Loaded %d tables into %s", len(tables), database)


def build(cfg: Config) -> dict[str, int]:
    """Run the whole ETL: read inputs, harmonise, write Parquet and DuckDB.

    Parameters
    ----------
    cfg : Config
        Active configuration. ``data_mode`` selects the input directory.

    Returns
    -------
    dict of str to int
        Mapping of warehouse table name to row count, plus the synthetic key
        ``"_elapsed_ms"``.

    Raises
    ------
    RuntimeError
        If the inputs do not pass :func:`~mypgx.etl.download_check.check_inputs`.
        Building a warehouse from files that failed validation would bury the
        problem one layer deeper.
    """
    started = time.perf_counter()

    report = check_inputs(cfg)
    if not report.ok:
        problems = [
            f"{c.expected.relative_path}: {c.message or 'absent'}"
            for c in report.checks
            if not c.ok
        ]
        raise RuntimeError(
            "Inputs failed validation, so the warehouse was not built:\n  "
            + "\n  ".join(problems)
            + f"\nSee {cfg.root / 'data' / 'raw' / 'README.md'}."
        )

    input_dir = cfg.input_dir
    provenance = load_provenance(input_dir / "provenance.csv")
    retrieved_date = str(provenance["retrieved_date"].iloc[0])

    # --- extract -----------------------------------------------------------
    annotations = load_clinical_annotations(input_dir / "pharmgkb" / "clinical_annotations.tsv")
    ann_alleles = load_clinical_ann_alleles(
        input_dir / "pharmgkb" / "clinical_ann_alleles.tsv"
    )
    drug_labels = load_drug_labels(input_dir / "pharmgkb" / "drugLabels.tsv")
    cpic_pairs = load_gene_drug_pairs(input_dir / "cpic" / "cpic_gene-drug_pairs.csv")
    allele_definitions = load_allele_definitions(input_dir / "cpic", cfg.genes)
    afnd = load_afnd(input_dir / "afnd", provenance)
    gnomad = load_gnomad(input_dir / "gnomad", provenance)
    cpic_frequencies = load_cpic_frequencies(input_dir / "cpic", cfg.genes, provenance)
    prevalence = load_ncd_prevalence(cfg.external_dir / "ncd_prevalence.csv")
    shares = load_population_shares(cfg.external_dir / "population_shares.csv")
    seed_pairs = normalize_seed_pairs(
        pd.read_csv(cfg.seed_dir / "seed_gene_drug_pairs.csv")
    )
    severity_weights = pd.read_csv(cfg.seed_dir / "severity_weights.csv")
    synonyms = load_synonyms(cfg.seed_dir / "drug_synonyms.csv")

    # --- transform ---------------------------------------------------------
    all_source_names = pd.concat(
        [
            annotations["drug_raw"],
            cpic_pairs["drug_raw"],
            drug_labels["drug_raw"],
            seed_pairs["drug"],
        ],
        ignore_index=True,
    )
    vocabulary = map_to_vocabulary(all_source_names, synonyms)

    gene_drug_annotations = validate(
        build_gene_drug_annotations(
            annotations, cpic_pairs, drug_labels, cfg, retrieved_date=retrieved_date
        ),
        GeneDrugAnnotationSchema,
        context="gene_drug_annotations",
    )
    allele_frequencies = validate(
        build_allele_frequency_table(afnd, gnomad, cpic_frequencies, cfg),
        AlleleFrequencySchema,
        context="allele_frequencies",
    )

    # --- load --------------------------------------------------------------
    processed = cfg.path("data_processed")
    frames: dict[str, pd.DataFrame] = {
        "gene_drug_annotations": gene_drug_annotations,
        "allele_frequencies": allele_frequencies,
        "cpic_pairs": cpic_pairs,
        "cpic_allele_definitions": allele_definitions,
        "drug_labels": drug_labels,
        "drug_vocabulary": vocabulary,
        "clinical_ann_alleles": ann_alleles,
        "ncd_prevalence": prevalence,
        "population_shares": shares,
        "seed_gene_drug_pairs": seed_pairs,
        "severity_weights": severity_weights,
    }
    written = {name: write_table(frame, name, processed) for name, frame in frames.items()}
    _load_duckdb(cfg, written)

    # Unmapped drugs are reported, never dropped silently.
    unmapped = unmapped_drugs(vocabulary)
    unmapped_path = cfg.path("tables") / "unmapped_drugs.csv"
    unmapped.to_csv(unmapped_path, index=False, lineterminator="\n")
    if not unmapped.empty:
        logger.warning(
            "%d drug name(s) did not map to the controlled vocabulary; see %s",
            len(unmapped),
            unmapped_path,
        )

    row_counts = {name: len(frame) for name, frame in sorted(frames.items())}
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    write_run_manifest(
        processed,
        stage="etl",
        config=cfg,
        inputs=report.to_manifest_inputs(),
        extra={
            "row_counts": row_counts,
            "elapsed_ms": elapsed_ms,
            "imputed_frequency_rows": int(
                allele_frequencies["is_imputed"].fillna(False).sum()
            ),
            "primary_evidence_pairs": int(
                gene_drug_annotations["is_primary_evidence"].fillna(False).sum()
            ),
            "unmapped_drugs": len(unmapped),
            "parquet_files": {
                name: _display_path(path, cfg.root)
                for name, path in sorted(written.items())
            },
        },
    )

    logger.info("ETL complete in %d ms", elapsed_ms)
    return {**row_counts, "_elapsed_ms": elapsed_ms}
