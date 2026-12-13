"""Table schemas for every input and warehouse table.

Two families of schema live here.

**Raw-source schemas** (``PharmGKB*``, ``CPIC*``, ``AFND*``, ``GnomAD*``)
validate files exactly as a human downloads them, using the publishers' own
column headers. They are deliberately non-strict: real exports carry more
columns than this project consumes, and extra columns must not fail the check.
Their job is to catch *drift* — a renamed or dropped header — at
``mypgx check-data`` time rather than three stages later.

**Harmonised schemas** (:class:`AlleleFrequencySchema` and friends) validate the
project's own tables after normalisation. These are strict about provenance:
no frequency may enter the pipeline without ``source``, ``population``,
``is_imputed``, ``source_url`` and ``retrieved_date``.

Raw exports from AFND and gnomAD do not themselves carry provenance columns —
the human records sample-set names, sample sizes and retrieval dates in
``provenance.csv`` alongside the downloads, and the loaders attach them. The
provenance columns are therefore optional on raw schemas and mandatory on
harmonised ones.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pandera.pandas as pa
from pandera.typing.pandas import BOOL, INT64, Series

from mypgx.constants import (
    PHARMGKB_LEVELS,
    SEVERITY_CATEGORIES,
)

__all__ = [
    "AFNDSchema",
    "AlleleFrequencySchema",
    "CPICAlleleDefinitionSchema",
    "CPICFrequencySchema",
    "CPICGeneDrugPairSchema",
    "DrugSynonymSchema",
    "GeneDrugAnnotationSchema",
    "GnomADSchema",
    "NCDPrevalenceSchema",
    "PharmGKBClinicalAnnAlleleSchema",
    "PharmGKBClinicalAnnotationSchema",
    "PharmGKBDrugLabelSchema",
    "PopulationShareSchema",
    "ProvenanceSchema",
    "SchemaValidationError",
    "SeedGeneDrugPairSchema",
    "SeverityWeightSchema",
    "describe_schema",
    "summarise_failures",
    "validate",
]

# ``BOOL`` and ``INT64`` are pandas' *nullable* extension dtypes, deliberately
# chosen over ``bool``/``int``: with the numpy dtypes plus ``coerce = True``, a
# missing value coerces silently to ``False``/0. For ``is_imputed`` that would
# turn "provenance unknown" into "this is a real, non-imputed measurement" —
# the single most dangerous silent failure this schema layer exists to stop.
# With the nullable dtypes a null stays ``pd.NA`` and is rejected by the
# column's ``nullable=False``.

#: Permitted values of the ``source`` provenance column.
_SOURCE_VALUES = ["AFND", "gnomAD", "CPIC", "PharmGKB", "DOSM", "NHMS", "SYNTHETIC_SAMPLE"]

#: Cohort labels the pipeline recognises. ``eas`` and ``sas`` are gnomAD
#: continental groupings retained because they are the imputation proxies.
_POPULATION_VALUES = ["malay", "chinese", "indian", "european", "eas", "sas", "national"]

#: ISO-8601 calendar date, the only accepted ``retrieved_date`` format.
_ISO_DATE = r"^\d{4}-\d{2}-\d{2}$"

#: dbSNP identifier: lowercase ``rs`` followed by digits.
_RSID = r"^rs\d+$"


class SchemaValidationError(ValueError):
    """Raised by :func:`validate` when a DataFrame fails its schema.

    Wraps pandera's own error so that callers in the ETL and the CLI can catch
    one exception type without importing pandera.
    """


# ---------------------------------------------------------------------------
# Raw source schemas — publishers' own column headers
# ---------------------------------------------------------------------------


# NOTE: pandera reads only the attributes defined directly in a model's inner
# ``Config`` body — it does not walk that class's MRO — so these options cannot
# be factored into a shared base class. Each raw-source schema therefore repeats
# them: ``strict = False`` because real exports carry columns this project does
# not consume, and ``coerce = True`` because CSV and TSV readers infer types
# inconsistently (an all-empty column reads as Int64, a "true"/"false" column
# reads as boolean).


class ProvenanceSchema(pa.DataFrameModel):
    """Human-maintained sidecar recording where each downloaded file came from.

    This file is the mechanism by which provenance enters the pipeline. AFND and
    gnomAD exports do not carry their own source URL, retrieval date or sample
    size, and those values matter: the bootstrap in Phase 3 propagates sampling
    uncertainty from ``sample_size_2n``, so a missing sample size silently
    narrows every confidence interval.
    """

    file: Series[str] = pa.Field(description="Path relative to the input directory.")
    source: Series[str] = pa.Field(
        isin=_SOURCE_VALUES, description="Publisher of the file."
    )
    source_url: Series[str] = pa.Field(description="Exact page or endpoint the human opened.")
    retrieved_date: Series[str] = pa.Field(
        str_matches=_ISO_DATE, description="ISO-8601 date the file was downloaded."
    )
    source_version: Series[str] = pa.Field(
        nullable=True, description="Release identifier, e.g. gnomAD 'v4.1'."
    )
    cohort_label: Series[str] = pa.Field(
        nullable=True, description="Verbatim source sample-set name, for AFND queries."
    )
    sample_size_2n: Series[INT64] = pa.Field(
        ge=1, nullable=True, description="Chromosomes sampled (2n), from the source."
    )
    licence_note: Series[str] = pa.Field(
        nullable=True, description="Attribution or licence condition attached to the source."
    )

    class Config:
        """Non-strict (real exports carry extra columns), type-coercing."""

        strict = False
        coerce = True


class PharmGKBClinicalAnnotationSchema(pa.DataFrameModel):
    """PharmGKB ``clinical_annotations.tsv``, as exported from the Downloads page.

    Column headers are PharmGKB's own. Verify them against your download — see
    ``data/raw/README.md``; this schema exists to make header drift loud.
    """

    clinical_annotation_id: Series[str] = pa.Field(alias="Clinical Annotation ID")
    variant_haplotypes: Series[str] = pa.Field(alias="Variant/Haplotypes")
    gene: Series[str] = pa.Field(alias="Gene", nullable=True)
    level_of_evidence: Series[str] = pa.Field(
        alias="Level of Evidence", isin=list(PHARMGKB_LEVELS)
    )
    phenotype_category: Series[str] = pa.Field(alias="Phenotype Category", nullable=True)
    pmid_count: Series[int] = pa.Field(alias="PMID Count", ge=0, nullable=True)
    evidence_count: Series[int] = pa.Field(alias="Evidence Count", ge=0, nullable=True)
    drugs: Series[str] = pa.Field(alias="Drug(s)")
    phenotypes: Series[str] = pa.Field(alias="Phenotype(s)", nullable=True)
    url: Series[str] = pa.Field(alias="URL", nullable=True)

    class Config:
        """Non-strict (real exports carry extra columns), type-coercing."""

        strict = False
        coerce = True


class PharmGKBClinicalAnnAlleleSchema(pa.DataFrameModel):
    """PharmGKB ``clinical_ann_alleles.tsv``: per-genotype annotation text."""

    clinical_annotation_id: Series[str] = pa.Field(alias="Clinical Annotation ID")
    genotype_allele: Series[str] = pa.Field(alias="Genotype/Allele")
    annotation_text: Series[str] = pa.Field(alias="Annotation Text", nullable=True)
    allele_function: Series[str] = pa.Field(alias="Allele Function", nullable=True)

    class Config:
        """Non-strict (real exports carry extra columns), type-coercing."""

        strict = False
        coerce = True


class PharmGKBDrugLabelSchema(pa.DataFrameModel):
    """PharmGKB ``drugLabels.tsv``: regulator label annotations.

    ``Testing Level`` is what the Phase 5 label construction reads to decide
    whether a label carries a testing requirement or recommendation.
    """

    pharmgkb_id: Series[str] = pa.Field(alias="PharmGKB ID")
    name: Series[str] = pa.Field(alias="Name")
    source: Series[str] = pa.Field(alias="Source")
    biomarker_flag: Series[str] = pa.Field(alias="Biomarker Flag", nullable=True)
    testing_level: Series[str] = pa.Field(alias="Testing Level", nullable=True)
    has_dosing_info: Series[bool] = pa.Field(alias="Has Dosing Info", nullable=True)
    has_prescribing_info: Series[bool] = pa.Field(alias="Has Prescribing Info", nullable=True)
    chemicals: Series[str] = pa.Field(alias="Chemicals", nullable=True)
    genes: Series[str] = pa.Field(alias="Genes", nullable=True)

    class Config:
        """Non-strict (real exports carry extra columns), type-coercing."""

        strict = False
        coerce = True


class CPICGeneDrugPairSchema(pa.DataFrameModel):
    """CPIC ``cpic_gene-drug_pairs.csv`` from cpicpgx.org/genes-drugs."""

    gene: Series[str] = pa.Field(alias="Gene")
    drug: Series[str] = pa.Field(alias="Drug")
    guideline: Series[str] = pa.Field(alias="Guideline", nullable=True)
    cpic_level: Series[str] = pa.Field(
        alias="CPIC Level", isin=["A", "B", "C", "D", "A/B"], nullable=True
    )
    pharmgkb_level: Series[str] = pa.Field(
        alias="PharmGKB Level of Evidence", nullable=True
    )
    pgx_on_fda_label: Series[str] = pa.Field(alias="PGx on FDA Label", nullable=True)

    class Config:
        """Non-strict (real exports carry extra columns), type-coercing."""

        strict = False
        coerce = True


class CPICAlleleDefinitionSchema(pa.DataFrameModel):
    """CPIC per-gene allele definition table, converted from XLSX to CSV.

    See ``data/raw/README.md``: the published tables are spreadsheets, and the
    documented manual step is to export the definition sheet to CSV so the
    pipeline stays text-based and every input is diffable.
    """

    gene: Series[str]
    allele: Series[str] = pa.Field(description="Star allele or HLA allele name.")
    rsid: Series[str] = pa.Field(nullable=True, str_matches=_RSID)
    allele_function: Series[str] = pa.Field(
        isin=["no_function", "decreased", "normal", "increased", "unknown"]
    )
    activity_value: Series[float] = pa.Field(ge=0.0, le=2.0, nullable=True)

    class Config:
        """Non-strict (real exports carry extra columns), type-coercing."""

        strict = False
        coerce = True


class CPICFrequencySchema(pa.DataFrameModel):
    """CPIC per-gene allele frequency table, converted from XLSX to CSV."""

    gene: Series[str]
    allele: Series[str]
    population_group: Series[str] = pa.Field(
        description="CPIC biogeographic group, e.g. 'East Asian'."
    )
    frequency: Series[float] = pa.Field(ge=0.0, le=1.0)
    sample_size_2n: Series[INT64] = pa.Field(ge=1, nullable=True)

    class Config:
        """Non-strict (real exports carry extra columns), type-coercing."""

        strict = False
        coerce = True


class AFNDSchema(pa.DataFrameModel):
    """One AFND HLA class I allele frequency query export.

    One file per queried Malaysian population, restricted to ``HLA-B``. The
    verbatim sample-set name and the sample size are the columns that matter:
    they are what the Phase 3 bootstrap resamples.
    """

    line: Series[str] = pa.Field(
        alias="Line", nullable=True, description="AFND row index, if exported."
    )
    allele: Series[str] = pa.Field(alias="Allele", description="e.g. 'B*15:02'.")
    population: Series[str] = pa.Field(
        alias="Population", description="Verbatim AFND sample-set name."
    )
    allele_frequency: Series[float] = pa.Field(alias="Allele Frequency", ge=0.0, le=1.0)
    sample_size: Series[INT64] = pa.Field(
        alias="Sample Size", ge=1, nullable=True,
        description="Individuals (n). Chromosomes are 2n.",
    )

    class Config:
        """Non-strict (real exports carry extra columns), type-coercing."""

        strict = False
        coerce = True


class GnomADSchema(pa.DataFrameModel):
    """One gnomAD per-variant population frequency export.

    ``allele_number`` is the chromosome count (2n) for that genetic ancestry
    group and is carried through to the bootstrap unchanged.
    """

    variant_id: Series[str] = pa.Field(nullable=True)
    rsid: Series[str] = pa.Field(str_matches=_RSID)
    gene: Series[str]
    genetic_ancestry_group: Series[str] = pa.Field(
        description="gnomAD group id, e.g. 'eas', 'sas', 'nfe'."
    )
    allele_count: Series[INT64] = pa.Field(ge=0, nullable=True)
    allele_number: Series[INT64] = pa.Field(ge=1, nullable=True)
    allele_frequency: Series[float] = pa.Field(ge=0.0, le=1.0)

    class Config:
        """Non-strict (real exports carry extra columns), type-coercing."""

        strict = False
        coerce = True


class NCDPrevalenceSchema(pa.DataFrameModel):
    """Non-communicable disease prevalence from OpenDOSM / NHMS.

    ``prevalence`` is a proportion in [0, 1], not a percentage. Every row names
    its own source and retrieval date: a pair whose prevalence is not sourced is
    reported with a null priority index in Phase 6 rather than being assigned a
    guessed value.
    """

    indication: Series[str] = pa.Field(description="Disease the drug is indicated for.")
    population: Series[str] = pa.Field(isin=_POPULATION_VALUES)
    prevalence: Series[float] = pa.Field(ge=0.0, le=1.0, nullable=True)
    age_band: Series[str] = pa.Field(nullable=True, description="e.g. 'adults_18plus'.")
    source: Series[str] = pa.Field(isin=_SOURCE_VALUES)
    source_url: Series[str]
    retrieved_date: Series[str] = pa.Field(str_matches=_ISO_DATE)
    reference_year: Series[INT64] = pa.Field(
        ge=1990, le=2100, nullable=True
    )
    is_imputed: Series[BOOL]

    class Config:
        """Non-strict (real exports carry extra columns), type-coercing."""

        strict = False
        coerce = True


class PopulationShareSchema(pa.DataFrameModel):
    """DOSM ethnic population shares, used only for weighted national aggregates."""

    population: Series[str] = pa.Field(isin=_POPULATION_VALUES)
    share: Series[float] = pa.Field(ge=0.0, le=1.0)
    population_count: Series[INT64] = pa.Field(ge=0, nullable=True)
    reference_year: Series[INT64] = pa.Field(
        ge=1990, le=2100, nullable=True
    )
    source: Series[str] = pa.Field(isin=_SOURCE_VALUES)
    source_url: Series[str]
    retrieved_date: Series[str] = pa.Field(str_matches=_ISO_DATE)
    is_imputed: Series[bool]

    class Config:
        """Non-strict (real exports carry extra columns), type-coercing."""

        strict = False
        coerce = True


# ---------------------------------------------------------------------------
# Committed seed schemas
# ---------------------------------------------------------------------------


class SeedGeneDrugPairSchema(pa.DataFrameModel):
    """``data/seed/seed_gene_drug_pairs.csv`` — the curated problem statement.

    One row per *drug-gene pair*, so warfarin appears twice (``VKORC1`` and
    ``CYP2C9``). Phase 4's polypharmacy engine resolves a drug to its gene(s)
    through this table, which only works if the relation is normalised.
    """

    drug: Series[str]
    indication: Series[str]
    gene: Series[str]
    alleles: Series[str] = pa.Field(description="Pipe-separated risk alleles.")
    clinical_impact: Series[str]
    severity_category: Series[str] = pa.Field(isin=list(SEVERITY_CATEGORIES))
    malaysia_context: Series[str]

    class Config:
        """Strict: this file is curated by hand and must not drift."""

        strict = True
        coerce = True


class SeverityWeightSchema(pa.DataFrameModel):
    """``data/seed/severity_weights.csv`` — W_sev with its justification.

    The numeric weights are mirrored in ``config.yaml:policy.severity_weights``,
    which is what the code reads; this file carries the rationale so the
    judgement is reviewable, and a test asserts the two agree.
    """

    severity_category: Series[str] = pa.Field(isin=list(SEVERITY_CATEGORIES), unique=True)
    weight: Series[float] = pa.Field(ge=1.0, le=5.0)
    rationale: Series[str]

    class Config:
        """Strict."""

        strict = True
        coerce = True


class DrugSynonymSchema(pa.DataFrameModel):
    """``data/seed/drug_synonyms.csv`` — the controlled drug vocabulary.

    ``rxnorm_cui`` and ``atc_code`` are external identifiers. Rows where they
    have not yet been verified against RxNav and the WHO ATC index carry
    ``needs_verification=True`` and are reported by ``mypgx check-data``, rather
    than being presented as confirmed mappings.
    """

    raw_name: Series[str] = pa.Field(unique=True)
    generic_name: Series[str]
    rxnorm_cui: Series[str] = pa.Field(nullable=True)
    atc_code: Series[str] = pa.Field(nullable=True, str_matches=r"^[A-Z]\d{2}[A-Z]{2}\d{2}$")
    needs_verification: Series[BOOL]

    class Config:
        """Strict."""

        strict = True
        coerce = True


# ---------------------------------------------------------------------------
# Harmonised warehouse schemas
# ---------------------------------------------------------------------------


class AlleleFrequencySchema(pa.DataFrameModel):
    """The harmonised allele frequency table — the provenance-critical one.

    Every row states where its number came from, which population it describes,
    and whether it is a measurement or a proxy. ``is_imputed`` is the single
    flag every downstream consumer must be able to filter on, so it is
    non-nullable by construction.
    """

    gene: Series[str] = pa.Field(description="HGNC symbol, uppercase.")
    allele: Series[str] = pa.Field(description="Star allele or HLA allele, e.g. '*2', 'B*15:02'.")
    rsid: Series[str] = pa.Field(nullable=True, str_matches=_RSID)
    population: Series[str] = pa.Field(isin=_POPULATION_VALUES)
    cohort_label: Series[str] = pa.Field(description="Verbatim source sample-set name.")
    frequency: Series[float] = pa.Field(ge=0.0, le=1.0)
    sample_size_2n: Series[INT64] = pa.Field(ge=1, nullable=True)
    source: Series[str] = pa.Field(isin=_SOURCE_VALUES)
    source_url: Series[str]
    retrieved_date: Series[str] = pa.Field(str_matches=_ISO_DATE)
    is_imputed: Series[BOOL]
    imputation_note: Series[str] = pa.Field(
        nullable=True, description="Exact proxy used, e.g. 'gnomAD EAS proxy for malay'."
    )

    class Config:
        """Strict: this is the project's own table, so drift is a bug."""

        strict = True
        coerce = True

    @pa.dataframe_check(
        name="imputed_rows_name_their_proxy",
        error="every is_imputed=True row must name its proxy in imputation_note",
    )
    def _imputed_rows_name_their_proxy(cls, df: pd.DataFrame) -> bool:  # noqa: N805
        """An imputed frequency must say which proxy produced it.

        An unlabelled proxy is indistinguishable from a measurement, which is
        exactly the failure mode the provenance columns exist to prevent.
        """
        imputed = df.loc[df["is_imputed"].eq(True).fillna(False)]
        if imputed.empty:
            return True
        notes = imputed["imputation_note"]
        return bool(notes.notna().all() and (notes.astype(str).str.strip() != "").all())


class GeneDrugAnnotationSchema(pa.DataFrameModel):
    """The harmonised gene-drug annotation table joining PharmGKB to CPIC.

    All evidence levels are retained: simulations filter to
    ``is_primary_evidence``, while the ML layer needs the low-evidence rows as
    its negative class.
    """

    gene: Series[str]
    drug: Series[str] = pa.Field(description="Normalised generic lowercase name.")
    variant: Series[str] = pa.Field(nullable=True)
    rsid: Series[str] = pa.Field(nullable=True, str_matches=_RSID)
    pharmgkb_level: Series[str] = pa.Field(nullable=True, isin=list(PHARMGKB_LEVELS))
    cpic_level: Series[str] = pa.Field(nullable=True, isin=["A", "B", "C", "D", "A/B"])
    phenotype_category: Series[str] = pa.Field(nullable=True)
    is_primary_evidence: Series[BOOL]
    has_fda_label_flag: Series[BOOL]
    # Carried for the Phase 5 LEAKAGE AUDIT MODEL ONLY. PharmGKB's level of
    # evidence is partly a function of how many publications support the
    # annotation, so these two columns are proxies for the label the Phase 5
    # classifier predicts. They are null for CPIC-only rows, which have no
    # PharmGKB clinical annotation behind them.
    n_publications: Series[INT64] = pa.Field(nullable=True, ge=0)
    evidence_count: Series[INT64] = pa.Field(nullable=True, ge=0)
    source: Series[str] = pa.Field(isin=_SOURCE_VALUES)
    source_url: Series[str] = pa.Field(nullable=True)
    retrieved_date: Series[str] = pa.Field(str_matches=_ISO_DATE)

    class Config:
        """Strict."""

        strict = True
        coerce = True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

#: Maps a logical table name to its schema, so the ETL and ``check-data`` can
#: look one up without a chain of ``if`` statements.
SCHEMA_REGISTRY: dict[str, type[pa.DataFrameModel]] = {
    "provenance": ProvenanceSchema,
    "pharmgkb_clinical_annotations": PharmGKBClinicalAnnotationSchema,
    "pharmgkb_clinical_ann_alleles": PharmGKBClinicalAnnAlleleSchema,
    "pharmgkb_drug_labels": PharmGKBDrugLabelSchema,
    "cpic_gene_drug_pairs": CPICGeneDrugPairSchema,
    "cpic_allele_definitions": CPICAlleleDefinitionSchema,
    "cpic_frequencies": CPICFrequencySchema,
    "afnd": AFNDSchema,
    "gnomad": GnomADSchema,
    "ncd_prevalence": NCDPrevalenceSchema,
    "population_shares": PopulationShareSchema,
    "seed_gene_drug_pairs": SeedGeneDrugPairSchema,
    "severity_weights": SeverityWeightSchema,
    "drug_synonyms": DrugSynonymSchema,
    "allele_frequencies": AlleleFrequencySchema,
    "gene_drug_annotations": GeneDrugAnnotationSchema,
}


def validate(
    df: pd.DataFrame,
    schema: type[pa.DataFrameModel],
    *,
    context: str = "",
) -> pd.DataFrame:
    """Validate a DataFrame against a schema, raising a project-level error.

    Parameters
    ----------
    df : pandas.DataFrame
        Table to validate.
    schema : type
        A :class:`pandera.pandas.DataFrameModel` subclass.
    context : str, optional
        Human-readable identifier of what is being validated, usually a file
        path. Included in the error message so a failure names the file.

    Returns
    -------
    pandas.DataFrame
        The validated (and type-coerced) frame.

    Raises
    ------
    SchemaValidationError
        If validation fails, with pandera's failure cases in the message.
    """
    try:
        return schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        where = f" while validating {context}" if context else ""
        raise SchemaValidationError(
            f"{schema.__name__} validation failed{where}: "
            f"{summarise_failures(exc.failure_cases)}"
        ) from exc
    except pa.errors.SchemaError as exc:  # pragma: no cover - lazy=True normally wraps
        where = f" while validating {context}" if context else ""
        raise SchemaValidationError(
            f"{schema.__name__} validation failed{where}: {exc}"
        ) from exc


def summarise_failures(failure_cases: pd.DataFrame) -> str:
    """Condense pandera's failure-case table into one readable line.

    pandera reports one row per failing *cell*, so a wrong dtype on a 100-row
    column produces 100 rows and the default rendering truncates to ellipses.
    Grouping by column and check turns that into
    ``Line: dtype('str') (20 rows); Allele Frequency: less_than (3 rows)``.

    Parameters
    ----------
    failure_cases : pandas.DataFrame
        pandera's ``SchemaErrors.failure_cases`` table.

    Returns
    -------
    str
        Semicolon-separated ``column: check (n rows)`` summary, at most ten
        groups, with an example offending value for non-dtype checks.
    """
    if failure_cases.empty:  # pragma: no cover - defensive
        return "no failure cases reported"

    cases = failure_cases.copy()
    cases["column"] = cases["column"].fillna("<dataframe>")
    grouped = cases.groupby(["column", "check"], dropna=False, sort=True)
    parts: list[str] = []
    for (column, check), group in list(grouped)[:10]:
        detail = f"{column}: {check} ({len(group)} row(s)"
        if "dtype" not in str(check) and column != "<dataframe>":
            example = group["failure_case"].iloc[0]
            detail += f", e.g. {example!r}"
        parts.append(detail + ")")
    if grouped.ngroups > 10:
        parts.append(f"and {grouped.ngroups - 10} further check(s)")
    return "; ".join(parts)


def describe_schema(schema: type[pa.DataFrameModel]) -> dict[str, dict[str, Any]]:
    """Summarise a schema's columns for documentation and error messages.

    Parameters
    ----------
    schema : type
        A :class:`pandera.pandas.DataFrameModel` subclass.

    Returns
    -------
    dict
        Mapping of column name to ``{"dtype", "nullable", "required"}``.
    """
    built = schema.to_schema()
    return {
        name: {
            "dtype": str(column.dtype),
            "nullable": bool(column.nullable),
            "required": bool(column.required),
        }
        for name, column in built.columns.items()
    }
