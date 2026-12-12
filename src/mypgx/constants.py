"""Controlled vocabularies: gene lists, evidence levels, phenotypes, risk models.

Values that a reviewer might want to change (which genes, which evidence levels
count as primary, severity weights) live in ``config.yaml``. What lives here are
the *enumerations themselves* — the closed sets of legal values that the schemas
validate against and that the code branches on.
"""

from __future__ import annotations

from enum import Enum
from typing import Final

__all__ = [
    "HLA_GENES",
    "IMPUTATION_PROXY",
    "PHARMGKB_LEVELS",
    "SEVERITY_CATEGORIES",
    "SYNTHETIC_SOURCE_TAG",
    "ActionabilityTier",
    "CPICLevel",
    "Cohort",
    "DataSource",
    "GenotypeCode",
    "MetaboliserPhenotype",
    "PathwayClass",
    "PhenotypeCategory",
    "RiskModel",
    "SeverityCategory",
    "VariantFunction",
]

# --------------------------------------------------------------------------
# Genes
# --------------------------------------------------------------------------

#: Genes handled as carrier-status (one copy confers risk) rather than as
#: metaboliser phenotypes. Drives the default risk model in config.yaml.
HLA_GENES: Final[frozenset[str]] = frozenset({"HLA-A", "HLA-B", "HLA-C", "HLA-DRB1"})

#: Prefix identifying cytochrome P450 genes, used for the ``is_cyp`` feature.
CYP_PREFIX: Final[str] = "CYP"


class RiskModel(str, Enum):
    """How a risk allele frequency maps to a population risk probability.

    Attributes
    ----------
    RECESSIVE
        ``q**2`` — only homozygous variant carriers are at actionable risk.
    DOMINANT_CARRIER
        ``2pq + q**2`` — a single copy suffices. Correct for HLA-B*15:02 and
        HLA-B*58:01, where one allele confers the SJS/TEN risk.
    ADDITIVE_INTERMEDIATE
        ``q**2 + w * 2pq`` — homozygotes weighted 1.0, heterozygotes weighted by
        a configurable intermediate factor. Models CYP2C19-style dose-response
        where intermediate metabolisers carry partial actionable risk.
    """

    RECESSIVE = "recessive"
    DOMINANT_CARRIER = "dominant_carrier"
    ADDITIVE_INTERMEDIATE = "additive_intermediate"


class GenotypeCode(int, Enum):
    """Integer codes used for the ``int8`` genotype matrices in the simulation.

    Stored as ``int8`` so that 100,000 patients x 6 genes stays trivial in RAM.
    """

    WILDTYPE = 0
    HETEROZYGOUS = 1
    HOMOZYGOUS_VARIANT = 2


class MetaboliserPhenotype(str, Enum):
    """CPIC-style metaboliser phenotype labels."""

    NORMAL = "normal_metaboliser"
    INTERMEDIATE = "intermediate_metaboliser"
    POOR = "poor_metaboliser"
    RAPID = "rapid_metaboliser"
    ULTRARAPID = "ultrarapid_metaboliser"
    INDETERMINATE = "indeterminate"


# --------------------------------------------------------------------------
# Cohorts and provenance
# --------------------------------------------------------------------------


class Cohort(str, Enum):
    """Population cohorts modelled by the simulation layer.

    ``EAS`` and ``SAS`` are gnomAD continental groupings retained because they
    are the imputation proxies; they are never presented as Malaysian cohorts.
    """

    MALAY = "malay"
    CHINESE = "chinese"
    INDIAN = "indian"
    EUROPEAN = "european"
    EAS = "eas"
    SAS = "sas"
    NATIONAL = "national"


#: Proxy used when a Malaysian ethnic sub-group has no recorded frequency.
#: Imputed rows always carry ``is_imputed=True`` and name the proxy in
#: ``imputation_note``; they are excludable by a single flag everywhere.
IMPUTATION_PROXY: Final[dict[str, str]] = {
    Cohort.MALAY.value: Cohort.EAS.value,
    Cohort.CHINESE.value: Cohort.EAS.value,
    Cohort.INDIAN.value: Cohort.SAS.value,
}


class DataSource(str, Enum):
    """Permitted values of the mandatory ``source`` provenance column."""

    AFND = "AFND"
    GNOMAD = "gnomAD"
    CPIC = "CPIC"
    PHARMGKB = "PharmGKB"
    DOSM = "DOSM"
    NHMS = "NHMS"
    SYNTHETIC_SAMPLE = "SYNTHETIC_SAMPLE"


#: Tag marking a row as synthetic. Permitted only inside ``data/sample/``, and
#: any result derived from such a row must be visibly labelled in the app and
#: in reports.
SYNTHETIC_SOURCE_TAG: Final[str] = DataSource.SYNTHETIC_SAMPLE.value


# --------------------------------------------------------------------------
# Evidence levels
# --------------------------------------------------------------------------


class PharmGKBLevel(str, Enum):
    """PharmGKB clinical annotation levels of evidence."""

    L1A = "1A"
    L1B = "1B"
    L2A = "2A"
    L2B = "2B"
    L3 = "3"
    L4 = "4"


class CPICLevel(str, Enum):
    """CPIC gene-drug pair assignment levels."""

    A = "A"
    B = "B"
    C = "C"
    D = "D"
    A_B = "A/B"


#: Ordered PharmGKB levels, strongest first. Ordering is explicit rather than
#: relying on enum declaration order being meaningful to consumers.
PHARMGKB_LEVELS: Final[tuple[str, ...]] = ("1A", "1B", "2A", "2B", "3", "4")


class ActionabilityTier(int, Enum):
    """Ordinal actionability tier used by the optional ordinal ML variant.

    The binary ``clinical_actionable`` target is derived from the same evidence
    levels, which makes any evidence-level feature leakage — see
    ``docs/assumptions.md``.
    """

    NONE = 0
    INFORMATIVE = 1
    ADVISORY = 2
    REQUIRED = 3


# --------------------------------------------------------------------------
# Feature vocabularies
# --------------------------------------------------------------------------


class PhenotypeCategory(str, Enum):
    """PharmGKB phenotype category of a variant-drug association."""

    TOXICITY = "toxicity"
    EFFICACY = "efficacy"
    DOSAGE = "dosage"
    METABOLISM_PK = "metabolism_pk"
    OTHER = "other"


class PathwayClass(str, Enum):
    """Mechanistic class of the gene, used as a one-hot ML feature."""

    CYP450 = "CYP450"
    HLA = "HLA"
    TRANSPORTER = "transporter"
    PHARMACODYNAMIC = "VKORC1-pharmacodynamic"
    OTHER = "other"


class VariantFunction(str, Enum):
    """CPIC allele functional status."""

    NO_FUNCTION = "no_function"
    DECREASED = "decreased"
    NORMAL = "normal"
    INCREASED = "increased"
    UNKNOWN = "unknown"


# --------------------------------------------------------------------------
# Severity
# --------------------------------------------------------------------------


class SeverityCategory(str, Enum):
    """Clinical consequence category keying ``policy.severity_weights``.

    The numeric weights are a judgement call and live in ``config.yaml`` so the
    sensitivity analysis can perturb them; only the category names are fixed.
    """

    SJS_TEN = "sjs_ten"
    MAJOR_BLEEDING = "major_bleeding"
    THROMBOTIC_EVENT = "thrombotic_event"
    MYOPATHY_RHABDOMYOLYSIS = "myopathy_rhabdomyolysis"
    THERAPEUTIC_FAILURE = "therapeutic_failure"
    ALTERED_CLEARANCE = "altered_clearance"


#: Tuple form of the severity categories, for schema validation.
SEVERITY_CATEGORIES: Final[tuple[str, ...]] = tuple(c.value for c in SeverityCategory)


# --------------------------------------------------------------------------
# Warehouse table names
# --------------------------------------------------------------------------

#: Tables written to Parquet and loaded into DuckDB by the ETL (Phase 2).
WAREHOUSE_TABLES: Final[tuple[str, ...]] = (
    "gene_drug_annotations",
    "allele_frequencies",
    "cpic_pairs",
    "drug_labels",
    "drug_vocabulary",
    "ncd_prevalence",
    "population_shares",
    "seed_gene_drug_pairs",
)

#: Mandatory provenance columns on every frequency-bearing table. Enforced by
#: the schemas in :mod:`mypgx.schemas`; no row may have these null.
PROVENANCE_COLUMNS: Final[tuple[str, ...]] = (
    "source",
    "population",
    "is_imputed",
    "source_url",
    "retrieved_date",
)
