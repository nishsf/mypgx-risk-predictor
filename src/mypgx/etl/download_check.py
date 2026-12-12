"""Verify presence, checksums and schemas of input files already on disk.

This module **never downloads anything**. PharmGKB requires accepting a licence
and AFND requires interactive queries, so neither can be fetched
programmatically; ``data/raw/README.md`` gives a human the exact pages to open
and filenames to produce. The only automation permitted around raw data is what
happens here: checking that the files exist, hashing them, and validating their
schemas.

In sample mode the same checks run against the committed synthetic dataset, so a
fresh clone can prove the whole pipeline wiring works with zero downloads.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pandas as pd
import pandera.pandas as pa

from mypgx.constants import SYNTHETIC_SOURCE_TAG
from mypgx.logging_utils import file_sha256, get_logger
from mypgx.schemas import (
    AFNDSchema,
    CPICAlleleDefinitionSchema,
    CPICFrequencySchema,
    CPICGeneDrugPairSchema,
    DrugSynonymSchema,
    GnomADSchema,
    NCDPrevalenceSchema,
    PharmGKBClinicalAnnAlleleSchema,
    PharmGKBClinicalAnnotationSchema,
    PharmGKBDrugLabelSchema,
    PopulationShareSchema,
    ProvenanceSchema,
    SchemaValidationError,
    SeedGeneDrugPairSchema,
    SeverityWeightSchema,
    validate,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config

__all__ = [
    "ExpectedFile",
    "FileCheck",
    "InputReport",
    "check_inputs",
    "expected_files",
]

logger = get_logger(__name__)

#: Where an expected file is rooted: the mode-dependent input directory, the
#: mode-dependent external-data directory, or the always-committed seed dir.
FileRoot = Literal["input", "external", "seed"]

#: Star-allele-defining variants whose gnomAD exports the pipeline consumes.
#: Keyed by rsID so the filename and the schema check agree.
GNOMAD_VARIANTS: dict[str, tuple[str, str]] = {
    "rs4244285": ("CYP2C19", "*2"),
    "rs4986893": ("CYP2C19", "*3"),
    "rs12248560": ("CYP2C19", "*17"),
    "rs1799853": ("CYP2C9", "*2"),
    "rs1057910": ("CYP2C9", "*3"),
    # The allele name must match the CPIC allele definition table's spelling
    # exactly. gnomAD calling this "-1639G>A" while CPIC calls it "-1639A" would
    # leave two rows for one variant that survive de-duplication (different
    # allele names) and then both get summed into q_LoF, doubling the frequency.
    "rs9923231": ("VKORC1", "-1639A"),
    "rs4149056": ("SLCO1B1", "*5"),
}

#: AFND populations queried for HLA-B, one export each.
AFND_POPULATIONS: tuple[str, ...] = ("malay", "chinese", "indian")

#: Files whose every row must carry a frequency with provenance. In sample mode
#: these are additionally asserted to be tagged SYNTHETIC_SAMPLE.
_FREQUENCY_BEARING: frozenset[str] = frozenset(
    {"afnd", "gnomad", "cpic_frequencies", "ncd_prevalence", "population_shares"}
)


@dataclass(frozen=True)
class ExpectedFile:
    """One file the ETL expects to find on disk.

    Attributes
    ----------
    key : str
        Stable identifier, used as the manifest key and in log messages.
    relative_path : str
        Path relative to ``root``, using forward slashes.
    root : {"input", "external", "seed"}
        Which directory the path is relative to.
    schema_name : str
        Key into the schema table; ``""`` means no schema validation.
    required : bool
        Whether a missing file makes the whole check fail.
    description : str
        One line describing what the file is and where a human gets it.
    read_kwargs : dict
        Reader overrides. Only ``sep`` is honoured, for PharmGKB's TSV exports.
    """

    key: str
    relative_path: str
    root: FileRoot
    schema_name: str
    required: bool
    description: str
    read_kwargs: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class FileCheck:
    """The result of inspecting one expected file.

    Attributes
    ----------
    expected : ExpectedFile
        The specification this result corresponds to.
    path : Path
        Absolute path that was inspected.
    present : bool
        Whether the file exists.
    size_bytes : int or None
        File size, or ``None`` when absent.
    sha256 : str
        Hex digest, or ``"MISSING"`` when absent.
    row_count : int or None
        Number of data rows, or ``None`` when the file was not read.
    schema_ok : bool or None
        ``True`` when the file validated, ``False`` when it failed, ``None``
        when no schema applies or the file is absent.
    message : str
        Failure detail, empty on success.
    """

    expected: ExpectedFile
    path: Path
    present: bool
    size_bytes: int | None
    sha256: str
    row_count: int | None
    schema_ok: bool | None
    message: str

    @property
    def ok(self) -> bool:
        """Whether this file passes: present (if required) and schema-valid."""
        if not self.present:
            return not self.expected.required
        return self.schema_ok is not False


@dataclass(frozen=True)
class InputReport:
    """Aggregate result of :func:`check_inputs`.

    Attributes
    ----------
    data_mode : str
        ``"sample"`` or ``"real"``.
    input_dir : Path
        Directory the mode-dependent inputs were read from.
    checks : list of FileCheck
        One entry per expected file, in declaration order.
    notes : list of str
        Non-fatal observations, e.g. unverified vocabulary identifiers.
    """

    data_mode: str
    input_dir: Path
    checks: list[FileCheck]
    notes: list[str]

    @property
    def ok(self) -> bool:
        """Whether every required file is present and every schema validated."""
        return all(check.ok for check in self.checks)

    @property
    def missing_required(self) -> list[FileCheck]:
        """Required files that are absent."""
        return [c for c in self.checks if c.expected.required and not c.present]

    @property
    def schema_failures(self) -> list[FileCheck]:
        """Files that are present but failed schema validation."""
        return [c for c in self.checks if c.schema_ok is False]

    def to_manifest_inputs(self) -> dict[str, str]:
        """Return a ``{key: path}`` mapping for :func:`write_run_manifest`."""
        return {c.expected.key: str(c.path) for c in self.checks if c.present}

    def as_frame(self) -> pd.DataFrame:
        """Render the report as a DataFrame, one row per expected file."""
        frame: pd.DataFrame = pd.DataFrame(
            [
                {
                    "key": c.expected.key,
                    "path": c.expected.relative_path,
                    "root": c.expected.root,
                    "required": c.expected.required,
                    "present": c.present,
                    "rows": c.row_count,
                    "schema_ok": c.schema_ok,
                    "sha256": c.sha256[:12] if c.present else "-",
                    "note": c.message,
                }
                for c in self.checks
            ]
        )
        return frame


#: Schema lookup for expected files. Separate from
#: :data:`mypgx.schemas.SCHEMA_REGISTRY` because several expected files share one
#: schema (every gnomAD variant export, every AFND population export).
_SCHEMAS: dict[str, type[pa.DataFrameModel]] = {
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
}

_TSV: dict[str, object] = {"sep": "\t"}


def expected_files(cfg: Config) -> list[ExpectedFile]:
    """Enumerate every file the ETL expects, for the configured gene list.

    The list is derived from ``config.yaml:genes`` rather than hard-coded, so
    adding a gene adds its CPIC allele-definition and frequency tables to the
    check automatically.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    list of ExpectedFile
        Declaration-ordered specifications.
    """
    files: list[ExpectedFile] = [
        ExpectedFile(
            key="provenance",
            relative_path="provenance.csv",
            root="input",
            schema_name="provenance",
            required=True,
            description=(
                "Human-maintained sidecar: source, URL, retrieval date, sample-set "
                "name and sample size (2n) for every file in this directory."
            ),
        ),
        ExpectedFile(
            key="pharmgkb_clinical_annotations",
            relative_path="pharmgkb/clinical_annotations.tsv",
            root="input",
            schema_name="pharmgkb_clinical_annotations",
            required=True,
            description="PharmGKB clinical annotations, levels 1A-4.",
            read_kwargs=dict(_TSV),
        ),
        ExpectedFile(
            key="pharmgkb_clinical_ann_alleles",
            relative_path="pharmgkb/clinical_ann_alleles.tsv",
            root="input",
            schema_name="pharmgkb_clinical_ann_alleles",
            required=True,
            description="PharmGKB per-genotype annotation text and allele function.",
            read_kwargs=dict(_TSV),
        ),
        ExpectedFile(
            key="pharmgkb_drug_labels",
            relative_path="pharmgkb/drugLabels.tsv",
            root="input",
            schema_name="pharmgkb_drug_labels",
            required=True,
            description="PharmGKB regulator drug-label annotations and testing levels.",
            read_kwargs=dict(_TSV),
        ),
        ExpectedFile(
            key="cpic_gene_drug_pairs",
            relative_path="cpic/cpic_gene-drug_pairs.csv",
            root="input",
            schema_name="cpic_gene_drug_pairs",
            required=True,
            description="CPIC gene-drug pair assignments and levels.",
        ),
    ]

    for gene in cfg.genes:
        files.append(
            ExpectedFile(
                key=f"cpic_allele_definitions_{gene}",
                relative_path=f"cpic/{gene}_allele_definition_table.csv",
                root="input",
                schema_name="cpic_allele_definitions",
                required=True,
                description=f"CPIC {gene} allele definitions (XLSX exported to CSV).",
            )
        )
    for gene in cfg.genes:
        files.append(
            ExpectedFile(
                key=f"cpic_frequencies_{gene}",
                relative_path=f"cpic/{gene}_frequency_table.csv",
                root="input",
                schema_name="cpic_frequencies",
                required=True,
                description=f"CPIC {gene} allele frequencies by biogeographic group.",
            )
        )

    for population in AFND_POPULATIONS:
        files.append(
            ExpectedFile(
                key=f"afnd_hlab_{population}",
                relative_path=f"afnd/afnd_hlab_{population}.csv",
                root="input",
                schema_name="afnd",
                required=True,
                description=(
                    f"AFND HLA-B allele frequency query export for the {population} "
                    "population; record the verbatim sample-set name and 2n."
                ),
            )
        )

    for rsid, (gene, allele) in GNOMAD_VARIANTS.items():
        files.append(
            ExpectedFile(
                key=f"gnomad_{rsid}",
                relative_path=f"gnomad/gnomad_{rsid}.csv",
                root="input",
                schema_name="gnomad",
                required=True,
                description=f"gnomAD population frequencies for {gene} {allele} ({rsid}).",
            )
        )

    files.extend(
        [
            ExpectedFile(
                key="ncd_prevalence",
                relative_path="ncd_prevalence.csv",
                root="external",
                schema_name="ncd_prevalence",
                required=True,
                description="OpenDOSM / NHMS non-communicable disease prevalence.",
            ),
            ExpectedFile(
                key="population_shares",
                relative_path="population_shares.csv",
                root="external",
                schema_name="population_shares",
                required=True,
                description="DOSM ethnic population shares for national weighting.",
            ),
            ExpectedFile(
                key="seed_gene_drug_pairs",
                relative_path="seed_gene_drug_pairs.csv",
                root="seed",
                schema_name="seed_gene_drug_pairs",
                required=True,
                description="Curated seed drug-gene pairs (committed).",
            ),
            ExpectedFile(
                key="severity_weights",
                relative_path="severity_weights.csv",
                root="seed",
                schema_name="severity_weights",
                required=True,
                description="Clinical severity weights with rationale (committed).",
            ),
            ExpectedFile(
                key="drug_synonyms",
                relative_path="drug_synonyms.csv",
                root="seed",
                schema_name="drug_synonyms",
                required=True,
                description="Controlled drug vocabulary: raw name to generic name (committed).",
            ),
        ]
    )
    return files


def _resolve_root(cfg: Config, root: FileRoot) -> Path:
    """Map a :data:`FileRoot` to an absolute directory.

    Parameters
    ----------
    cfg : Config
        Active configuration.
    root : {"input", "external", "seed"}
        Logical root name.

    Returns
    -------
    Path
        Absolute directory path.
    """
    if root == "input":
        return cfg.input_dir
    if root == "external":
        return cfg.external_dir
    return cfg.seed_dir


def _read_table(path: Path, expected: ExpectedFile) -> pd.DataFrame:
    """Read one input file into a DataFrame without inferring away provenance.

    Booleans are parsed from the usual textual spellings, and ``retrieved_date``
    is kept as a string so that ISO-8601 formatting can be validated rather than
    silently reformatted by a date parser.

    Parameters
    ----------
    path : Path
        File to read.
    expected : ExpectedFile
        Specification, for its ``read_kwargs``.

    Returns
    -------
    pandas.DataFrame
        The parsed table.
    """
    return pd.read_csv(
        path,
        sep=str(expected.read_kwargs.get("sep", ",")),
        dtype_backend="numpy_nullable",
        keep_default_na=True,
        true_values=["true", "True", "TRUE", "yes", "Y"],
        false_values=["false", "False", "FALSE", "no", "N"],
    )


def _check_one(cfg: Config, expected: ExpectedFile) -> FileCheck:
    """Inspect a single expected file: presence, hash, row count, schema.

    Parameters
    ----------
    cfg : Config
        Active configuration.
    expected : ExpectedFile
        Specification to check.

    Returns
    -------
    FileCheck
        Result record. Never raises: a failure is data in the report, so that
        ``check-data`` can show every problem at once rather than the first.
    """
    path = (_resolve_root(cfg, expected.root) / expected.relative_path).resolve()
    if not path.is_file():
        return FileCheck(
            expected=expected,
            path=path,
            present=False,
            size_bytes=None,
            sha256="MISSING",
            row_count=None,
            schema_ok=None,
            message="absent",
        )

    size = path.stat().st_size
    digest = file_sha256(path)

    if not expected.schema_name:
        return FileCheck(expected, path, True, size, digest, None, None, "")

    try:
        frame = _read_table(path, expected)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        return FileCheck(expected, path, True, size, digest, None, False, f"unreadable: {exc}")

    schema = _SCHEMAS[expected.schema_name]
    try:
        validate(frame, schema, context=expected.relative_path)
    except SchemaValidationError as exc:
        first_line = str(exc).splitlines()[0]
        return FileCheck(expected, path, True, size, digest, len(frame), False, first_line)

    message = ""
    if cfg.data_mode == "sample" and expected.schema_name in _FREQUENCY_BEARING:
        problem = _assert_sample_is_labelled_synthetic(frame, expected)
        if problem:
            return FileCheck(expected, path, True, size, digest, len(frame), False, problem)
        message = "synthetic, labelled"

    return FileCheck(expected, path, True, size, digest, len(frame), True, message)


def _assert_sample_is_labelled_synthetic(
    frame: pd.DataFrame, expected: ExpectedFile
) -> str:
    """Check that a sample-mode frequency file is labelled as synthetic.

    Synthetic placeholder values are permitted only inside ``data/sample/``, only
    with ``source="SYNTHETIC_SAMPLE"`` and ``is_imputed=True``. An unlabelled
    synthetic frequency is the single most dangerous thing this project could
    produce, so it is a hard failure rather than a warning.

    Parameters
    ----------
    frame : pandas.DataFrame
        The parsed file.
    expected : ExpectedFile
        Specification, used only for the message.

    Returns
    -------
    str
        Empty when correctly labelled, otherwise a description of the problem.
        Files that carry no ``source`` column at all are accepted: AFND and
        gnomAD exports get their provenance from ``provenance.csv``.
    """
    if "source" in frame.columns:
        offenders = frame.loc[frame["source"].astype(str) != SYNTHETIC_SOURCE_TAG]
        if not offenders.empty:
            return (
                f"{len(offenders)} row(s) in {expected.relative_path} are not tagged "
                f"source={SYNTHETIC_SOURCE_TAG}; synthetic data must be labelled"
            )
    if "is_imputed" in frame.columns and not frame["is_imputed"].astype(bool).all():
        return (
            f"{expected.relative_path} has rows with is_imputed=False; every synthetic "
            "sample row must be flagged as imputed"
        )
    return ""


def _collect_notes(cfg: Config, checks: list[FileCheck]) -> list[str]:
    """Gather non-fatal observations about the inputs.

    Parameters
    ----------
    cfg : Config
        Active configuration.
    checks : list of FileCheck
        Completed checks, used to find the vocabulary file.

    Returns
    -------
    list of str
        Human-readable notes, empty when there is nothing to report.
    """
    notes: list[str] = []
    if cfg.data_mode == "sample":
        notes.append(
            "SYNTHETIC SAMPLE DATA — every number produced in this mode is "
            "synthetic and labelled as such. Flip data_mode to 'real' after "
            "following data/raw/README.md."
        )

    vocabulary = next((c for c in checks if c.expected.key == "drug_synonyms"), None)
    if vocabulary is not None and vocabulary.present and vocabulary.schema_ok:
        with vocabulary.path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        unverified = [r["raw_name"] for r in rows if r.get("needs_verification") == "true"]
        if unverified:
            notes.append(
                f"{len(unverified)} drug vocabulary row(s) have unverified RxNorm/ATC "
                "identifiers (needs_verification=true); verify against RxNav and the "
                "WHO ATC index before relying on drug_atc_level1 as a feature."
            )
    return notes


def check_inputs(cfg: Config) -> InputReport:
    """Inspect ``cfg.input_dir`` for every file the ETL expects.

    Reports per file: present, size, SHA-256, row count and schema validity.
    **Never downloads anything.** In sample mode it additionally asserts that
    every frequency-bearing file is labelled ``SYNTHETIC_SAMPLE`` with
    ``is_imputed=True``.

    Parameters
    ----------
    cfg : Config
        Active configuration; ``data_mode`` decides which directory is read.

    Returns
    -------
    InputReport
        Aggregate report. Does not raise on missing or invalid files — the
        caller decides the exit code, so every problem is shown at once.
    """
    logger.info(
        "Checking inputs: mode=%s input_dir=%s external_dir=%s",
        cfg.data_mode,
        cfg.input_dir,
        cfg.external_dir,
    )
    checks = [_check_one(cfg, expected) for expected in expected_files(cfg)]
    return InputReport(
        data_mode=cfg.data_mode,
        input_dir=cfg.input_dir,
        checks=checks,
        notes=_collect_notes(cfg, checks),
    )
