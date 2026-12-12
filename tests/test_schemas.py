"""Tests for table schemas and the input check.

The central claim these tests defend is that nothing fabricated can enter the
pipeline unlabelled: every frequency carries provenance, every imputed value
names its proxy, and every synthetic sample row is tagged ``SYNTHETIC_SAMPLE``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest
import yaml

from mypgx.config import Config
from mypgx.constants import PROVENANCE_COLUMNS, SEVERITY_CATEGORIES, SYNTHETIC_SOURCE_TAG
from mypgx.etl.download_check import (
    AFND_POPULATIONS,
    GNOMAD_VARIANTS,
    check_inputs,
    expected_files,
)
from mypgx.schemas import (
    AlleleFrequencySchema,
    SchemaValidationError,
    SeedGeneDrugPairSchema,
    describe_schema,
    summarise_failures,
    validate,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _frequency_row(**overrides: object) -> dict[str, object]:
    """Return one valid harmonised allele-frequency row, with overrides applied."""
    row: dict[str, object] = {
        "gene": "CYP2C19",
        "allele": "*2",
        "rsid": "rs4244285",
        "population": "malay",
        "cohort_label": "Malaysia Peninsular Malay (synthetic sample set)",
        "frequency": 0.31,
        "sample_size_2n": 620,
        "source": "AFND",
        "source_url": "https://example.invalid/synthetic-sample-data",
        "retrieved_date": "2026-12-13",
        "is_imputed": False,
        "imputation_note": None,
    }
    row.update(overrides)
    return row


def _frequency_frame(*rows: dict[str, object]) -> pd.DataFrame:
    """Build an allele-frequency DataFrame from row dicts."""
    return pd.DataFrame(list(rows) or [_frequency_row()])


# ---------------------------------------------------------------------------
# AlleleFrequencySchema — the provenance-critical table
# ---------------------------------------------------------------------------


def test_valid_frequency_row_passes() -> None:
    """A fully provenance-stamped row validates."""
    validated = validate(_frequency_frame(), AlleleFrequencySchema)
    assert len(validated) == 1


@pytest.mark.parametrize("bad_frequency", [-0.01, 1.01, 2.0])
def test_frequency_outside_unit_interval_rejected(bad_frequency: float) -> None:
    """A frequency is a proportion; a percentage slipping through would be silent."""
    with pytest.raises(SchemaValidationError, match="frequency"):
        validate(_frequency_frame(_frequency_row(frequency=bad_frequency)), AlleleFrequencySchema)


@pytest.mark.parametrize("column", ["source", "population", "is_imputed"])
def test_null_provenance_is_rejected(column: str) -> None:
    """No row may omit source, population or is_imputed."""
    with pytest.raises(SchemaValidationError, match=column):
        validate(_frequency_frame(_frequency_row(**{column: None})), AlleleFrequencySchema)


def test_mandatory_provenance_columns_are_all_present_and_non_nullable() -> None:
    """Every column named in PROVENANCE_COLUMNS is required and non-nullable."""
    described = describe_schema(AlleleFrequencySchema)
    for column in PROVENANCE_COLUMNS:
        assert column in described, f"{column} missing from AlleleFrequencySchema"
        assert described[column]["required"] is True
        assert described[column]["nullable"] is False, f"{column} must not be nullable"


def test_imputed_row_must_name_its_proxy() -> None:
    """An is_imputed=True row with no imputation_note is rejected.

    An unlabelled proxy is indistinguishable from a measurement, which is the
    exact failure the provenance columns exist to prevent.
    """
    with pytest.raises(SchemaValidationError, match="must name its proxy"):
        validate(
            _frequency_frame(
                _frequency_row(is_imputed=True, imputation_note=None, source="gnomAD")
            ),
            AlleleFrequencySchema,
        )


def test_imputed_row_with_a_named_proxy_passes() -> None:
    """A correctly labelled proxy row is accepted."""
    frame = _frequency_frame(
        _frequency_row(
            is_imputed=True,
            imputation_note="gnomAD EAS proxy for malay",
            source="gnomAD",
        )
    )
    assert len(validate(frame, AlleleFrequencySchema)) == 1


def test_blank_imputation_note_is_rejected() -> None:
    """Whitespace does not count as naming the proxy."""
    with pytest.raises(SchemaValidationError, match="must name its proxy"):
        validate(
            _frequency_frame(_frequency_row(is_imputed=True, imputation_note="   ")),
            AlleleFrequencySchema,
        )


@pytest.mark.parametrize("bad_rsid", ["RS4244285", "4244285", "rsABC", "rs"])
def test_malformed_rsid_rejected(bad_rsid: str) -> None:
    """rsIDs are lowercase 'rs' plus digits; anything else breaks the join key."""
    with pytest.raises(SchemaValidationError, match="rsid"):
        validate(_frequency_frame(_frequency_row(rsid=bad_rsid)), AlleleFrequencySchema)


def test_null_rsid_allowed_for_hla() -> None:
    """HLA alleles have no defining rsID, so a null is legitimate there."""
    frame = _frequency_frame(
        _frequency_row(gene="HLA-B", allele="B*15:02", rsid=None, source="AFND")
    )
    assert len(validate(frame, AlleleFrequencySchema)) == 1


@pytest.mark.parametrize("bad_date", ["13-12-2026", "2026/12/13", "Dec 2026", "2026-12"])
def test_retrieved_date_must_be_iso8601(bad_date: str) -> None:
    """A non-ISO retrieval date makes provenance unsortable and ambiguous."""
    with pytest.raises(SchemaValidationError, match="retrieved_date"):
        validate(_frequency_frame(_frequency_row(retrieved_date=bad_date)), AlleleFrequencySchema)


def test_unknown_source_rejected() -> None:
    """Only the enumerated publishers (and the synthetic tag) are permitted."""
    with pytest.raises(SchemaValidationError, match="source"):
        validate(_frequency_frame(_frequency_row(source="my_spreadsheet")), AlleleFrequencySchema)


def test_unknown_population_rejected() -> None:
    """Cohort labels are a closed set, so a typo cannot create a silent new cohort."""
    with pytest.raises(SchemaValidationError, match="population"):
        validate(_frequency_frame(_frequency_row(population="malaysian")), AlleleFrequencySchema)


def test_extra_column_rejected_on_harmonised_table() -> None:
    """The project's own tables are strict: an unexpected column is a bug."""
    frame = _frequency_frame()
    frame["surprise"] = 1
    with pytest.raises(SchemaValidationError):
        validate(frame, AlleleFrequencySchema)


def test_sample_size_may_be_null_but_not_zero() -> None:
    """A sample size of zero would make the bootstrap undefined."""
    ok = _frequency_frame(_frequency_row(sample_size_2n=None))
    assert len(validate(ok, AlleleFrequencySchema)) == 1
    with pytest.raises(SchemaValidationError, match="sample_size_2n"):
        validate(_frequency_frame(_frequency_row(sample_size_2n=0)), AlleleFrequencySchema)


# ---------------------------------------------------------------------------
# summarise_failures
# ---------------------------------------------------------------------------


def test_summarise_failures_groups_by_column_and_check() -> None:
    """The failure summary is one line naming columns and row counts."""
    cases = pd.DataFrame(
        {
            "column": ["frequency", "frequency", "rsid"],
            "check": ["less_than_or_equal_to(1.0)"] * 2 + ["str_matches"],
            "failure_case": [1.5, 2.0, "RS1"],
        }
    )
    summary = summarise_failures(cases)
    assert "frequency" in summary
    assert "2 row(s)" in summary
    assert "rsid" in summary


# ---------------------------------------------------------------------------
# Seed tables
# ---------------------------------------------------------------------------


def test_seed_gene_drug_pairs_cover_the_problem_statement(cfg: Config) -> None:
    """All six seed drugs are present, one row per drug-gene pair."""
    frame = validate(
        pd.read_csv(cfg.seed_dir / "seed_gene_drug_pairs.csv"), SeedGeneDrugPairSchema
    )
    drugs = set(frame["drug"])
    assert drugs == {
        "clopidogrel",
        "allopurinol",
        "carbamazepine",
        "warfarin",
        "omeprazole",
        "simvastatin",
    }
    # Warfarin acts through two genes, so the relation must be normalised for
    # Phase 4 to resolve a drug to its gene(s).
    assert set(frame.loc[frame["drug"] == "warfarin", "gene"]) == {"VKORC1", "CYP2C9"}
    # At least two drugs must share CYP2C19 — this is what makes the
    # polypharmacy correlation correction non-trivial.
    shared = set(frame.loc[frame["gene"] == "CYP2C19", "drug"])
    assert {"clopidogrel", "omeprazole"} <= shared


def test_every_seed_gene_is_configured(cfg: Config) -> None:
    """No seed pair may reference a gene the simulation layer does not model."""
    frame = pd.read_csv(cfg.seed_dir / "seed_gene_drug_pairs.csv")
    assert set(frame["gene"]) <= set(cfg.genes)


def test_seed_severity_categories_are_known(cfg: Config) -> None:
    """Severity categories key into config.yaml:policy.severity_weights."""
    frame = pd.read_csv(cfg.seed_dir / "seed_gene_drug_pairs.csv")
    assert set(frame["severity_category"]) <= set(SEVERITY_CATEGORIES)


def test_severity_weights_csv_matches_config(cfg: Config) -> None:
    """The committed rationale table and config.yaml must not drift apart.

    The code reads ``config.yaml``; the CSV carries the justification. If the two
    disagree, the documented rationale no longer describes what ran.
    """
    frame = pd.read_csv(cfg.seed_dir / "severity_weights.csv")
    from_csv = dict(zip(frame["severity_category"], frame["weight"], strict=True))
    from_config = {str(k): float(v) for k, v in cfg.get("policy.severity_weights").items()}
    assert from_csv == pytest.approx(from_config)
    assert set(from_csv) == set(SEVERITY_CATEGORIES)


def test_every_severity_weight_has_a_rationale(cfg: Config) -> None:
    """A weight without a stated justification is an arbitrary number."""
    frame = pd.read_csv(cfg.seed_dir / "severity_weights.csv")
    assert (frame["rationale"].str.len() > 60).all()


def test_drug_synonyms_map_onto_themselves(cfg: Config) -> None:
    """Every generic name must itself be a key, so normalisation is idempotent."""
    frame = pd.read_csv(cfg.seed_dir / "drug_synonyms.csv", keep_default_na=False)
    assert set(frame["generic_name"]) <= set(frame["raw_name"])


def test_drug_synonyms_cover_the_seed_drugs(cfg: Config) -> None:
    """Phase 2 cannot normalise a seed drug that is absent from the vocabulary."""
    synonyms = pd.read_csv(cfg.seed_dir / "drug_synonyms.csv", keep_default_na=False)
    pairs = pd.read_csv(cfg.seed_dir / "seed_gene_drug_pairs.csv")
    assert set(pairs["drug"]) <= set(synonyms["generic_name"])


def test_unverified_vocabulary_identifiers_are_flagged(cfg: Config) -> None:
    """ATC codes transcribed by hand are marked for verification, not asserted.

    Presenting an unverified external identifier as confirmed is the same class
    of error as presenting a proxy frequency as a measurement.
    """
    with (cfg.seed_dir / "drug_synonyms.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with_atc = [r for r in rows if r["atc_code"]]
    assert with_atc, "expected at least some ATC codes"
    assert all(r["needs_verification"] == "true" for r in with_atc)
    # RxNorm CUIs are left empty rather than guessed.
    assert all(not r["rxnorm_cui"] for r in rows)


# ---------------------------------------------------------------------------
# check_inputs
# ---------------------------------------------------------------------------


def test_check_inputs_passes_on_the_committed_sample_dataset(cfg: Config) -> None:
    """A fresh clone validates end to end with zero downloads."""
    report = check_inputs(cfg)
    assert report.data_mode == "sample"
    assert report.ok, [
        (c.expected.relative_path, c.message) for c in report.checks if not c.ok
    ]
    assert not report.missing_required
    assert not report.schema_failures


def test_every_expected_file_is_present_in_sample_mode(cfg: Config) -> None:
    """The sample directory mirrors the raw directory's filenames exactly."""
    report = check_inputs(cfg)
    absent = [c.expected.relative_path for c in report.checks if not c.present]
    assert absent == []


def test_expected_files_derive_from_the_configured_gene_list(cfg: Config) -> None:
    """Adding a gene to config.yaml adds its CPIC tables to the check."""
    paths = [e.relative_path for e in expected_files(cfg)]
    for gene in cfg.genes:
        assert f"cpic/{gene}_allele_definition_table.csv" in paths
        assert f"cpic/{gene}_frequency_table.csv" in paths
    for population in AFND_POPULATIONS:
        assert f"afnd/afnd_hlab_{population}.csv" in paths
    for rsid in GNOMAD_VARIANTS:
        assert f"gnomad/gnomad_{rsid}.csv" in paths


def test_gnomad_variants_cover_the_configured_autosomal_genes(cfg: Config) -> None:
    """Every non-HLA configured gene has at least one defining variant export."""
    covered = {gene for gene, _ in GNOMAD_VARIANTS.values()}
    autosomal = {g for g in cfg.genes if not g.startswith("HLA")}
    assert autosomal <= covered


def test_report_records_sha256_and_row_counts(cfg: Config) -> None:
    """Checksums are real digests, so a changed input is detectable."""
    report = check_inputs(cfg)
    for check in report.checks:
        assert check.present
        assert len(check.sha256) == 64
        assert check.sha256 != "MISSING"
        if check.expected.schema_name:
            assert check.row_count is not None and check.row_count > 0


def test_report_frame_has_one_row_per_expected_file(cfg: Config) -> None:
    """The CLI renders this frame, so its shape is part of the contract."""
    report = check_inputs(cfg)
    frame = report.as_frame()
    assert len(frame) == len(expected_files(cfg))
    assert set(frame.columns) >= {"key", "path", "present", "schema_ok", "sha256"}


def test_sample_mode_note_warns_about_synthetic_data(cfg: Config) -> None:
    """The report itself says the numbers are synthetic."""
    report = check_inputs(cfg)
    assert any("SYNTHETIC SAMPLE DATA" in note for note in report.notes)


def test_missing_required_file_fails_the_report(cfg: Config, tmp_path: Path) -> None:
    """Pointing data_mode at an empty real directory fails rather than proceeding."""
    raw = tmp_path / "raw"
    raw.mkdir()
    real = Config(
        raw={
            **cfg.raw,
            "data_mode": "real",
            "paths": {**cfg.get("paths"), "data_raw": str(raw), "data_external": str(raw)},
        },
        root=cfg.root,
    )
    report = check_inputs(real)
    assert not report.ok
    assert report.missing_required
    # Seed files are committed, so they are found in either mode.
    found = {c.expected.key for c in report.checks if c.present}
    assert "seed_gene_drug_pairs" in found


def test_schema_failure_is_reported_not_raised(cfg: Config, tmp_path: Path) -> None:
    """check_inputs collects problems so every one is shown at once."""
    sample = tmp_path / "sample"
    (sample / "gnomad").mkdir(parents=True)
    (sample / "gnomad" / "gnomad_rs4244285.csv").write_text(
        "variant_id,rsid,gene,genetic_ancestry_group,allele_count,allele_number,"
        "allele_frequency\nv,NOT_AN_RSID,CYP2C19,eas,10,100,0.1\n",
        encoding="utf-8",
    )
    broken = Config(
        raw={**cfg.raw, "paths": {**cfg.get("paths"), "data_sample": str(sample)}},
        root=cfg.root,
    )
    report = check_inputs(broken)
    failures = {c.expected.key: c.message for c in report.schema_failures}
    assert "gnomad_rs4244285" in failures
    assert "rsid" in failures["gnomad_rs4244285"]


# ---------------------------------------------------------------------------
# The synthetic-labelling guarantee
# ---------------------------------------------------------------------------


def test_every_sample_frequency_file_is_tagged_synthetic(cfg: Config) -> None:
    """Synthetic data is permitted only when it says so, in every file."""
    tagged = 0
    for path in sorted(cfg.path("data_sample").rglob("*.csv")):
        frame = pd.read_csv(path, keep_default_na=False)
        if "source" not in frame.columns:
            continue
        assert set(frame["source"]) == {SYNTHETIC_SOURCE_TAG}, path
        tagged += 1
    assert tagged > 0


def test_sample_rows_are_flagged_as_imputed(cfg: Config) -> None:
    """is_imputed=True on every synthetic row makes them excludable by one flag."""
    for path in sorted(cfg.path("data_sample").rglob("*.csv")):
        frame = pd.read_csv(path)
        if "is_imputed" not in frame.columns:
            continue
        assert frame["is_imputed"].astype(str).str.lower().eq("true").all(), path


def test_unlabelled_synthetic_sample_data_fails_the_check(
    cfg: Config, tmp_path: Path
) -> None:
    """Sample-mode data that claims a real source is a hard failure.

    This is the single most dangerous thing the project could produce, so it is
    rejected rather than warned about.
    """
    sample = tmp_path / "sample"
    (sample / "gnomad").mkdir(parents=True)
    (sample / "gnomad" / "gnomad_rs4244285.csv").write_text(
        "variant_id,rsid,gene,genetic_ancestry_group,allele_count,allele_number,"
        "allele_frequency,source,is_imputed\n"
        "v,rs4244285,CYP2C19,eas,10,100,0.1,gnomAD,false\n",
        encoding="utf-8",
    )
    mislabelled = Config(
        raw={**cfg.raw, "paths": {**cfg.get("paths"), "data_sample": str(sample)}},
        root=cfg.root,
    )
    report = check_inputs(mislabelled)
    failure = next(c for c in report.schema_failures if c.expected.key == "gnomad_rs4244285")
    assert "SYNTHETIC_SAMPLE" in failure.message


def test_synthetic_tag_appears_throughout_the_sample_tree(cfg: Config) -> None:
    """The acceptance grep: SYNTHETIC_SAMPLE occurrences are greater than zero."""
    occurrences = sum(
        path.read_text(encoding="utf-8").count(SYNTHETIC_SOURCE_TAG)
        for path in cfg.path("data_sample").rglob("*")
        if path.is_file()
    )
    assert occurrences > 0


def test_sample_data_is_directionally_plausible(cfg: Config) -> None:
    """Southeast Asian loss-of-function burden exceeds the European reference.

    Charts drawn from the sample data should look sensible, even though the
    numbers are synthetic. This asserts the *direction* only — never that any
    value is real.
    """
    frame = pd.read_csv(cfg.path("data_sample") / "gnomad" / "gnomad_rs4244285.csv")
    freq = dict(zip(frame["genetic_ancestry_group"], frame["allele_frequency"], strict=True))
    assert freq["eas"] > freq["nfe"], "CYP2C19*2 should be commoner in East Asians"

    hla = pd.read_csv(cfg.path("data_sample") / "cpic" / "HLA-B_frequency_table.csv")
    b1502 = hla.loc[hla["allele"] == "B*15:02"].set_index("population_group")["frequency"]
    assert b1502["East Asian"] > b1502["European"]


def test_sample_data_contains_an_imputation_gap(cfg: Config) -> None:
    """A Malaysian sub-population is deliberately missing a frequency.

    Without a real gap, Phase 2's imputation path would never be exercised by the
    sample pipeline.
    """
    indian = pd.read_csv(cfg.path("data_sample") / "afnd" / "afnd_hlab_indian.csv")
    malay = pd.read_csv(cfg.path("data_sample") / "afnd" / "afnd_hlab_malay.csv")
    assert "B*58:01" in set(malay["Allele"])
    assert "B*58:01" not in set(indian["Allele"])


def test_sample_annotations_have_enough_gene_groups_for_grouped_cv(cfg: Config) -> None:
    """Phase 5 groups CV folds by gene, which needs more genes than folds."""
    annotations = pd.read_csv(
        cfg.path("data_sample") / "pharmgkb" / "clinical_annotations.tsv", sep="\t"
    )
    assert annotations["Gene"].nunique() > int(cfg.get("modeling.cv_folds"))


def test_sample_annotations_have_class_imbalance(cfg: Config) -> None:
    """The actionable class must be the minority, as it is in reality.

    PR-AUC is the primary metric precisely because of this; a balanced sample
    would hide whether that choice matters.
    """
    annotations = pd.read_csv(
        cfg.path("data_sample") / "pharmgkb" / "clinical_annotations.tsv", sep="\t"
    )
    primary = set(cfg.get("evidence.pharmgkb_levels_primary"))
    high = annotations["Level of Evidence"].isin({"1A", "1B"}).mean()
    assert 0.05 < high < 0.45, f"actionable share {high:.2f} is not a useful minority"
    assert annotations["Level of Evidence"].isin(primary).any()


def test_provenance_sidecar_covers_every_sample_data_file(cfg: Config) -> None:
    """Every downloaded file must be accounted for in provenance.csv."""
    provenance = pd.read_csv(cfg.path("data_sample") / "provenance.csv")
    listed = set(provenance["file"])
    on_disk = {
        p.relative_to(cfg.path("data_sample")).as_posix()
        for p in cfg.path("data_sample").rglob("*")
        if p.is_file() and p.name != "provenance.csv" and p.suffix in {".csv", ".tsv"}
    }
    assert on_disk == listed


def test_afnd_provenance_records_sample_size_in_chromosomes(cfg: Config) -> None:
    """AFND reports individuals; the bootstrap needs chromosomes (2n)."""
    provenance = pd.read_csv(cfg.path("data_sample") / "provenance.csv")
    afnd = provenance.loc[provenance["file"].str.startswith("afnd/")]
    assert len(afnd) == len(AFND_POPULATIONS)
    assert afnd["sample_size_2n"].notna().all()
    assert (afnd["sample_size_2n"] % 2 == 0).all(), "2n must be even"
    assert afnd["cohort_label"].notna().all(), "the verbatim sample-set name is required"


# ---------------------------------------------------------------------------
# Documentation guarantees
# ---------------------------------------------------------------------------


def test_raw_readme_states_the_sample_mode_fallback(cfg: Config) -> None:
    """The README must end with the bold synthetic-data statement."""
    text = (cfg.path("data_raw") / "README.md").read_text(encoding="utf-8")
    assert "data_mode: sample" in text
    assert "every number it produces is synthetic and labelled as such" in text


def test_raw_readme_names_every_source(cfg: Config) -> None:
    """All five sources have download instructions."""
    text = (cfg.path("data_raw") / "README.md").read_text(encoding="utf-8")
    for source in ("PharmGKB", "CPIC", "AFND", "gnomAD", "OpenDOSM"):
        assert source in text
    assert "CC BY-SA 4.0" in text, "PharmGKB's attribution requirement must be stated"


def test_raw_readme_documents_the_orang_asli_data_gap(cfg: Config) -> None:
    """The under-representation gap is recorded, not papered over."""
    text = (cfg.path("data_raw") / "README.md").read_text(encoding="utf-8")
    assert "Orang Asli" in text
    assert "Sarawak" in text


def test_config_yaml_population_shares_remain_unsourced(cfg: Config) -> None:
    """Census shares stay null until a human fills them from DOSM.

    If this test starts failing, check that the values were sourced rather than
    guessed — that is the whole point of leaving them null.
    """
    raw = yaml.safe_load((cfg.root / "config.yaml").read_text(encoding="utf-8"))
    shares = raw["cohorts"]["population_shares"]
    assert set(shares) == {"malay", "chinese", "indian"}
    assert all(value is None for value in shares.values())
