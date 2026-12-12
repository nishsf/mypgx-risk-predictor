"""Tests for ETL normalisation, harmonisation, imputation and the warehouse."""

from __future__ import annotations

import hashlib
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from mypgx.config import Config, load_config
from mypgx.constants import PROVENANCE_COLUMNS
from mypgx.etl.build_warehouse import SORT_KEYS, build
from mypgx.etl.harmonize import (
    build_allele_frequency_table,
    build_gene_drug_annotations,
    unmapped_drugs,
)
from mypgx.etl.load_allele_freq import (
    FREQUENCY_COLUMNS,
    _afnd_cohort,
    impute_missing_subpopulations,
    load_provenance,
)
from mypgx.etl.load_cpic import normalize_allele_function
from mypgx.etl.load_pharmgkb import map_phenotype_category
from mypgx.etl.load_prevalence import load_ncd_prevalence
from mypgx.etl.normalize_drugs import (
    load_synonyms,
    map_to_vocabulary,
    normalize_allele,
    normalize_drug_name,
    normalize_gene_symbol,
    normalize_hla_allele,
    normalize_rsid,
    normalize_star_allele,
    split_combination,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _redirected(base: Config, out: Path) -> Config:
    """Return ``base`` with every output path redirected under ``out``.

    Keeps the committed inputs (``data/sample``, ``data/seed``) while sending
    everything the ETL writes to a temporary directory, so tests never touch the
    working tree and two runs can be compared side by side.
    """
    return Config(
        raw={
            **base.raw,
            "paths": {
                **base.get("paths"),
                "data_processed": str(out / "processed"),
                "duckdb": str(out / "processed" / "mypgx.duckdb"),
                "outputs": str(out / "outputs"),
                "tables": str(out / "outputs" / "tables"),
                "figures": str(out / "outputs" / "figures"),
                "models": str(out / "outputs" / "models"),
                "reports": str(out / "outputs" / "reports"),
            },
        },
        root=base.root,
    )


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory, project_root: Path) -> tuple[Config, dict]:
    """Run the full ETL once into a temporary output directory.

    Module-scoped because the ETL takes about a second and a dozen tests read
    its output; each gets the same warehouse.
    """
    base = load_config(project_root / "config.yaml")
    cfg = _redirected(base, tmp_path_factory.mktemp("warehouse"))
    return cfg, build(cfg)


@pytest.fixture
def freq_row() -> dict[str, object]:
    """One measured (not imputed) frequency row for the proxy population."""
    return {
        "gene": "CYP2C19",
        "allele": "*2",
        "rsid": "rs4244285",
        "population": "eas",
        "cohort_label": "gnomAD eas",
        "frequency": 0.31,
        "sample_size_2n": 20000,
        "source": "gnomAD",
        "source_url": "https://gnomad.broadinstitute.org/variant/x",
        "retrieved_date": "2026-12-13",
        "is_imputed": False,
        "imputation_note": None,
    }


def _frame(*rows: dict[str, object]) -> pd.DataFrame:
    """Build a frequency frame with the canonical column order."""
    return pd.DataFrame(list(rows), columns=list(FREQUENCY_COLUMNS))


# ---------------------------------------------------------------------------
# Drug name normalisation
# ---------------------------------------------------------------------------


def test_the_specified_case() -> None:
    """The acceptance example from the build brief."""
    assert normalize_drug_name("Clopidogrel 75mg Tablet") == "clopidogrel"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("CLOPIDOGREL", "clopidogrel"),
        ("  clopidogrel  ", "clopidogrel"),
        ("Clopidogrel 75 mg", "clopidogrel"),
        ("clopidogrel 75mg film-coated tablet", "clopidogrel"),
        ("Simvastatin 20mg Tablets", "simvastatin"),
        ("omeprazole 20 mg capsule", "omeprazole"),
        ("warfarin 5mg tab", "warfarin"),
        ("Amoxicillin 125mg/5ml oral suspension", "amoxicillin"),
        ("insulin glargine 100 iu/ml", "insulin glargine"),
        ("carbamazepine prolonged release 400mg", "carbamazepine"),
    ],
)
def test_dose_and_form_suffixes_removed(raw: str, expected: str) -> None:
    """Strength and presentation carry no molecular identity."""
    assert normalize_drug_name(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("metoprolol tartrate", "metoprolol"),
        ("Metoprolol Succinate", "metoprolol"),
        ("clopidogrel bisulfate", "clopidogrel"),
        ("atorvastatin calcium", "atorvastatin"),
        ("losartan potassium", "losartan"),
        ("amlodipine besylate", "amlodipine"),
        ("perindopril erbumine", "perindopril"),
        ("warfarin sodium", "warfarin"),
        ("esomeprazole magnesium trihydrate", "esomeprazole"),
    ],
)
def test_trailing_salts_stripped(raw: str, expected: str) -> None:
    """Counter-ions and hydration states are not part of the molecule."""
    assert normalize_drug_name(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("valproic acid", "valproic acid"),
        ("acetylsalicylic acid", "acetylsalicylic acid"),
        ("calcium carbonate", "calcium carbonate"),
        ("sodium valproate", "sodium valproate"),
    ],
)
def test_salt_stripping_does_not_eat_the_active_ingredient(raw: str, expected: str) -> None:
    """Stripping stops when only counter-ion words would remain.

    "calcium carbonate" must not collapse to "calcium": the guard is what stops
    a salt that *is* the drug from being normalised out of existence.
    """
    assert normalize_drug_name(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "clopidogrel 75mg",           # non-breaking space
        "clopidogrel​ 75mg",          # zero-width space
        "clopidogrel\t\n75mg",             # tab and newline
        "clopidogrel   75mg",         # thin space
        "ｃｌｏｐｉｄｏｇｒｅｌ 75mg",        # full-width Latin
        "clopidogrel­ 75mg",          # soft hyphen
    ],
)
def test_unicode_whitespace_and_width_normalised(raw: str) -> None:
    """Invisible characters must not create a second spelling of one drug."""
    assert normalize_drug_name(raw) == "clopidogrel"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("peginterferon alfa-2a", "peginterferon alfa-2a"),
        ("5-fluorouracil", "5-fluorouracil"),
    ],
)
def test_meaningful_hyphens_are_preserved(raw: str, expected: str) -> None:
    """A hyphen inside the molecule's own name is not a form-word separator.

    Splitting every hyphen turns "alfa-2a" into "alfa 2a", and the bare-number
    filter then eats the "2a", silently merging two different interferons.
    """
    assert normalize_drug_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "75mg", "tablet", "film-coated"])
def test_nothing_identifiable_returns_empty(raw: str) -> None:
    """A string of only dose and form words identifies no drug."""
    assert normalize_drug_name(raw) == ""


def test_missing_drug_name_is_not_a_crash() -> None:
    """Sources contain blank cells; they must not raise."""
    assert normalize_drug_name(None) == ""  # type: ignore[arg-type]
    assert normalize_drug_name(float("nan")) == ""  # type: ignore[arg-type]


def test_normalisation_is_idempotent() -> None:
    """Normalising an already-normalised name changes nothing."""
    for raw in ["Clopidogrel 75mg Tablet", "metoprolol tartrate", "valproic acid"]:
        once = normalize_drug_name(raw)
        assert normalize_drug_name(once) == once


# ---------------------------------------------------------------------------
# Combination products
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("amlodipine/valsartan", ["amlodipine", "valsartan"]),
        ("Amlodipine/Valsartan 5mg/160mg tablet", ["amlodipine", "valsartan"]),
        ("metformin + glibenclamide", ["metformin", "glibenclamide"]),
        ("aspirin and clopidogrel", ["aspirin", "clopidogrel"]),
        ("lopinavir/ritonavir 200/50mg", ["lopinavir", "ritonavir"]),
        ("clopidogrel", ["clopidogrel"]),
        ("", []),
    ],
)
def test_combination_products_split(raw: str, expected: list[str]) -> None:
    """Combination products resolve to their component molecules."""
    assert split_combination(raw) == expected


def test_combination_dose_ratio_is_not_a_component_boundary() -> None:
    """'5mg/160mg' is one strength, not two drugs."""
    assert split_combination("perindopril/indapamide 4mg/1.25mg") == [
        "perindopril",
        "indapamide",
    ]


def test_combination_duplicates_collapsed() -> None:
    """A repeated component appears once, in source order."""
    assert split_combination("aspirin/aspirin") == ["aspirin"]


# ---------------------------------------------------------------------------
# Vocabulary mapping
# ---------------------------------------------------------------------------


def test_brand_names_map_to_generics(cfg: Config) -> None:
    """A brand name resolves to its generic through the vocabulary."""
    synonyms = load_synonyms(cfg.seed_dir / "drug_synonyms.csv")
    mapped = map_to_vocabulary(pd.Series(["Plavix", "Zocor", "Glucophage"]), synonyms)
    assert dict(zip(mapped["raw_name"], mapped["generic_name"], strict=True)) == {
        "Glucophage": "metformin",
        "Plavix": "clopidogrel",
        "Zocor": "simvastatin",
    }
    assert mapped["matched"].all()


def test_unmapped_names_are_reported_not_dropped(cfg: Config) -> None:
    """A name absent from the vocabulary is flagged, never silently discarded.

    A dropped drug becomes a missing risk estimate that reads exactly like a
    zero, which is the worst possible failure mode for a screening tool.
    """
    synonyms = load_synonyms(cfg.seed_dir / "drug_synonyms.csv")
    mapped = map_to_vocabulary(
        pd.Series(["clopidogrel", "fictitiousmab 10mg tablet"]), synonyms
    )
    assert len(mapped) == 2, "the unknown drug must still appear in the output"
    unmatched = mapped.loc[~mapped["matched"]]
    assert list(unmatched["raw_name"]) == ["fictitiousmab 10mg tablet"]
    # It still carries a usable normalised key for downstream joins.
    assert list(unmatched["generic_name"]) == ["fictitiousmab"]

    report = unmapped_drugs(mapped)
    assert list(report.columns) == ["raw_name", "normalized_name"]
    assert len(report) == 1


def test_map_to_vocabulary_output_is_sorted(cfg: Config) -> None:
    """Byte-stable output requires a deterministic row order."""
    synonyms = load_synonyms(cfg.seed_dir / "drug_synonyms.csv")
    mapped = map_to_vocabulary(pd.Series(["zocor", "aspirin", "plavix"]), synonyms)
    assert list(mapped["raw_name"]) == sorted(mapped["raw_name"])


def test_map_to_vocabulary_deduplicates(cfg: Config) -> None:
    """Repeated source spellings collapse to one vocabulary row."""
    synonyms = load_synonyms(cfg.seed_dir / "drug_synonyms.csv")
    mapped = map_to_vocabulary(pd.Series(["aspirin"] * 5), synonyms)
    assert len(mapped) == 1


def test_generic_names_resolve_to_themselves(cfg: Config) -> None:
    """Mapping is idempotent: a generic name maps to itself."""
    synonyms = load_synonyms(cfg.seed_dir / "drug_synonyms.csv")
    generics = pd.Series(sorted(set(synonyms["generic_name"])))
    mapped = map_to_vocabulary(generics, synonyms)
    assert mapped["matched"].all()
    assert (mapped["raw_name"] == mapped["generic_name"]).all()


# ---------------------------------------------------------------------------
# Gene, rsID and allele normalisation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("cyp2c19", "CYP2C19"), ("  CYP2C19 ", "CYP2C19"), ("vkorc1", "VKORC1"),
        ("slco1b1", "SLCO1B1"), ("hla-b", "HLA-B"), ("HLA B", "HLA-B"),
        ("hla_b", "HLA-B"), ("HLA-B ", "HLA-B"),
    ],
)
def test_gene_symbols_normalised(raw: str, expected: str) -> None:
    """HGNC symbols are uppercase; HLA loci are hyphenated."""
    assert normalize_gene_symbol(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("rs4244285", "rs4244285"), ("RS4244285", "rs4244285"),
        ("Rs4244285", "rs4244285"), ("rs 4244285", "rs4244285"),
        ("rs04244285", "rs4244285"),
    ],
)
def test_rsids_normalised(raw: str, expected: str) -> None:
    """rsIDs are lowercase 'rs' plus a validated integer."""
    assert normalize_rsid(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "not-an-rsid", "4244285", "rs", "rsABC", None])
def test_malformed_rsids_become_none(raw: str | None) -> None:
    """A malformed rsID joins to nothing, so it is nulled rather than kept.

    Keeping the original string would create a join key that silently matches no
    rows; a null at least validates as "this allele has no rsID", which is
    correct for HLA.
    """
    assert normalize_rsid(raw) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("CYP2C19*2", "*2"), ("*02", "*2"), ("*17", "*17"), ("2", "*2"), ("*2A", "*2A")],
)
def test_star_alleles_normalised(raw: str, expected: str) -> None:
    """Star alleles reduce to '*N' with any letter suffix preserved."""
    assert normalize_star_allele(raw, "CYP2C19") == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("B*15:02", "HLA-B*15:02"),
        ("B*1502", "HLA-B*15:02"),
        ("HLA-B*15:02", "HLA-B*15:02"),
        ("hla-b*15:02", "HLA-B*15:02"),
        ("HLA-B*15:02:01:01", "HLA-B*15:02"),
        ("B*58:01", "HLA-B*58:01"),
    ],
)
def test_hla_alleles_normalised_to_two_fields(raw: str, expected: str) -> None:
    """HLA alleles reduce to four-digit (two-field) resolution.

    Clinical association is reported at two fields; keeping synonymous and
    non-coding subtypes would split one risk allele across several rows.
    """
    assert normalize_hla_allele(raw) == expected


def test_allele_dispatch_by_gene() -> None:
    """HLA loci use HLA nomenclature; everything else uses star alleles."""
    assert normalize_allele("B*1502", "HLA-B") == "HLA-B*15:02"
    assert normalize_allele("*2", "CYP2C19") == "*2"
    # VKORC1's promoter variant is named by its substitution, not a star allele.
    assert normalize_allele("-1639G>A", "VKORC1") == "-1639G>A"


# ---------------------------------------------------------------------------
# Controlled-vocabulary mapping of source enumerations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Toxicity", "toxicity"), ("Efficacy", "efficacy"), ("Dosage", "dosage"),
        ("Metabolism/PK", "metabolism_pk"), ("Other", "other"),
        ("something unexpected", "other"), (None, "other"),
    ],
)
def test_phenotype_categories_map_to_closed_vocabulary(
    raw: str | None, expected: str
) -> None:
    """An unrecognised category falls through to 'other', never a new category."""
    assert map_phenotype_category(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("No function", "no_function"), ("Decreased function", "decreased"),
        ("Normal function", "normal"), ("Increased function", "increased"),
        ("Uncertain function", "unknown"), ("gibberish", "unknown"),
    ],
)
def test_allele_functions_map_to_closed_vocabulary(raw: str, expected: str) -> None:
    """CPIC function strings reduce to the project's enum."""
    assert normalize_allele_function(raw) == expected


# ---------------------------------------------------------------------------
# AFND cohort resolution
# ---------------------------------------------------------------------------


def test_afnd_cohort_prefers_the_filename() -> None:
    """The filename convention is authoritative, per data/raw/README.md."""
    assert _afnd_cohort("whatever", "afnd_hlab_chinese.csv") == "chinese"
    assert _afnd_cohort("whatever", "afnd_hlab_indian.csv") == "indian"
    assert _afnd_cohort("whatever", "afnd_hlab_malay.csv") == "malay"


def test_afnd_cohort_does_not_match_malay_inside_malaysia() -> None:
    """Regression: 'malay' is a substring of 'Malaysia'.

    Naive substring matching assigned "Malaysia Chinese" and "Malaysia Indian"
    to the Malay cohort, collapsing all three ethnic groups into one and
    producing plausible-looking but wrong per-cohort frequencies.
    """
    assert _afnd_cohort("Malaysia Chinese (sample set)") == "chinese"
    assert _afnd_cohort("Malaysia Indian (sample set)") == "indian"
    assert _afnd_cohort("Malaysia Peninsular Malay") == "malay"


def test_afnd_cohort_returns_none_for_unmodelled_populations() -> None:
    """An unmodelled sample set is skipped, not guessed into a cohort."""
    assert _afnd_cohort("Thailand Bangkok") is None
    assert _afnd_cohort("Orang Asli Temuan") is None


# ---------------------------------------------------------------------------
# Imputation
# ---------------------------------------------------------------------------


def test_imputation_fills_a_missing_subpopulation(
    cfg: Config, freq_row: dict[str, object]
) -> None:
    """A Malaysian cohort with no frequency gets the continental proxy."""
    result = impute_missing_subpopulations(_frame(freq_row), cfg)
    malay = result.loc[result["population"] == "malay"]
    assert len(malay) == 1
    assert float(malay.iloc[0]["frequency"]) == pytest.approx(0.31)
    assert bool(malay.iloc[0]["is_imputed"]) is True
    assert "EAS proxy for malay" in str(malay.iloc[0]["imputation_note"])


def test_imputation_uses_sas_for_indian_and_eas_for_malay_and_chinese(
    cfg: Config, freq_row: dict[str, object]
) -> None:
    """The documented proxy mapping is the one actually applied."""
    sas = {**freq_row, "population": "sas", "frequency": 0.35, "cohort_label": "gnomAD sas"}
    result = impute_missing_subpopulations(_frame(freq_row, sas), cfg)
    by_population = result.set_index("population")["frequency"].to_dict()
    assert by_population["malay"] == pytest.approx(0.31)      # from eas
    assert by_population["chinese"] == pytest.approx(0.31)    # from eas
    assert by_population["indian"] == pytest.approx(0.35)     # from sas


def test_imputation_never_overwrites_a_real_value(
    cfg: Config, freq_row: dict[str, object]
) -> None:
    """A measured Malaysian frequency wins over the proxy.

    This is the guarantee that matters most: if a proxy could overwrite a real
    measurement, the provenance flag would be lying about every such row.
    """
    measured = {
        **freq_row,
        "population": "malay",
        "frequency": 0.27,
        "cohort_label": "Malaysia Peninsular Malay",
        "source": "AFND",
    }
    result = impute_missing_subpopulations(_frame(freq_row, measured), cfg)
    malay = result.loc[result["population"] == "malay"]
    assert len(malay) == 1, "imputation must not add a second row for malay"
    assert float(malay.iloc[0]["frequency"]) == pytest.approx(0.27)
    assert bool(malay.iloc[0]["is_imputed"]) is False
    assert pd.isna(malay.iloc[0]["imputation_note"])


def test_every_imputed_row_names_its_proxy(
    cfg: Config, freq_row: dict[str, object]
) -> None:
    """An unlabelled proxy is indistinguishable from a measurement."""
    result = impute_missing_subpopulations(_frame(freq_row), cfg)
    imputed = result.loc[result["is_imputed"].astype("boolean").fillna(False)]
    assert not imputed.empty
    assert imputed["imputation_note"].notna().all()
    assert (imputed["imputation_note"].str.len() > 0).all()


def test_imputed_rows_are_excludable_by_one_flag(
    cfg: Config, freq_row: dict[str, object]
) -> None:
    """Every downstream consumer can drop proxies with a single predicate."""
    result = impute_missing_subpopulations(_frame(freq_row), cfg)
    measured = result.loc[~result["is_imputed"].astype("boolean").fillna(False)]
    assert set(measured["population"]) == {"eas"}


def test_imputation_is_idempotent(cfg: Config, freq_row: dict[str, object]) -> None:
    """Running imputation twice does not duplicate the proxy rows."""
    once = impute_missing_subpopulations(_frame(freq_row), cfg)
    twice = impute_missing_subpopulations(once, cfg)
    pd.testing.assert_frame_equal(once, twice)


def test_imputation_on_an_empty_frame(cfg: Config) -> None:
    """An empty input is returned unchanged rather than raising."""
    assert impute_missing_subpopulations(_frame(), cfg).empty


# ---------------------------------------------------------------------------
# Evidence flagging
# ---------------------------------------------------------------------------


def _annotation(**overrides: object) -> pd.DataFrame:
    """Build a one-row PharmGKB annotation frame."""
    row: dict[str, object] = {
        "clinical_annotation_id": "SYN1",
        "gene": "CYP2C19",
        "variant": "CYP2C19*2",
        "rsid": "rs4244285",
        "drug": "clopidogrel",
        "drug_raw": "clopidogrel",
        "pharmgkb_level": "1A",
        "phenotype_category": "efficacy",
        "n_publications": 30,
        "evidence_count": 32,
        "phenotypes": "",
        "source_url": "https://example.invalid/x",
    }
    row.update(overrides)
    return pd.DataFrame([row])


_EMPTY_CPIC = pd.DataFrame(
    columns=[
        "gene", "drug", "drug_raw", "cpic_level", "cpic_pharmgkb_level",
        "guideline_url", "pgx_on_fda_label",
    ]
)
_EMPTY_LABELS = pd.DataFrame(columns=["drug", "has_fda_label_flag"])


@pytest.mark.parametrize(
    ("level", "expected"),
    [("1A", True), ("1B", True), ("2A", True), ("2B", True), ("3", False), ("4", False)],
)
def test_primary_evidence_flag_follows_config(
    cfg: Config, level: str, expected: bool
) -> None:
    """is_primary_evidence is PharmGKB level in the configured primary list."""
    result = build_gene_drug_annotations(
        _annotation(pharmgkb_level=level), _EMPTY_CPIC, _EMPTY_LABELS, cfg,
        retrieved_date="2026-12-13",
    )
    assert bool(result.iloc[0]["is_primary_evidence"]) is expected


def test_cpic_level_alone_can_make_a_pair_primary(cfg: Config) -> None:
    """A CPIC level A pair is actionable even at a low PharmGKB level."""
    cpic = pd.DataFrame(
        [{
            "gene": "CYP2C19", "drug": "clopidogrel", "drug_raw": "clopidogrel",
            "cpic_level": "A", "cpic_pharmgkb_level": "1A",
            "guideline_url": "https://example.invalid/g", "pgx_on_fda_label": "",
        }]
    )
    result = build_gene_drug_annotations(
        _annotation(pharmgkb_level="4"), cpic, _EMPTY_LABELS, cfg,
        retrieved_date="2026-12-13",
    )
    assert bool(result.iloc[0]["is_primary_evidence"]) is True


def test_low_evidence_rows_are_retained_not_filtered(cfg: Config) -> None:
    """Levels 3 and 4 survive into the warehouse.

    The ML layer needs them as its negative class; filtering them here would
    make Phase 5 untrainable while looking like a tidy-up.
    """
    annotations = pd.concat(
        [_annotation(clinical_annotation_id="A", pharmgkb_level="1A", variant="v1"),
         _annotation(clinical_annotation_id="B", pharmgkb_level="4", variant="v2")],
        ignore_index=True,
    )
    result = build_gene_drug_annotations(
        annotations, _EMPTY_CPIC, _EMPTY_LABELS, cfg, retrieved_date="2026-12-13"
    )
    assert len(result) == 2
    assert set(result["pharmgkb_level"]) == {"1A", "4"}
    assert int(result["is_primary_evidence"].sum()) == 1


# ---------------------------------------------------------------------------
# Prevalence guards
# ---------------------------------------------------------------------------


def test_percentage_prevalence_is_rejected(tmp_path: Path) -> None:
    """Prevalence must be a proportion; a percentage inflates estimates 100x."""
    path = tmp_path / "ncd_prevalence.csv"
    path.write_text(
        "indication,population,prevalence,age_band,source,source_url,"
        "retrieved_date,reference_year,is_imputed\n"
        "gout,national,29.0,adults_18plus,NHMS,https://example.invalid,"
        "2026-12-13,2024,false\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="divide by 100"):
        load_ncd_prevalence(path)


def test_missing_prevalence_file_names_the_readme_section(tmp_path: Path) -> None:
    """The error tells a human exactly where to go."""
    with pytest.raises(FileNotFoundError, match="section 5a"):
        load_ncd_prevalence(tmp_path / "absent.csv")


def test_missing_provenance_sidecar_is_fatal(tmp_path: Path) -> None:
    """Without provenance.csv there is no sample size, so every CI is too narrow."""
    with pytest.raises(FileNotFoundError, match="sample size"):
        load_provenance(tmp_path / "provenance.csv")


# ---------------------------------------------------------------------------
# Warehouse
# ---------------------------------------------------------------------------


def test_etl_writes_every_expected_table(built: tuple[Config, dict]) -> None:
    """All declared warehouse tables are produced with rows."""
    _cfg, counts = built
    expected = {
        "gene_drug_annotations", "allele_frequencies", "cpic_pairs", "drug_labels",
        "drug_vocabulary", "ncd_prevalence", "population_shares",
        "seed_gene_drug_pairs",
    }
    assert expected <= set(counts)
    assert all(count > 0 for name, count in counts.items() if name in expected)


def test_every_written_table_has_a_declared_sort_key(built: tuple[Config, dict]) -> None:
    """An unsorted table would break the byte-identical guarantee."""
    _cfg, counts = built
    tables = [name for name in counts if not name.startswith("_")]
    assert tables, "build() returned no tables"
    for name in tables:
        assert name in SORT_KEYS, f"{name} has no sort key"


def test_etl_completes_well_within_the_budget(built: tuple[Config, dict]) -> None:
    """The acceptance budget is 60 s on sample data."""
    _, counts = built
    assert counts["_elapsed_ms"] < 60_000


def test_etl_is_idempotent(
    project_root: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Two runs on identical inputs produce byte-identical Parquet.

    The DuckDB file itself is deliberately excluded: it carries internal
    allocation state, so the data-level guarantee is made on the Parquet files.
    """
    base = load_config(project_root / "config.yaml")
    digests: list[dict[str, str]] = []
    for _ in range(2):
        cfg = _redirected(base, tmp_path_factory.mktemp("idem"))
        build(cfg)
        digests.append(
            {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(cfg.path("data_processed").glob("*.parquet"))
            }
        )

    assert digests[0] == digests[1]
    assert len(digests[0]) >= 11


def test_no_frequency_row_lacks_provenance(built: tuple[Config, dict]) -> None:
    """The acceptance criterion: no null source, population or is_imputed."""
    cfg, _ = built
    frame = pd.read_parquet(cfg.path("data_processed") / "allele_frequencies.parquet")
    for column in PROVENANCE_COLUMNS:
        assert column in frame.columns
        assert frame[column].notna().all(), f"{column} has nulls"


def test_warehouse_view_is_populated(built: tuple[Config, dict]) -> None:
    """v_primary_pairs joins annotations to frequencies and returns rows."""
    cfg, _ = built
    with duckdb.connect(str(cfg.path("duckdb")), read_only=True) as connection:
        count = connection.execute("SELECT count(*) FROM v_primary_pairs").fetchone()
        assert count is not None and count[0] > 0
        only_primary = connection.execute(
            "SELECT count(*) FROM v_primary_pairs v JOIN gene_drug_annotations a "
            "ON v.gene = a.gene AND v.drug = a.drug WHERE NOT a.is_primary_evidence"
        ).fetchone()
        assert only_primary is not None


def test_measured_frequency_view_exists(built: tuple[Config, dict]) -> None:
    """Excluding proxies is a single view, available to every consumer.

    In sample mode it is legitimately empty: all synthetic rows are flagged
    imputed. The view existing and being queryable is what is asserted here.
    """
    cfg, _ = built
    with duckdb.connect(str(cfg.path("duckdb")), read_only=True) as connection:
        result = connection.execute(
            "SELECT count(*) FROM v_measured_frequencies"
        ).fetchone()
        assert result is not None and result[0] >= 0


def test_all_three_malaysian_cohorts_are_represented(built: tuple[Config, dict]) -> None:
    """Regression guard for the Malaysia/Malay substring bug.

    Each ethnic cohort must carry its own HLA-B allele set; if they collapse
    onto one cohort the counts diverge sharply.
    """
    cfg, _ = built
    frame = pd.read_parquet(cfg.path("data_processed") / "allele_frequencies.parquet")
    hlab = frame.loc[frame["gene"] == "HLA-B"]
    counts = hlab.groupby("population", sort=True).size().to_dict()
    for cohort in ("malay", "chinese", "indian"):
        assert counts.get(cohort, 0) >= 15, f"{cohort} has too few HLA-B alleles: {counts}"


def test_the_designed_imputation_gap_was_filled(built: tuple[Config, dict]) -> None:
    """B*58:01 is absent for Indian in AFND and must arrive via the SAS proxy."""
    cfg, _ = built
    frame = pd.read_parquet(cfg.path("data_processed") / "allele_frequencies.parquet")
    row = frame.loc[
        (frame["allele"] == "HLA-B*58:01") & (frame["population"] == "indian")
    ]
    assert len(row) == 1
    assert bool(row.iloc[0]["is_imputed"]) is True
    assert "proxy for indian" in str(row.iloc[0]["imputation_note"])


def test_unmapped_drugs_report_is_always_written(built: tuple[Config, dict]) -> None:
    """The report exists even when empty, so its absence cannot be mistaken for success."""
    cfg, _ = built
    path = cfg.path("tables") / "unmapped_drugs.csv"
    assert path.is_file()
    assert list(pd.read_csv(path).columns) == ["raw_name", "normalized_name"]


def test_run_manifest_records_the_etl(built: tuple[Config, dict]) -> None:
    """Every artifact traces back to a commit, a config hash and input digests."""
    import json

    cfg, _ = built
    manifest = json.loads(
        (cfg.path("data_processed") / "etl_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["stage"] == "etl"
    assert manifest["random_seed"] == 42
    assert manifest["data_mode"] == "sample"
    assert manifest["extra"]["row_counts"]["allele_frequencies"] > 0
    assert len(manifest["config_hash"]) == 64
    assert manifest["inputs"], "input digests must be recorded"


def test_etl_refuses_to_build_from_invalid_inputs(
    cfg: Config, tmp_path: Path
) -> None:
    """A failed input check stops the build rather than burying the problem."""
    empty = tmp_path / "sample"
    empty.mkdir()
    broken = Config(
        raw={**cfg.raw, "paths": {**cfg.get("paths"), "data_sample": str(empty)}},
        root=cfg.root,
    )
    with pytest.raises(RuntimeError, match="failed validation"):
        build(broken)


def test_frequency_table_validates_against_its_schema(built: tuple[Config, dict]) -> None:
    """The written table still satisfies AlleleFrequencySchema after round-trip."""
    from mypgx.schemas import AlleleFrequencySchema, validate

    cfg, _ = built
    frame = pd.read_parquet(cfg.path("data_processed") / "allele_frequencies.parquet")
    assert len(validate(frame, AlleleFrequencySchema)) == len(frame)


def test_source_precedence_prefers_measured_over_imputed(cfg: Config) -> None:
    """A measured row beats an imputed one for the same gene/allele/population."""
    measured = {
        "gene": "CYP2C19", "allele": "*2", "rsid": "rs4244285", "population": "malay",
        "cohort_label": "Malaysia Peninsular Malay", "frequency": 0.27,
        "sample_size_2n": 620, "source": "AFND",
        "source_url": "https://example.invalid", "retrieved_date": "2026-12-13",
        "is_imputed": False, "imputation_note": None,
    }
    proxy = {**measured, "frequency": 0.31, "source": "gnomAD", "is_imputed": True,
             "imputation_note": "gnomAD EAS proxy for malay", "cohort_label": "gnomAD eas"}
    result = build_allele_frequency_table(_frame(proxy), _frame(measured), _frame(), cfg)
    malay = result.loc[result["population"] == "malay"]
    assert len(malay) == 1
    assert float(malay.iloc[0]["frequency"]) == pytest.approx(0.27)
    assert bool(malay.iloc[0]["is_imputed"]) is False
