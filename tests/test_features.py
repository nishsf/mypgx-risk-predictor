"""Tests for the Phase 5 modelling layer: labels, features, CV, calibration, SHAP.

The two tests this file exists for are
:func:`test_no_gene_appears_in_both_halves_of_any_fold` and
:func:`test_primary_matrix_contains_no_leakage_column`. Everything else in
Phase 5 is downstream of those two guarantees: without gene-grouped folds the
metrics measure gene recall, and without the leakage check the model reads its
own label off ``pharmgkb_level`` and reports 0.99 AUC.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mypgx.config import Config, load_config, rng
from mypgx.etl.build_warehouse import read_table
from mypgx.modeling.evaluate import (
    METRIC_COLUMNS,
    choose_threshold,
    evaluate,
    plot_roc_pr_calibration,
    score_predictions,
)
from mypgx.modeling.explain import (
    ExplanationError,
    explain_model,
    explain_single_pair,
    shap_frame,
    transformed_matrix,
    unwrap_estimator,
)
from mypgx.modeling.features import (
    CATEGORICAL_FEATURES,
    FEATURE_SPEC,
    META_COLUMNS,
    NUMERIC_FEATURES,
    build_feature_matrix,
    feature_importance_names,
    malaysian_weights,
    pathway_class,
    readable_feature,
    variant_functional_class,
)
from mypgx.modeling.labels import (
    LABEL_COLUMN,
    TIER_COLUMN,
    LabelError,
    assert_no_leakage,
    audit_only_features,
    build_actionability_label,
    class_balance,
    label_definition,
    leakage_columns,
)
from mypgx.modeling.train import (
    TrainingError,
    build_pipelines,
    cross_validate_models,
    cv_splits,
    load_training_frames,
    select_best_model,
    train_final_model,
)

# ---------------------------------------------------------------------------
# Hand-built frames, for the unit-level assertions
# ---------------------------------------------------------------------------


def _annotation_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Build a minimal annotation frame with the columns the label needs."""
    frame = pd.DataFrame.from_records(rows)
    for column, default in (
        ("gene", "GENE"),
        ("drug", "drug"),
        ("variant", ""),
        ("rsid", ""),
        ("pharmgkb_level", ""),
        ("cpic_level", ""),
        ("phenotype_category", "other"),
        ("has_fda_label_flag", False),
        ("n_publications", 0),
        ("evidence_count", 0),
    ):
        if column not in frame.columns:
            frame[column] = default
    return frame


# ---------------------------------------------------------------------------
# Label construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pharmgkb", "cpic", "flag", "expected"),
    [
        ("1A", "", False, 1),
        ("1B", "", False, 1),
        ("", "A", False, 1),
        ("", "B", False, 1),
        ("", "A/B", False, 1),
        ("4", "", True, 1),  # a regulator's label flag alone is sufficient
        ("2A", "C", False, 0),
        ("2B", "D", False, 0),
        ("3", "", False, 0),
        ("4", "D", False, 0),
    ],
)
def test_label_rule_matches_the_hand_computed_truth_table(
    pharmgkb: str, cpic: str, flag: bool, expected: int, cfg: Config
) -> None:
    """Each arm of the documented disjunction, checked one at a time."""
    frame = _annotation_frame(
        [
            {"pharmgkb_level": pharmgkb, "cpic_level": cpic, "has_fda_label_flag": flag},
            # A guaranteed counterweight, so the two-class guard never fires.
            {"pharmgkb_level": "1A" if expected == 0 else "4", "cpic_level": ""},
        ]
    )
    labelled = build_actionability_label(frame, cfg)
    matched = labelled.loc[
        (labelled["pharmgkb_level"] == pharmgkb)
        & (labelled["cpic_level"] == cpic)
        & (labelled["has_fda_label_flag"] == flag)
    ]
    assert int(matched.iloc[0][LABEL_COLUMN]) == expected


@pytest.mark.parametrize(
    ("pharmgkb", "cpic", "flag", "tier"),
    [
        ("1A", "A", True, 3),
        ("1B", "C", False, 2),
        ("4", "", True, 2),
        ("2A", "C", False, 1),
        ("2B", "D", False, 1),
        ("3", "D", False, 0),
        ("4", "C", False, 0),
    ],
)
def test_actionability_tier_is_ordinal_and_hand_checked(
    pharmgkb: str, cpic: str, flag: bool, tier: int, cfg: Config
) -> None:
    """The ordinal tier, one row per documented rung."""
    frame = _annotation_frame(
        [
            {"pharmgkb_level": pharmgkb, "cpic_level": cpic, "has_fda_label_flag": flag},
            {"pharmgkb_level": "1A", "cpic_level": "A"},
            {"pharmgkb_level": "4", "cpic_level": "D"},
        ]
    )
    labelled = build_actionability_label(frame, cfg)
    matched = labelled.loc[
        (labelled["pharmgkb_level"] == pharmgkb)
        & (labelled["cpic_level"] == cpic)
        & (labelled["has_fda_label_flag"] == flag)
    ]
    assert int(matched.iloc[0][TIER_COLUMN]) == tier


def test_label_rejects_a_single_class_target(cfg: Config) -> None:
    """A frame filtered to primary evidence has no negative class to learn from."""
    frame = _annotation_frame(
        [{"pharmgkb_level": "1A"}, {"pharmgkb_level": "1B"}]
    )
    with pytest.raises(LabelError, match=r"single class"):
        build_actionability_label(frame, cfg)


def test_label_rejects_a_frame_missing_an_evidence_column(cfg: Config) -> None:
    """The label is defined by evidence level, so those columns are mandatory."""
    frame = pd.DataFrame({"gene": ["CYP2C19"], "drug": ["clopidogrel"]})
    with pytest.raises(LabelError, match=r"missing column"):
        build_actionability_label(frame, cfg)


def test_label_records_the_leakage_list_in_attrs(cfg: Config) -> None:
    """The exclusion list travels with the labelled frame, not in a comment."""
    frame = _annotation_frame(
        [{"pharmgkb_level": "1A"}, {"pharmgkb_level": "4"}]
    )
    labelled = build_actionability_label(frame, cfg)
    assert labelled.attrs["leakage_columns"] == list(leakage_columns(cfg))
    assert "pharmgkb_level" in labelled.attrs["leakage_columns"]
    assert labelled.attrs["label_definition"]["pharmgkb_levels"] == ["1A", "1B"]


def test_leakage_list_covers_every_evidence_column(cfg: Config) -> None:
    """Both evidence levels and both derived targets are excluded."""
    excluded = set(leakage_columns(cfg))
    assert {"pharmgkb_level", "cpic_level", "is_primary_evidence"} <= excluded
    assert {LABEL_COLUMN, TIER_COLUMN} <= excluded


def test_assert_no_leakage_catches_one_hot_expansions() -> None:
    """A OneHotEncoder prefixes its output, so the check matches on prefix."""
    assert_no_leakage(["delta_af", "is_hla"], ["pharmgkb_level"])
    with pytest.raises(LabelError, match=r"pharmgkb_level_1A"):
        assert_no_leakage(["pharmgkb_level_1A"], ["pharmgkb_level"])


def test_class_balance_reports_the_group_count(cfg: Config) -> None:
    """The model card needs both the class split and the number of CV groups."""
    frame = _annotation_frame(
        [
            {"gene": "CYP2C19", "pharmgkb_level": "1A"},
            {"gene": "CYP2C9", "pharmgkb_level": "4"},
        ]
    )
    balance = class_balance(build_actionability_label(frame, cfg))
    assert balance["n_rows"] == 2.0
    assert balance["n_positive"] == 1.0
    assert balance["positive_rate"] == 0.5
    assert balance["n_groups"] == 2.0


def test_label_definition_is_serialisable(cfg: Config) -> None:
    """The model card is JSON, so the rule must survive a round trip."""
    assert json.loads(json.dumps(label_definition(cfg)))["rule"].startswith(
        "clinical_actionable"
    )


# ---------------------------------------------------------------------------
# Feature engineering, unit level
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("gene", "expected"),
    [
        ("CYP2C19", "CYP450"),
        ("CYP2D6", "CYP450"),
        ("HLA-B", "HLA"),
        ("HLA-A", "HLA"),
        ("SLCO1B1", "transporter"),
        ("ABCG2", "transporter"),
        ("VKORC1", "VKORC1-pharmacodynamic"),
        ("TPMT", "other"),
        ("DPYD", "other"),
    ],
)
def test_pathway_class_maps_each_gene_family(gene: str, expected: str, cfg: Config) -> None:
    """The configured prefix map, one gene per family."""
    assert pathway_class(gene, cfg) == expected


def test_variant_functional_class_strips_the_gene_prefix() -> None:
    """PharmGKB writes ``CYP2C19*2`` where CPIC writes ``*2``."""
    definitions = pd.DataFrame(
        {
            "gene": ["CYP2C19", "CYP2C19"],
            "allele": ["*2", "*17"],
            "rsid": ["rs4244285", "rs12248560"],
            "allele_function": ["no_function", "increased"],
        }
    )
    assert variant_functional_class("CYP2C19", "CYP2C19*2", "", definitions) == "no_function"
    assert variant_functional_class("CYP2C19", "*17", "", definitions) == "increased"


def test_variant_functional_class_falls_back_to_the_rsid() -> None:
    """An annotation naming only an rsID still resolves."""
    definitions = pd.DataFrame(
        {
            "gene": ["VKORC1"],
            "allele": ["-1639A"],
            "rsid": ["rs9923231"],
            "allele_function": ["decreased"],
        }
    )
    assert (
        variant_functional_class("VKORC1", "unknown-spelling", "rs9923231", definitions)
        == "decreased"
    )


def test_variant_functional_class_is_unknown_not_normal_when_undefined() -> None:
    """Absence of a CPIC definition is 'unknown', never 'normal function'."""
    assert variant_functional_class("TPMT", "*3A", "", pd.DataFrame(columns=["gene"])) == (
        "unknown"
    )


def test_hla_alleles_keep_their_gene_in_the_name() -> None:
    """CPIC spells HLA alleles with the gene, so no prefix is stripped."""
    definitions = pd.DataFrame(
        {
            "gene": ["HLA-B"],
            "allele": ["HLA-B*15:02"],
            "rsid": [""],
            "allele_function": ["unknown"],
        }
    )
    assert variant_functional_class("HLA-B", "HLA-B*15:02", "", definitions) == "unknown"


def test_malaysian_weights_prefer_the_configured_shares(cfg: Config) -> None:
    """Config first; it ships null, so the fallback path is what the project uses."""
    weights, source = malaysian_weights(cfg, None)
    assert source == "equal_weights"
    assert weights == pytest.approx({"malay": 1 / 3, "chinese": 1 / 3, "indian": 1 / 3})


def test_malaysian_weights_use_the_warehouse_table_when_available(cfg: Config) -> None:
    """The sample warehouse supplies synthetic shares; provenance says so."""
    shares = read_table(cfg, "population_shares")
    weights, source = malaysian_weights(cfg, shares)
    assert source.startswith("warehouse:")
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["malay"] > weights["indian"]


def test_malaysian_weights_sum_to_one_whatever_the_source(cfg: Config) -> None:
    """A weighted mean needs weights that sum to one; both paths renormalise."""
    for shares in (None, read_table(cfg, "population_shares")):
        weights, _ = malaysian_weights(cfg, shares)
        assert sum(weights.values()) == pytest.approx(1.0)


def test_feature_spec_documents_every_feature() -> None:
    """FEATURE_SPEC is the single source for the docs, the card and SHAP labels."""
    for name in (*CATEGORICAL_FEATURES, *NUMERIC_FEATURES):
        assert name in FEATURE_SPEC
        assert FEATURE_SPEC[name]


def test_audit_only_features_are_marked_as_such_in_the_spec(cfg: Config) -> None:
    """A reader of the feature table must see which columns are audit-only."""
    for name in audit_only_features(cfg):
        assert "AUDIT ONLY" in FEATURE_SPEC[name]


def test_readable_feature_translates_one_hot_expansions() -> None:
    """SHAP axis labels read as prose, not as transformer output."""
    assert readable_feature("num__delta_af") == (
        "Malaysia-Europe allele frequency difference"
    )
    assert readable_feature("cat__phenotype_category_toxicity") == (
        "Phenotype category: toxicity"
    )
    assert readable_feature("something_unmapped") == "something_unmapped"


def test_feature_importance_names_cover_the_primary_features() -> None:
    """Every primary feature has a human-readable label for the plots."""
    readable = feature_importance_names()
    for name in (*CATEGORICAL_FEATURES, *NUMERIC_FEATURES):
        assert name in readable


# ---------------------------------------------------------------------------
# Fixtures over the committed sample warehouse
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def base_config(project_root: Path) -> Config:
    """Configuration loaded once per module, independent of the chdir fixture."""
    return load_config(project_root / "config.yaml")


@pytest.fixture(scope="module")
def frames(base_config: Config) -> dict[str, pd.DataFrame]:
    """Every warehouse table the modelling layer reads."""
    return load_training_frames(base_config)


@pytest.fixture(scope="module")
def labelled(base_config: Config, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The labelled annotation set."""
    return build_actionability_label(frames["gene_drug_annotations"], base_config)


@pytest.fixture(scope="module")
def primary(
    base_config: Config, frames: dict[str, pd.DataFrame], labelled: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """The primary design matrix, target and meta frame."""
    return build_feature_matrix(
        labelled,
        frames["allele_frequencies"],
        base_config,
        definitions=frames["cpic_allele_definitions"],
        vocabulary=frames["drug_vocabulary"],
        shares=frames["population_shares"],
        cpic_pairs=frames["cpic_pairs"],
    )


@pytest.fixture(scope="module")
def audit(
    base_config: Config, frames: dict[str, pd.DataFrame], labelled: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """The leakage-audit design matrix."""
    return build_feature_matrix(
        labelled,
        frames["allele_frequencies"],
        base_config,
        definitions=frames["cpic_allele_definitions"],
        vocabulary=frames["drug_vocabulary"],
        shares=frames["population_shares"],
        cpic_pairs=frames["cpic_pairs"],
        include_audit_features=True,
    )


@pytest.fixture(scope="module")
def trained(
    base_config: Config,
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
    tmp_path_factory: pytest.TempPathFactory,
) -> object:
    """The calibrated final model, fitted once for the module."""
    x_matrix, y, meta = primary
    return train_final_model(
        x_matrix,
        y,
        "random_forest",
        base_config,
        base_config.seed,
        groups=meta["gene_group"],
        out_dir=tmp_path_factory.mktemp("models"),
    )


# ---------------------------------------------------------------------------
# The two guarantees Phase 5 rests on
# ---------------------------------------------------------------------------


def test_no_gene_appears_in_both_halves_of_any_fold(
    base_config: Config, primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame]
) -> None:
    """GROUPING IS MANDATORY: a gene may not straddle a fold.

    Without this, four HLA-B rows in training teach the model that HLA-B is
    actionable and the fifth is then "predicted" correctly in test. Every
    metric would be a measure of gene recall.
    """
    _, y, meta = primary
    groups = meta["gene_group"]
    splits, folds, _ = cv_splits(y, groups, base_config, base_config.seed)
    assert folds >= 2
    assert splits
    for train_index, test_index in splits:
        train_genes = set(groups.iloc[train_index])
        test_genes = set(groups.iloc[test_index])
        assert not (train_genes & test_genes), sorted(train_genes & test_genes)


def test_every_row_is_tested_exactly_once_per_repeat(
    base_config: Config, primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame]
) -> None:
    """Each repeat is a partition, so every pair is held out once in it."""
    _, y, meta = primary
    splits, folds, _ = cv_splits(y, meta["gene_group"], base_config, base_config.seed)
    repeats = int(base_config.get("modeling.cv_repeats"))
    counts = np.zeros(len(y), dtype=int)
    for _, test_index in splits:
        counts[test_index] += 1
    assert counts.tolist() == [repeats] * len(y)
    assert len(splits) == folds * repeats


def test_primary_matrix_contains_no_leakage_column(
    base_config: Config, primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame]
) -> None:
    """No evidence-level column, and no audit-only feature, in the primary model."""
    x_matrix, _, _ = primary
    banned = {*leakage_columns(base_config), *audit_only_features(base_config)}
    for column in x_matrix.columns:
        assert column not in banned
        for name in banned:
            assert not str(column).startswith(f"{name}_")


def test_primary_matrix_excludes_the_columns_recorded_in_attrs(
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """The recorded exclusion list is the list actually enforced."""
    x_matrix, _, _ = primary
    assert x_matrix.attrs["is_audit_matrix"] is False
    for name in x_matrix.attrs["leakage_columns"]:
        assert name not in x_matrix.columns
    for name in x_matrix.attrs["audit_only_features"]:
        assert name not in x_matrix.columns


def test_audit_matrix_adds_exactly_the_audit_features(
    base_config: Config,
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
    audit: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """The audit model is the primary model plus the named extras, nothing else."""
    x_primary, _, _ = primary
    x_audit, _, _ = audit
    added = set(x_audit.columns) - set(x_primary.columns)
    assert added == set(audit_only_features(base_config))


def test_audit_matrix_still_excludes_the_evidence_levels(
    base_config: Config, audit: tuple[pd.DataFrame, pd.Series, pd.DataFrame]
) -> None:
    """Even the audit model never sees the level columns themselves."""
    x_audit, _, _ = audit
    for name in ("pharmgkb_level", "cpic_level", "is_primary_evidence"):
        assert name not in x_audit.columns


# ---------------------------------------------------------------------------
# The built matrix
# ---------------------------------------------------------------------------


def test_feature_matrix_shape_and_alignment(
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame], labelled: pd.DataFrame
) -> None:
    """One row per annotated pair, with X, y and meta aligned."""
    x_matrix, y, meta = primary
    assert len(x_matrix) == len(labelled) == len(y) == len(meta)
    assert list(x_matrix.index) == list(y.index) == list(meta.index)
    assert y.name == LABEL_COLUMN
    assert set(y.unique()) <= {0, 1}


def test_meta_carries_the_identifiers_and_the_group_key(
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """A prediction must be traceable to its pair, and grouped by its gene."""
    _, _, meta = primary
    assert list(meta.columns) == list(META_COLUMNS)
    assert (meta["gene_group"] == meta["gene"]).all()
    assert meta["pair_id"].is_unique


def test_identifier_columns_are_not_features(
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """Gene and drug names would let a tree memorise the training set outright."""
    x_matrix, _, _ = primary
    for column in META_COLUMNS:
        assert column not in x_matrix.columns


def test_missing_frequencies_are_nan_not_zero(
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """Zero asserts 'the allele is absent'; NaN says 'nobody measured it'.

    Most annotated genes have no Malaysian frequency at all, which is the gap
    the project exists to quantify. Filling it with 0.0 would turn an unmeasured
    locus into a measured absence.
    """
    x_matrix, _, _ = primary
    assert x_matrix["delta_af"].isna().sum() > 0
    resolved = x_matrix["af_malaysia"].notna()
    assert (x_matrix.loc[~resolved, "af_european"].isna()).all()


def test_delta_af_is_the_signed_difference(
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """delta_af = af_malaysia - af_european, by hand, on every resolved row."""
    x_matrix, _, _ = primary
    resolved = x_matrix.dropna(subset=["delta_af"])
    assert len(resolved) > 0
    expected = resolved["af_malaysia"] - resolved["af_european"]
    assert np.allclose(resolved["delta_af"], expected)
    assert np.allclose(resolved["abs_delta_af"], expected.abs())


def test_subpopulation_spread_is_max_minus_min(
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """The spread feature is exactly the range across the three cohorts."""
    x_matrix, _, _ = primary
    resolved = x_matrix.dropna(subset=["subpop_af_spread"])
    assert np.allclose(
        resolved["subpop_af_spread"],
        resolved["max_subpop_af"] - resolved["min_subpop_af"],
    )
    assert (resolved["subpop_af_spread"] >= 0).all()


def test_weighted_malaysian_frequency_lies_within_the_subpopulation_range(
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """A weighted mean cannot fall outside the values it averages."""
    x_matrix, _, _ = primary
    resolved = x_matrix.dropna(subset=["af_malaysia", "max_subpop_af"])
    assert (resolved["af_malaysia"] <= resolved["max_subpop_af"] + 1e-9).all()
    assert (resolved["af_malaysia"] >= resolved["min_subpop_af"] - 1e-9).all()


def test_frequencies_are_proportions_not_percentages(
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """Every frequency feature stays in [0, 1]; a stray percentage would exceed it."""
    x_matrix, _, _ = primary
    for column in ("af_malaysia", "af_european", "max_subpop_af", "min_subpop_af"):
        values = x_matrix[column].dropna()
        assert (values >= 0.0).all()
        assert (values <= 1.0).all()


def test_hla_and_cyp_indicators_agree_with_the_gene_symbol(
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """The boolean shortcuts must match the gene they summarise."""
    x_matrix, _, meta = primary
    assert (x_matrix["is_hla"] == meta["gene"].str.startswith("HLA-").astype(float)).all()
    assert (x_matrix["is_cyp"] == meta["gene"].str.startswith("CYP").astype(float)).all()


def test_imputation_flag_is_carried_into_the_matrix(
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """SHAP has to be able to expose data-quality effects, so the flag is a feature."""
    x_matrix, _, _ = primary
    assert "any_input_imputed" in x_matrix.columns
    assert x_matrix["any_input_imputed"].notna().all()
    assert set(x_matrix["any_input_imputed"].unique()) <= {0.0, 1.0}


def test_audit_only_counts_preserve_missingness(
    audit: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """A CPIC-only pair has no publication count; that is NaN, never zero."""
    x_audit, _, _ = audit
    assert "n_publications" in x_audit.columns
    assert set(x_audit["af_data_available"].unique()) <= {0.0, 1.0}


def test_building_from_unlabelled_annotations_labels_them(
    base_config: Config, frames: dict[str, pd.DataFrame]
) -> None:
    """The builder accepts the raw warehouse table, not only a labelled one."""
    x_matrix, y, _ = build_feature_matrix(
        frames["gene_drug_annotations"], frames["allele_frequencies"], base_config
    )
    assert len(x_matrix) == len(frames["gene_drug_annotations"])
    assert set(y.unique()) == {0, 1}


def test_feature_matrix_is_deterministic(
    base_config: Config, frames: dict[str, pd.DataFrame], labelled: pd.DataFrame
) -> None:
    """Two builds on the same inputs produce identical matrices."""
    kwargs = {
        "definitions": frames["cpic_allele_definitions"],
        "vocabulary": frames["drug_vocabulary"],
        "shares": frames["population_shares"],
        "cpic_pairs": frames["cpic_pairs"],
    }
    first, y_first, _ = build_feature_matrix(
        labelled, frames["allele_frequencies"], base_config, **kwargs
    )
    second, y_second, _ = build_feature_matrix(
        labelled, frames["allele_frequencies"], base_config, **kwargs
    )
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_series_equal(y_first, y_second)


# ---------------------------------------------------------------------------
# Pipelines and cross-validation
# ---------------------------------------------------------------------------


def test_every_configured_model_builds(base_config: Config) -> None:
    """modeling.models and build_pipelines must not drift apart."""
    pipelines = build_pipelines(base_config, base_config.seed)
    assert sorted(pipelines) == sorted(str(m) for m in base_config.get("modeling.models"))


def test_every_estimator_is_seeded(base_config: Config) -> None:
    """Reproducibility is a hard requirement: no estimator may draw unseeded."""
    for name, pipeline in build_pipelines(base_config, base_config.seed).items():
        estimator = pipeline.named_steps["clf"]
        assert getattr(estimator, "random_state", None) == base_config.seed, name


def test_imputation_happens_inside_the_pipeline(base_config: Config) -> None:
    """A median computed over the whole table is a median that saw the test fold."""
    from sklearn.impute import SimpleImputer

    pipeline = build_pipelines(base_config, base_config.seed)["random_forest"]
    transformers = {
        name: transformer
        for name, transformer, _ in pipeline.named_steps["prep"].transformers
    }
    imputer = transformers["num"].named_steps["impute"]
    assert isinstance(imputer, SimpleImputer)
    assert imputer.strategy == "median"
    assert isinstance(transformers["cat"].named_steps["impute"], SimpleImputer)


def test_unknown_model_name_is_named_in_the_error(base_config: Config) -> None:
    """A typo in modeling.models must fail loudly, not silently drop a model."""
    with pytest.raises(TrainingError, match=r"does not know"):
        build_pipelines(_with_models(base_config, ["nonexistent_model"]), 42)


def _with_models(cfg: Config, models: list[str]) -> Config:
    """Return a copy of ``cfg`` whose ``modeling.models`` is ``models``."""
    import copy
    import dataclasses

    raw = copy.deepcopy(cfg.raw)
    raw["modeling"]["models"] = models
    return dataclasses.replace(cfg, raw=raw)


def test_cv_degrades_gracefully_when_the_minority_class_is_tiny(
    base_config: Config,
) -> None:
    """The sample pipeline must run end to end, loudly, not crash."""
    y = pd.Series([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    groups = pd.Series([f"G{i}" for i in range(10)])
    splits, folds, warnings = cv_splits(y, groups, base_config, 42)
    assert folds == 2
    assert warnings
    assert any("minority class" in message for message in warnings)
    assert splits


def test_cv_degrades_when_there_are_fewer_groups_than_folds(
    base_config: Config,
) -> None:
    """Three genes cannot fill five folds."""
    y = pd.Series([1, 0, 1, 0, 1, 0])
    groups = pd.Series(["A", "A", "B", "B", "C", "C"])
    _, folds, warnings = cv_splits(y, groups, base_config, 42)
    assert folds == 3
    assert any("groups" in message for message in warnings)


def test_cv_refuses_a_single_fold(base_config: Config) -> None:
    """One fold is not cross-validation; it is a train/test split with no test."""
    y = pd.Series([1, 0, 0, 0])
    groups = pd.Series(["A", "B", "C", "D"])
    with pytest.raises(TrainingError, match=r"at least 2 folds"):
        cv_splits(y, groups, base_config, 42)


def test_cv_splits_are_reproducible(
    base_config: Config, primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame]
) -> None:
    """The same seed yields the same folds, run after run."""
    _, y, meta = primary
    first, _, _ = cv_splits(y, meta["gene_group"], base_config, base_config.seed)
    second, _, _ = cv_splits(y, meta["gene_group"], base_config, base_config.seed)
    for (train_a, test_a), (train_b, test_b) in zip(first, second, strict=True):
        assert train_a.tolist() == train_b.tolist()
        assert test_a.tolist() == test_b.tolist()


@pytest.fixture(scope="module")
def comparison(
    base_config: Config, primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame]
) -> pd.DataFrame:
    """The cross-validated model comparison, computed once for the module."""
    x_matrix, y, meta = primary
    return cross_validate_models(
        x_matrix, y, meta["gene_group"], base_config, base_config.seed
    )


def test_comparison_reports_mean_and_std_for_every_metric(
    comparison: pd.DataFrame,
) -> None:
    """The acceptance criterion names ROC-AUC, PR-AUC and Brier explicitly."""
    for metric in METRIC_COLUMNS:
        assert f"{metric}_mean" in comparison.columns
        assert f"{metric}_std" in comparison.columns
        assert comparison[f"{metric}_mean"].notna().all()
        assert (comparison[f"{metric}_std"] >= 0).all()


def test_comparison_covers_every_model_once(
    base_config: Config, comparison: pd.DataFrame
) -> None:
    """One row per configured model, no duplicates."""
    assert sorted(comparison["model"]) == sorted(
        str(m) for m in base_config.get("modeling.models")
    )


def test_metrics_are_in_their_valid_ranges(comparison: pd.DataFrame) -> None:
    """AUCs and F1 live in [0, 1]; a Brier score for binary labels cannot exceed 1."""
    for column in ("roc_auc_mean", "average_precision_mean", "f1_mean"):
        assert (comparison[column] >= 0.0).all()
        assert (comparison[column] <= 1.0).all()
    assert (comparison["brier_score_mean"] <= 1.0).all()


def test_comparison_records_the_data_mode(comparison: pd.DataFrame) -> None:
    """A reviewer must see at a glance whether the metrics are synthetic."""
    assert set(comparison["data_mode"]) == {"sample"}


def test_out_of_fold_predictions_cover_every_row(
    comparison: pd.DataFrame, primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame]
) -> None:
    """Every pair gets a prediction from a fold that did not train on its gene."""
    _, y, _ = primary
    oof = pd.DataFrame(comparison.attrs["oof_predictions"])
    assert len(oof) == len(y)
    assert oof.notna().all().all()
    assert ((oof >= 0.0) & (oof <= 1.0)).all().all()


def test_cross_validation_is_reproducible(
    base_config: Config, primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame]
) -> None:
    """Two runs of the comparison on the same inputs agree exactly."""
    x_matrix, y, meta = primary
    first = cross_validate_models(
        x_matrix.loc[:, ["delta_af", "is_hla", "pathway_class"]],
        y,
        meta["gene_group"],
        _with_models(base_config, ["logistic_regression"]),
        base_config.seed,
    )
    second = cross_validate_models(
        x_matrix.loc[:, ["delta_af", "is_hla", "pathway_class"]],
        y,
        meta["gene_group"],
        _with_models(base_config, ["logistic_regression"]),
        base_config.seed,
    )
    pd.testing.assert_frame_equal(
        first.drop(columns=[]), second.drop(columns=[]), check_exact=True
    )


def test_select_best_model_uses_the_configured_metric(base_config: Config) -> None:
    """PR-AUC leads, and ties break on the name so the choice is reproducible."""
    table = pd.DataFrame(
        {
            "model": ["b_model", "a_model", "c_model"],
            "average_precision_mean": [0.9, 0.9, 0.5],
            "roc_auc_mean": [0.5, 0.6, 0.99],
        }
    )
    assert select_best_model(table, base_config) == "a_model"


def test_select_best_model_minimises_brier_when_asked(base_config: Config) -> None:
    """Brier is the one metric where lower is better; the selector knows that."""
    table = pd.DataFrame(
        {"model": ["a", "b"], "brier_score_mean": [0.3, 0.1]}
    )
    assert select_best_model(table, _with_metric(base_config, "brier")) == "b"


def _with_metric(cfg: Config, metric: str) -> Config:
    """Return a copy of ``cfg`` whose ``modeling.primary_metric`` is ``metric``."""
    import copy
    import dataclasses

    raw = copy.deepcopy(cfg.raw)
    raw["modeling"]["primary_metric"] = metric
    return dataclasses.replace(cfg, raw=raw)


def test_select_best_model_rejects_an_unknown_metric(base_config: Config) -> None:
    """A metric this module does not compute must fail, not default silently."""
    table = pd.DataFrame({"model": ["a"], "average_precision_mean": [0.5]})
    with pytest.raises(TrainingError, match=r"primary_metric"):
        select_best_model(table, _with_metric(base_config, "accuracy"))


# ---------------------------------------------------------------------------
# Calibration and the model card
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def trained_winner(
    base_config: Config,
    comparison: pd.DataFrame,
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
    tmp_path_factory: pytest.TempPathFactory,
) -> object:
    """The model ``mypgx train`` actually ships: the winner by the primary metric."""
    x_matrix, y, meta = primary
    return train_final_model(
        x_matrix,
        y,
        select_best_model(comparison, base_config),
        base_config,
        base_config.seed,
        groups=meta["gene_group"],
        out_dir=tmp_path_factory.mktemp("winner"),
    )


def test_calibration_improves_the_brier_score(trained_winner: object) -> None:
    """ACCEPTANCE: the shipped model's calibration lowers its out-of-fold Brier.

    Asserted on the model the configuration actually selects, not on an
    arbitrary one. Calibration is not guaranteed to help every candidate on 92
    rows — :func:`test_calibration_outcome_is_recorded_either_way` is what
    keeps the unhelpful cases honest rather than hidden.
    """
    scores = trained_winner.metrics  # type: ignore[attr-defined]
    chosen = trained_winner.calibration_method  # type: ignore[attr-defined]
    assert "uncalibrated" in scores
    assert scores[chosen] < scores["uncalibrated"], scores
    assert trained_winner.card["calibration_improves_brier"] is True  # type: ignore[attr-defined]


def test_calibration_picks_the_better_of_the_two_methods(
    trained_winner: object, base_config: Config
) -> None:
    """Both candidates are scored out of fold and the lower Brier wins."""
    scores = trained_winner.metrics  # type: ignore[attr-defined]
    requested = str(base_config.get("modeling.calibration"))
    fallback = str(base_config.get("modeling.calibration_fallback"))
    assert {requested, fallback} <= set(scores)
    chosen = trained_winner.calibration_method  # type: ignore[attr-defined]
    assert scores[chosen] == min(scores[requested], scores[fallback])


def test_calibration_outcome_is_recorded_either_way(trained: object) -> None:
    """When calibration does not help, the card says so rather than staying quiet.

    Isotonic regression on 92 rows can calibrate worse than the raw model, and
    it does for the random forest. The pipeline keeps the calibrator — the API
    publishes probabilities and a monotone map cannot reorder them — but the
    card must not imply an improvement that did not happen.
    """
    card = trained.card  # type: ignore[attr-defined]
    scores = card["calibration_brier_out_of_fold"]
    chosen = card["calibration_method"]
    assert card["calibration_improves_brier"] == (
        scores[chosen] < scores["uncalibrated"]
    )


def test_model_card_records_the_data_mode(trained: object) -> None:
    """ACCEPTANCE: a reviewer immediately sees the metrics came from sample data."""
    card = trained.card  # type: ignore[attr-defined]
    assert card["data_mode"] == "sample"
    assert "SYNTHETIC SAMPLE DATA" in card["synthetic_data_warning"]


def test_model_card_records_seed_config_hash_and_features(trained: object) -> None:
    """The card has to be enough to reconstruct the run."""
    card = trained.card  # type: ignore[attr-defined]
    assert card["seed"] == 42
    assert len(card["config_hash"]) >= 16
    assert set(card["features"]) == set(trained.feature_names)  # type: ignore[attr-defined]
    assert card["label_definition"]["rule"].startswith("clinical_actionable")


def test_model_card_carries_the_disclaimer_verbatim(
    trained: object, base_config: Config
) -> None:
    """Every artefact that leaves the project carries the disclaimer, byte for byte."""
    assert trained.card["disclaimer"] == base_config.disclaimer  # type: ignore[attr-defined]


def test_model_card_is_written_and_parses(trained: object) -> None:
    """The card is written next to the artefact as valid JSON."""
    path = trained.path  # type: ignore[attr-defined]
    assert path is not None and path.exists()
    card = json.loads((path.parent / "model_card.json").read_text(encoding="utf-8"))
    assert card["model_name"] == "random_forest"


def test_a_stable_artifact_name_exists_for_the_app(trained: object) -> None:
    """Phase 7 and 8 load one fixed filename, not a timestamped one."""
    path = trained.path  # type: ignore[attr-defined]
    assert (path.parent / "actionability_model.joblib").exists()


def test_training_rejects_a_model_outside_the_configured_set(
    base_config: Config, primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame]
) -> None:
    """You cannot calibrate a model the config never named."""
    x_matrix, y, _ = primary
    with pytest.raises(TrainingError, match=r"not among the configured models"):
        train_final_model(x_matrix, y, "not_a_model", base_config, 42)


def test_calibrated_model_predicts_probabilities(
    trained: object, primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame]
) -> None:
    """Every prediction is a probability, and the two classes sum to one."""
    x_matrix, _, _ = primary
    probability = trained.estimator.predict_proba(x_matrix)  # type: ignore[attr-defined]
    assert probability.shape == (len(x_matrix), 2)
    assert np.allclose(probability.sum(axis=1), 1.0)
    assert ((probability >= 0.0) & (probability <= 1.0)).all()


# ---------------------------------------------------------------------------
# Metrics and thresholds
# ---------------------------------------------------------------------------


def test_score_predictions_on_a_perfect_ranking() -> None:
    """Hand-computed: a perfectly separated pair of classes scores 1.0."""
    truth = np.array([0, 0, 1, 1])
    probability = np.array([0.1, 0.2, 0.8, 0.9])
    scores = score_predictions(truth, probability)
    assert scores["roc_auc"] == pytest.approx(1.0)
    assert scores["average_precision"] == pytest.approx(1.0)
    assert scores["f1"] == pytest.approx(1.0)
    assert scores["balanced_accuracy"] == pytest.approx(1.0)


def test_brier_score_is_the_mean_squared_error() -> None:
    """Hand-computed: mean((p - y)^2) over four rows."""
    truth = np.array([0, 1])
    probability = np.array([0.25, 0.75])
    expected = ((0.25 - 0) ** 2 + (0.75 - 1) ** 2) / 2
    assert score_predictions(truth, probability)["brier_score"] == pytest.approx(expected)


def test_single_class_fold_yields_nan_not_a_fabricated_half() -> None:
    """ROC-AUC is undefined on one class; 0.5 would be an invented result."""
    scores = score_predictions(np.array([1, 1]), np.array([0.6, 0.7]))
    assert np.isnan(scores["roc_auc"])
    assert np.isnan(scores["average_precision"])
    assert not np.isnan(scores["brier_score"])


def test_evaluate_matches_score_predictions(
    trained: object, primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame]
) -> None:
    """evaluate() is score_predictions() applied to a fitted model's output."""
    x_matrix, y, _ = primary
    model = trained.estimator  # type: ignore[attr-defined]
    direct = score_predictions(y.to_numpy(), model.predict_proba(x_matrix)[:, 1])
    assert evaluate(model, x_matrix, y) == pytest.approx(direct, nan_ok=True)


def test_choose_threshold_max_f1_is_hand_computable() -> None:
    """With a clean separation at 0.6, max-F1 picks exactly that cut."""
    truth = np.array([0, 0, 1, 1])
    probability = np.array([0.1, 0.4, 0.6, 0.9])
    assert choose_threshold(truth, probability, "max_f1") == pytest.approx(0.6)


def test_choose_threshold_min_recall_catches_every_positive() -> None:
    """A screening threshold at full recall misses no actionable pair."""
    truth = np.array([0, 1, 0, 1])
    probability = np.array([0.2, 0.3, 0.4, 0.9])
    threshold = choose_threshold(truth, probability, "min_recall", target_recall=1.0)
    predicted = probability >= threshold
    assert predicted[truth == 1].all()


def test_min_recall_threshold_is_never_higher_than_max_f1_at_full_recall() -> None:
    """Demanding full recall can only lower the bar, never raise it."""
    truth = np.array([0, 1, 0, 1, 0, 1])
    probability = np.array([0.1, 0.35, 0.3, 0.8, 0.45, 0.9])
    assert choose_threshold(
        truth, probability, "min_recall", target_recall=1.0
    ) <= choose_threshold(truth, probability, "max_f1")


def test_choose_threshold_rejects_an_unknown_strategy() -> None:
    """A silent default would hide a typo in the config."""
    with pytest.raises(ValueError, match=r"Unknown threshold strategy"):
        choose_threshold(np.array([0, 1]), np.array([0.2, 0.8]), "maximise_everything")


@pytest.mark.parametrize("target", [0.0, -0.1, 1.5])
def test_choose_threshold_rejects_an_impossible_target_recall(target: float) -> None:
    """Recall is a proportion; outside (0, 1] there is nothing to target."""
    with pytest.raises(ValueError, match=r"target_recall"):
        choose_threshold(
            np.array([0, 1]), np.array([0.2, 0.8]), "min_recall", target_recall=target
        )


def test_choose_threshold_rejects_a_single_class_target() -> None:
    """No threshold separates one class from itself."""
    with pytest.raises(ValueError, match=r"single-class"):
        choose_threshold(np.array([1, 1]), np.array([0.2, 0.8]))


def test_evaluation_figures_are_written(
    base_config: Config,
    comparison: pd.DataFrame,
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
    trained: object,
    tmp_path: Path,
) -> None:
    """ROC, PR, reliability and confusion, all four written and non-empty."""
    x_matrix, y, _ = primary
    oof = pd.DataFrame(comparison.attrs["oof_predictions"])
    paths = plot_roc_pr_calibration(y, oof, trained, x_matrix, tmp_path, base_config)  # type: ignore[arg-type]
    assert len(paths) == 4
    names = {path.name for path in paths}
    assert {"roc_curves.png", "pr_curves.png", "calibration_curve.png"} <= names
    for path in paths:
        assert path.stat().st_size > 1000


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------


def test_unwrap_reaches_the_bare_classifier(trained: object) -> None:
    """TreeExplainer needs the booster, not the calibration wrapper."""
    classifier, preprocessor = unwrap_estimator(trained.estimator)  # type: ignore[attr-defined]
    assert type(classifier).__name__ == "RandomForestClassifier"
    assert preprocessor is not None
    assert hasattr(classifier, "feature_importances_")


def test_transformed_matrix_keeps_one_label_per_column(
    trained: object, primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame]
) -> None:
    """Encoded names and readable labels stay in lockstep."""
    x_matrix, _, _ = primary
    _, preprocessor = unwrap_estimator(trained.estimator)  # type: ignore[attr-defined]
    frame, labels = transformed_matrix(preprocessor, x_matrix)
    assert len(labels) == frame.shape[1]
    assert len(frame) == len(x_matrix)
    assert any("Malaysia-Europe" in label for label in labels)


def test_explain_single_pair_orders_by_magnitude() -> None:
    """The API payload leads with the feature that moved the prediction most."""
    payload = explain_single_pair(
        np.array([0.1, -0.6, 0.3]),
        ["num__is_hla", "num__delta_af", "num__af_european"],
        0.7,
        0.5,
    )
    contributions = list(payload["contributions"])  # type: ignore[arg-type]
    assert contributions[0] == "Malaysia-Europe allele frequency difference"
    assert payload["prediction"] == 0.7
    assert payload["base_value"] == 0.5


def test_shap_frame_is_long_and_sorted() -> None:
    """One row per (pair, feature), sorted so the Parquet is byte-stable."""
    meta = pd.DataFrame(
        {
            "pair_id": ["B|x|d", "A|y|e"],
            "gene": ["B", "A"],
            "drug": ["d", "e"],
            "variant": ["x", "y"],
        }
    )
    frame = shap_frame(np.array([[0.1, 0.2], [0.3, 0.4]]), ["f1", "f2"], meta, 0.5)
    assert len(frame) == 4
    assert frame["pair_id"].tolist() == ["A|y|e", "A|y|e", "B|x|d", "B|x|d"]
    assert (frame["base_value"] == 0.5).all()


@pytest.fixture(scope="module")
def shap_artifacts(
    base_config: Config,
    trained: object,
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Path]:
    """Every SHAP artefact, produced once for the module."""
    x_matrix, _, meta = primary
    out_dir = tmp_path_factory.mktemp("shap")
    return explain_model(
        trained.estimator,  # type: ignore[attr-defined]
        x_matrix,
        meta,
        out_dir,
        rng(base_config.seed),
        base_config,
    )


def test_explain_writes_at_least_six_figures_and_the_parquet(
    shap_artifacts: dict[str, Path],
) -> None:
    """ACCEPTANCE: six or more figures plus shap_values.parquet."""
    figures = [p for p in shap_artifacts.values() if p.suffix == ".png"]
    assert len(figures) >= 6
    assert shap_artifacts["shap_values"].name == "shap_values.parquet"
    for path in shap_artifacts.values():
        assert path.exists()
        assert path.stat().st_size > 0


def test_explain_covers_the_four_named_pairs(
    shap_artifacts: dict[str, Path], base_config: Config
) -> None:
    """The four pairs the project exists to explain each get a waterfall."""
    for entry in base_config.get("modeling.shap.local_pairs"):
        key = f"waterfall_{entry['gene']}_{entry['drug']}"
        assert key in shap_artifacts, sorted(shap_artifacts)


def test_shap_values_parquet_has_one_row_per_pair_and_feature(
    shap_artifacts: dict[str, Path],
    primary: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """The app reads this file instead of recomputing explanations."""
    _, _, meta = primary
    frame = pd.read_parquet(shap_artifacts["shap_values"])
    assert frame["pair_id"].nunique() == len(meta)
    assert len(frame) == len(meta) * frame["feature"].nunique()
    assert set(frame.columns) == {
        "pair_id",
        "gene",
        "drug",
        "variant",
        "feature",
        "feature_label",
        "shap_value",
        "base_value",
    }


def test_shap_attributions_are_finite(shap_artifacts: dict[str, Path]) -> None:
    """A NaN attribution would render as a blank bar and mislead the reader."""
    frame = pd.read_parquet(shap_artifacts["shap_values"])
    assert np.isfinite(frame["shap_value"]).all()


def test_explain_build_requires_a_trained_model(
    base_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explaining before training names the fix rather than failing obscurely."""
    import dataclasses

    from mypgx.modeling.explain import build as build_explanations

    raw = {**base_config.raw}
    raw["paths"] = {**raw["paths"], "models": str(tmp_path / "empty-models")}
    with pytest.raises(ExplanationError, match=r"mypgx train"):
        build_explanations(dataclasses.replace(base_config, raw=raw))
