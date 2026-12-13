"""Gene-grouped cross-validated benchmark of four classifiers (Phase 5).

Two design decisions here are the difference between a meaningful result and a
meaningless one.

**Folds are grouped by gene.** ``StratifiedGroupKFold`` on the ``gene`` column
guarantees that no gene appears in both the training and the test half of any
fold. Without it the model memorises "HLA-B is actionable" from four HLA-B rows
in training and is then scored on the fifth, and every metric becomes a measure
of how well it can recall a gene symbol. scikit-learn has no
``RepeatedStratifiedGroupKFold``, so the repeats here are independent shuffled
runs of ``StratifiedGroupKFold`` with fold-level seeds derived from the global
seed — reproducible, and honest about what is being repeated.

**Imputation lives inside the Pipeline.** The median that fills a missing
``delta_af`` is computed on each fold's training rows only. A median computed
once over the whole table and then cross-validated is a median that has seen
the test fold, and it inflates every metric by a small, invisible amount.

Everything is seeded: every estimator takes ``random_state``, the boosters run
single-threaded with row-wise histogram construction, and two runs of
``mypgx train`` on unchanged inputs produce the same comparison table.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mypgx.logging_utils import get_logger
from mypgx.modeling.evaluate import METRIC_COLUMNS, score_predictions
from mypgx.modeling.features import (
    CATEGORICAL_FEATURES,
    FEATURE_SPEC,
    NUMERIC_FEATURES,
    build_feature_matrix,
)
from mypgx.modeling.labels import (
    LABEL_COLUMN,
    audit_only_features,
    build_actionability_label,
    class_balance,
    label_definition,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config

__all__ = [
    "COMPARISON_COLUMNS",
    "TrainedModel",
    "build",
    "build_pipelines",
    "cross_validate_models",
    "cv_splits",
    "select_best_model",
    "train_final_model",
]

logger = get_logger(__name__)

#: Column order of the model comparison table.
COMPARISON_COLUMNS: tuple[str, ...] = (
    "model",
    "feature_set",
    "n_folds",
    "n_repeats",
    *[f"{metric}_{stat}" for metric in METRIC_COLUMNS for stat in ("mean", "std")],
    "n_rows",
    "n_positive",
    "data_mode",
)

#: Maps ``modeling.primary_metric`` to the metric column it selects on.
_PRIMARY_METRIC_ALIASES: dict[str, str] = {
    "pr_auc": "average_precision",
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
    "brier": "brier_score",
    "brier_score": "brier_score",
    "f1": "f1",
    "balanced_accuracy": "balanced_accuracy",
}

#: Metrics where lower is better, so the winner is the minimum.
_LOWER_IS_BETTER = frozenset({"brier_score"})


class TrainingError(RuntimeError):
    """Raised when the training stage cannot proceed."""


@dataclass(frozen=True)
class TrainedModel:
    """A fitted, calibrated classifier with its model card.

    Attributes
    ----------
    name : str
        Model key from ``modeling.models``.
    estimator : sklearn.pipeline.Pipeline
        The fitted pipeline, calibration wrapper included.
    calibration_method : str
        ``isotonic``, ``sigmoid`` or ``none``, as actually applied.
    feature_names : tuple of str
        Input feature columns, before one-hot expansion.
    metrics : dict
        Out-of-fold metrics of the selected model.
    card : dict
        Model card contents, written alongside the artefact.
    path : pathlib.Path or None
        Where the artefact was persisted, when it was.
    """

    name: str
    estimator: Pipeline
    calibration_method: str
    feature_names: tuple[str, ...]
    metrics: dict[str, float] = field(default_factory=dict)
    card: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None


def _preprocessor(cfg: Config, feature_names: list[str], *, scale: bool) -> ColumnTransformer:
    """Build the imputation and encoding block for one pipeline.

    Parameters
    ----------
    cfg : Config
        Active configuration, for the one-hot rare-category floor.
    feature_names : list of str
        Columns present in ``X``, so the audit matrix's extra columns are
        routed to the numeric branch automatically.
    scale : bool
        Whether to standardise the numeric branch. True only for the linear
        model, whose coefficients are otherwise unreadable; the trees do not
        need it and scaling them would only cost reproducibility surface.

    Returns
    -------
    sklearn.compose.ColumnTransformer
        Numeric branch: median imputation (plus scaling when asked).
        Categorical branch: most-frequent imputation then one-hot, with rare
        categories folded into one ``infrequent`` level so a single-member ATC
        group cannot become its own indicator column.
    """
    categorical = [c for c in CATEGORICAL_FEATURES if c in feature_names]
    numeric = [c for c in feature_names if c not in categorical]

    numeric_steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="median", add_indicator=False))
    ]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    min_frequency = int(cfg.get("modeling.onehot_min_frequency", 3))
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), numeric),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="infrequent_if_exist",
                                min_frequency=min_frequency,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_pipelines(
    cfg: Config, seed: int, *, feature_names: list[str] | None = None
) -> dict[str, Pipeline]:
    """One seeded scikit-learn Pipeline per model named in the config.

    Parameters
    ----------
    cfg : Config
        Active configuration; models from ``modeling.models`` and
        hyperparameters from ``modeling.hyperparameters``.
    seed : int
        Reproducibility seed, set on every estimator that takes one.
    feature_names : list of str, optional
        Columns of the design matrix. Defaults to the primary feature set.

    Returns
    -------
    dict of str to sklearn.pipeline.Pipeline
        Keyed by model name, in configuration order.

    Raises
    ------
    TrainingError
        If ``modeling.models`` names a model this function cannot build.

    Notes
    -----
    The boosters run with ``n_jobs=1``. Multi-threaded histogram construction
    reorders floating-point accumulation, so a parallel LightGBM is *not*
    bit-reproducible even with a fixed seed, and Phase 9 has to prove
    byte-identical output.
    """
    names = [str(name) for name in cfg.get("modeling.models")]
    hyper: dict[str, dict[str, Any]] = cfg.get("modeling.hyperparameters", {}) or {}
    columns = list(feature_names or [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES])

    pipelines: dict[str, Pipeline] = {}
    for name in names:
        params = dict(hyper.get(name, {}))
        if name == "logistic_regression":
            estimator: Any = LogisticRegression(
                class_weight="balanced", random_state=seed, **params
            )
        elif name == "random_forest":
            estimator = RandomForestClassifier(
                class_weight="balanced", random_state=seed, n_jobs=1, **params
            )
        elif name == "lightgbm":
            from lightgbm import LGBMClassifier

            estimator = LGBMClassifier(
                random_state=seed,
                n_jobs=1,
                force_row_wise=True,
                deterministic=True,
                class_weight="balanced",
                **params,
            )
        elif name == "xgboost":
            from xgboost import XGBClassifier

            estimator = XGBClassifier(
                random_state=seed,
                n_jobs=1,
                tree_method="exact",
                eval_metric="logloss",
                **params,
            )
        else:  # pragma: no cover - configuration guard
            raise TrainingError(
                f"modeling.models names '{name}', which build_pipelines does not know "
                f"how to construct. Known models: logistic_regression, random_forest, "
                f"lightgbm, xgboost."
            )
        pipelines[name] = Pipeline(
            [
                (
                    "prep",
                    _preprocessor(
                        cfg, columns, scale=(name == "logistic_regression")
                    ),
                ),
                ("clf", estimator),
            ]
        )
    return pipelines


def cv_splits(
    y: pd.Series, groups: pd.Series, cfg: Config, seed: int
) -> tuple[list[tuple[np.ndarray, np.ndarray]], int, list[str]]:
    """Generate the gene-grouped, stratified cross-validation folds.

    Parameters
    ----------
    y : pandas.Series
        Binary target.
    groups : pandas.Series
        Grouping key, normally the gene symbol. No group may straddle a fold.
    cfg : Config
        Active configuration; ``modeling.cv_folds``, ``modeling.cv_repeats``
        and ``modeling.min_class_per_fold``.
    seed : int
        Base seed; repeat *r* uses ``seed + r``.

    Returns
    -------
    tuple of (list, int, list of str)
        The ``(train_index, test_index)`` pairs across all repeats, the fold
        count actually used, and any warnings raised while degrading it.

    Notes
    -----
    On a small sample set the requested fold count may exceed either the number
    of groups or the size of the minority class. Rather than crash, the count
    degrades to what the data supports and the reason is returned as a warning
    string, which the CLI prints in red — the build prompt requires the sample
    pipeline to run end to end, but a quietly reduced fold count would be worse
    than a crash.
    """
    requested = int(cfg.get("modeling.cv_folds"))
    repeats = int(cfg.get("modeling.cv_repeats"))
    min_per_fold = int(cfg.get("modeling.min_class_per_fold", 1))

    n_groups = int(groups.nunique())
    minority = int(y.value_counts().min())
    warnings: list[str] = []

    folds = requested
    if n_groups < folds:
        warnings.append(
            f"cv_folds={requested} exceeds the {n_groups} distinct "
            f"{cfg.get('modeling.cv_group_column')} groups; degraded to {n_groups} folds."
        )
        folds = n_groups
    affordable = max(1, minority // max(1, min_per_fold))
    if affordable < folds:
        warnings.append(
            f"cv_folds={folds} exceeds what the minority class supports "
            f"({minority} rows at min_class_per_fold={min_per_fold}); degraded to "
            f"{affordable} folds."
        )
        folds = affordable
    if folds < 2:
        raise TrainingError(
            f"Cross-validation needs at least 2 folds; the data supports {folds} "
            f"({n_groups} groups, {minority} minority-class rows). Add annotations "
            "or lower modeling.min_class_per_fold."
        )

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for repeat in range(max(1, repeats)):
        splitter = StratifiedGroupKFold(
            n_splits=folds, shuffle=True, random_state=seed + repeat
        )
        splits.extend(
            (train, test) for train, test in splitter.split(y.to_frame(), y, groups)
        )
    for message in warnings:
        logger.warning("%s", message)
    return splits, folds, warnings


def cross_validate_models(
    x_matrix: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cfg: Config,
    seed: int,
    *,
    feature_set: str = "primary",
) -> pd.DataFrame:
    """Score every configured model over the gene-grouped folds.

    Parameters
    ----------
    x_matrix : pandas.DataFrame
        Design matrix from
        :func:`~mypgx.modeling.features.build_feature_matrix`.
    y : pandas.Series
        Binary target, aligned to ``x_matrix``.
    groups : pandas.Series
        Grouping key, aligned to ``x_matrix``.
    cfg : Config
        Active configuration.
    seed : int
        Reproducibility seed.
    feature_set : str, optional
        ``"primary"`` or ``"audit"``, recorded in the output so the two tables
        can be concatenated without ambiguity.

    Returns
    -------
    pandas.DataFrame
        Columns :data:`COMPARISON_COLUMNS`: mean and standard deviation of
        ROC-AUC, PR-AUC (``average_precision``), Brier score, F1 and balanced
        accuracy, one row per model, sorted by model name. The frame's
        ``attrs`` carry ``oof_predictions`` (a frame of out-of-fold
        probabilities per model) and ``cv_warnings``.

    Notes
    -----
    A fold whose test half contains a single class cannot yield ROC-AUC or
    PR-AUC. Those folds contribute ``nan`` to the affected metrics rather than
    a fabricated 0.5, and the mean is taken over the folds that do carry
    information.
    """
    splits, folds, warnings = cv_splits(y, groups, cfg, seed)
    pipelines = build_pipelines(cfg, seed, feature_names=list(x_matrix.columns))
    repeats = max(1, int(cfg.get("modeling.cv_repeats")))

    rows: list[dict[str, object]] = []
    oof: dict[str, np.ndarray] = {}
    for name in sorted(pipelines):
        pipeline = pipelines[name]
        fold_scores: list[dict[str, float]] = []
        predictions = np.full(len(y), np.nan, dtype=float)
        counts = np.zeros(len(y), dtype=float)
        for train_index, test_index in splits:
            model = clone_pipeline(pipeline)
            model.fit(x_matrix.iloc[train_index], y.iloc[train_index])
            probability = model.predict_proba(x_matrix.iloc[test_index])[:, 1]
            fold_scores.append(score_predictions(y.iloc[test_index].to_numpy(), probability))
            predictions[test_index] = np.where(
                np.isnan(predictions[test_index]),
                probability,
                predictions[test_index] + probability,
            )
            counts[test_index] += 1.0
        oof[name] = np.divide(
            predictions, np.maximum(counts, 1.0), out=predictions, where=counts > 0
        )

        scored = pd.DataFrame(fold_scores)
        row: dict[str, object] = {
            "model": name,
            "feature_set": feature_set,
            "n_folds": folds,
            "n_repeats": repeats,
            "n_rows": len(y),
            "n_positive": int(y.sum()),
            "data_mode": cfg.data_mode,
        }
        for metric in METRIC_COLUMNS:
            values = scored[metric].astype(float)
            row[f"{metric}_mean"] = float(values.mean(skipna=True))
            row[f"{metric}_std"] = float(values.std(ddof=0, skipna=True))
        rows.append(row)
        logger.info(
            "%s [%s]: PR-AUC %.3f +- %.3f, ROC-AUC %.3f, Brier %.3f over %d folds",
            name,
            feature_set,
            row["average_precision_mean"],
            row["average_precision_std"],
            row["roc_auc_mean"],
            row["brier_score_mean"],
            len(splits),
        )

    table = pd.DataFrame.from_records(rows, columns=list(COMPARISON_COLUMNS))
    ordered: pd.DataFrame = table.sort_values("model", kind="stable").reset_index(drop=True)
    # Stored as plain lists, not a DataFrame or ndarray: pandas compares two
    # frames' attrs for equality on every merge and concat, and the truth value
    # of a DataFrame or an array is ambiguous.
    ordered.attrs["oof_predictions"] = {
        name: [float(v) for v in values] for name, values in sorted(oof.items())
    }
    ordered.attrs["cv_warnings"] = warnings
    ordered.attrs["n_splits"] = len(splits)
    return ordered


def clone_pipeline(pipeline: Pipeline) -> Pipeline:
    """Return an unfitted copy of a pipeline.

    Parameters
    ----------
    pipeline : sklearn.pipeline.Pipeline
        Pipeline to copy.

    Returns
    -------
    sklearn.pipeline.Pipeline
        A clone with identical, still-seeded hyperparameters and no fitted
        state, so folds cannot contaminate one another.
    """
    from sklearn.base import clone

    cloned: Pipeline = clone(pipeline)
    return cloned


def select_best_model(comparison: pd.DataFrame, cfg: Config) -> str:
    """Name the winner by ``modeling.primary_metric``.

    Parameters
    ----------
    comparison : pandas.DataFrame
        Output of :func:`cross_validate_models`.
    cfg : Config
        Active configuration.

    Returns
    -------
    str
        Winning model name. Ties break on model name so the choice is
        reproducible rather than dependent on row order.

    Raises
    ------
    TrainingError
        If ``modeling.primary_metric`` is not one this module computes.
    """
    configured = str(cfg.get("modeling.primary_metric"))
    metric = _PRIMARY_METRIC_ALIASES.get(configured)
    if metric is None:
        raise TrainingError(
            f"modeling.primary_metric is '{configured}', which is not among "
            f"{sorted(_PRIMARY_METRIC_ALIASES)}."
        )
    column = f"{metric}_mean"
    ascending = metric in _LOWER_IS_BETTER
    ranked: pd.DataFrame = comparison.sort_values(
        [column, "model"], ascending=[ascending, True], kind="stable"
    )
    return str(ranked.iloc[0]["model"])


def _out_of_fold_brier(
    pipeline: Pipeline,
    x_matrix: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    """Mean out-of-fold Brier score of one pipeline.

    Parameters
    ----------
    pipeline : sklearn.pipeline.Pipeline
        Pipeline to score; cloned per fold, never fitted in place.
    x_matrix : pandas.DataFrame
        Design matrix.
    y : pandas.Series
        Binary target.
    splits : list of tuple
        Fold indices from :func:`cv_splits`.

    Returns
    -------
    float
        Mean Brier score across folds. Lower is better.
    """
    from sklearn.metrics import brier_score_loss

    scores: list[float] = []
    for train_index, test_index in splits:
        model = clone_pipeline(pipeline)
        model.fit(x_matrix.iloc[train_index], y.iloc[train_index])
        probability = model.predict_proba(x_matrix.iloc[test_index])[:, 1]
        scores.append(float(brier_score_loss(y.iloc[test_index], probability)))
    return float(np.mean(scores))


def train_final_model(
    x_matrix: pd.DataFrame,
    y: pd.Series,
    best_model_name: str,
    cfg: Config,
    seed: int,
    *,
    groups: pd.Series | None = None,
    extra_card: dict[str, Any] | None = None,
    out_dir: Path | None = None,
) -> TrainedModel:
    """Fit the winner on all rows, calibrate it, and persist it with a card.

    Parameters
    ----------
    x_matrix : pandas.DataFrame
        Design matrix.
    y : pandas.Series
        Binary target.
    best_model_name : str
        Winner from :func:`select_best_model`.
    cfg : Config
        Active configuration.
    seed : int
        Reproducibility seed.
    groups : pandas.Series, optional
        Grouping key. Required to compare calibrated against uncalibrated
        Brier out of fold; without it the configured method is applied
        unchecked.
    extra_card : dict, optional
        Extra model-card entries, merged over the computed ones.
    out_dir : pathlib.Path, optional
        Where to write the artefact. Defaults to ``paths.models``. Pass
        ``None`` only with ``cfg`` configured, never to skip writing.

    Returns
    -------
    TrainedModel
        The fitted, calibrated estimator with its card and artefact path.

    Notes
    -----
    The calibrator is chosen by *out-of-fold* Brier score between
    ``modeling.calibration`` and ``modeling.calibration_fallback``, because
    isotonic regression needs more rows than a 92-pair sample set supplies and
    can easily calibrate worse than the raw model. Whichever wins, both scores
    go into the card, so the acceptance criterion "the calibrated model has the
    lower Brier score" can be checked rather than assumed.

    Two artefacts are written: ``<name>_<timestamp>.joblib``, which is the
    versioned record, and ``actionability_model.joblib``, a stable name for the
    API and the app to load. Pickles are not byte-reproducible — they embed
    library versions and memory layout — so Phase 9's reproducibility proof
    covers the metrics tables and the model card, not the ``.joblib`` bytes.
    """
    import joblib

    from mypgx.logging_utils import git_commit, library_versions

    pipelines = build_pipelines(cfg, seed, feature_names=list(x_matrix.columns))
    if best_model_name not in pipelines:
        raise TrainingError(
            f"'{best_model_name}' is not among the configured models "
            f"{sorted(pipelines)}."
        )
    base = pipelines[best_model_name]

    method = str(cfg.get("modeling.calibration"))
    fallback = str(cfg.get("modeling.calibration_fallback", "sigmoid"))
    calibration_folds = int(cfg.get("modeling.calibration_cv_folds", 5))
    select_by_brier = bool(cfg.get("modeling.calibration_select_by_brier", True))

    def _wrap(name: str) -> Pipeline:
        return Pipeline(
            [
                (
                    "calibrated",
                    CalibratedClassifierCV(
                        clone_pipeline(base), method=name, cv=calibration_folds
                    ),
                )
            ]
        )

    brier_scores: dict[str, float] = {}
    chosen = method
    if groups is not None and select_by_brier:
        splits, _, _ = cv_splits(y, groups, cfg, seed)
        brier_scores["uncalibrated"] = _out_of_fold_brier(base, x_matrix, y, splits)
        for candidate in dict.fromkeys([method, fallback]):
            brier_scores[candidate] = _out_of_fold_brier(
                _wrap(candidate), x_matrix, y, splits
            )
        chosen = min(
            dict.fromkeys([method, fallback]), key=lambda name: brier_scores[name]
        )
        if brier_scores[chosen] >= brier_scores["uncalibrated"]:
            logger.warning(
                "NEITHER calibrator improved the out-of-fold Brier score for '%s' "
                "(best calibrated %.4f vs uncalibrated %.4f). The calibrator is kept "
                "anyway, because the API publishes probabilities and a monotone map "
                "cannot reorder them, but the model card records "
                "calibration_improves_brier: false and the figure should be read with "
                "that in mind. On a %d-row dataset this is a sample-size effect, not "
                "a defect. See docs/assumptions.md A5.5.",
                best_model_name,
                brier_scores[chosen],
                brier_scores["uncalibrated"],
                len(y),
            )
        if chosen != method:
            logger.warning(
                "Calibration method '%s' scored a worse out-of-fold Brier (%.4f) than "
                "the fallback '%s' (%.4f); using the fallback. Recorded in the model "
                "card as calibration_method.",
                method,
                brier_scores[method],
                chosen,
                brier_scores[chosen],
            )

    estimator = _wrap(chosen)
    estimator.fit(x_matrix, y)

    card: dict[str, Any] = {
        "model_name": best_model_name,
        "calibration_method": chosen,
        "calibration_requested": method,
        "calibration_brier_out_of_fold": brier_scores,
        "calibration_improves_brier": (
            bool(brier_scores[chosen] < brier_scores["uncalibrated"])
            if "uncalibrated" in brier_scores
            else None
        ),
        "features": {name: FEATURE_SPEC.get(name, "") for name in x_matrix.columns},
        "n_features_in": int(x_matrix.shape[1]),
        "class_balance": {
            "n_rows": float(len(y)),
            "n_positive": float(y.sum()),
            "positive_rate": float(y.mean()),
        },
        "seed": int(seed),
        "config_hash": cfg.hash,
        "config_version": cfg.version,
        "data_mode": cfg.data_mode,
        "synthetic_data_warning": (
            "Metrics were computed on SYNTHETIC SAMPLE DATA and describe the "
            "pipeline, not real pharmacogenomic evidence."
            if cfg.data_mode == "sample"
            else ""
        ),
        "label_definition": label_definition(cfg),
        "feature_matrix_attrs": {
            key: value
            for key, value in x_matrix.attrs.items()
            if key != "oof_predictions"
        },
        "library_versions": library_versions(),
        "git_commit": git_commit(cfg.root),
        "disclaimer": cfg.disclaimer,
    }
    if extra_card:
        card.update(extra_card)

    target_dir = out_dir if out_dir is not None else cfg.path("models")
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    artefact = target_dir / f"{best_model_name}_{stamp}.joblib"
    joblib.dump(estimator, artefact)
    joblib.dump(estimator, target_dir / "actionability_model.joblib")
    card["artifact"] = artefact.name
    (target_dir / "model_card.json").write_text(
        json.dumps(card, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )

    logger.info(
        "Final model: %s, calibration=%s, written to %s",
        best_model_name,
        chosen,
        artefact.name,
    )
    return TrainedModel(
        name=best_model_name,
        estimator=estimator,
        calibration_method=chosen,
        feature_names=tuple(str(c) for c in x_matrix.columns),
        metrics={k: float(v) for k, v in brier_scores.items()},
        card=card,
        path=artefact,
    )


def load_training_frames(cfg: Config) -> dict[str, pd.DataFrame]:
    """Read every warehouse table the modelling layer consumes.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    dict of str to pandas.DataFrame
        ``gene_drug_annotations``, ``allele_frequencies``,
        ``cpic_allele_definitions``, ``drug_vocabulary``, ``population_shares``
        and ``cpic_pairs``.
    """
    from mypgx.etl.build_warehouse import read_table

    names = (
        "gene_drug_annotations",
        "allele_frequencies",
        "cpic_allele_definitions",
        "drug_vocabulary",
        "population_shares",
        "cpic_pairs",
    )
    return {name: read_table(cfg, name) for name in names}


def build(cfg: Config) -> dict[str, object]:
    """Run the whole Phase 5 training stage.

    Labels the annotations, builds the primary and audit matrices,
    cross-validates every model over gene-grouped folds, calibrates the winner,
    writes the comparison tables, the evaluation figures and the model card.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    dict
        Summary counts for the CLI, including ``_elapsed_ms`` and
        ``_warnings``.
    """
    from mypgx.logging_utils import write_run_manifest
    from mypgx.modeling.evaluate import plot_roc_pr_calibration

    started = time.perf_counter()
    frames = load_training_frames(cfg)

    labelled = build_actionability_label(frames["gene_drug_annotations"], cfg)
    balance = class_balance(labelled)
    audit_features = audit_only_features(cfg)

    common: dict[str, Any] = {
        "definitions": frames["cpic_allele_definitions"],
        "vocabulary": frames["drug_vocabulary"],
        "shares": frames["population_shares"],
        "cpic_pairs": frames["cpic_pairs"],
    }
    x_matrix, y, meta = build_feature_matrix(
        labelled, frames["allele_frequencies"], cfg, **common
    )
    groups = meta["gene_group"]

    comparison = cross_validate_models(x_matrix, y, groups, cfg, cfg.seed)
    tables = [comparison]
    audit_delta: dict[str, float] = {}

    if bool(cfg.get("modeling.run_leakage_audit", True)):
        x_audit, y_audit, meta_audit = build_feature_matrix(
            labelled,
            frames["allele_frequencies"],
            cfg,
            include_audit_features=True,
            **common,
        )
        audit = cross_validate_models(
            x_audit,
            y_audit,
            meta_audit["gene_group"],
            cfg,
            cfg.seed,
            feature_set="audit",
        )
        tables.append(audit)
        merged = comparison.merge(audit, on="model", suffixes=("_primary", "_audit"))
        audit_delta = {
            str(row["model"]): float(
                row["average_precision_mean_audit"]
                - row["average_precision_mean_primary"]
            )
            for row in merged.to_dict("records")
        }

    # Strip attrs before concatenating: pandas compares the frames' attrs for
    # equality, and these carry a DataFrame of out-of-fold predictions, whose
    # truth value is ambiguous.
    plain: list[pd.DataFrame] = []
    for table in tables:
        copied = table.copy()
        copied.attrs = {}
        plain.append(copied)

    all_results: pd.DataFrame = (
        pd.concat(plain, ignore_index=True)
        .sort_values(["feature_set", "model"], kind="stable")
        .reset_index(drop=True)
    )

    best = select_best_model(comparison, cfg)
    trained = train_final_model(
        x_matrix,
        y,
        best,
        cfg,
        cfg.seed,
        groups=groups,
        extra_card={
            "cv": {
                "group_column": str(cfg.get("modeling.cv_group_column")),
                "n_folds": int(comparison.iloc[0]["n_folds"]),
                "n_repeats": int(comparison.iloc[0]["n_repeats"]),
                "n_splits": int(comparison.attrs.get("n_splits", 0)),
                "warnings": list(comparison.attrs.get("cv_warnings", [])),
            },
            "model_comparison": comparison.to_dict("records"),
            "leakage_audit_pr_auc_delta": audit_delta,
            "class_balance_full": balance,
        },
    )

    processed = cfg.path("data_processed")
    table_dir = cfg.path("tables")
    figure_dir = cfg.path("figures") / "model"
    all_results.to_csv(
        table_dir / "model_comparison.csv", index=False, lineterminator="\n"
    )
    all_results.to_parquet(
        processed / "model_comparison.parquet", index=False, compression="snappy"
    )
    features_doc: pd.DataFrame = pd.DataFrame.from_records(
        [
            {
                "feature": name,
                "description": FEATURE_SPEC[name],
                "in_primary_model": name in x_matrix.columns,
                "audit_only": name in audit_features,
            }
            for name in sorted(FEATURE_SPEC)
        ]
    )
    features_doc.to_csv(
        table_dir / "model_features.csv", index=False, lineterminator="\n"
    )

    oof = pd.DataFrame(comparison.attrs["oof_predictions"])
    figures = plot_roc_pr_calibration(
        y,
        oof,
        trained,
        x_matrix,
        figure_dir,
        cfg,
    )

    labelled_out = labelled.loc[
        :, ["gene", "drug", "variant", LABEL_COLUMN, "actionability_tier"]
    ]
    labelled_out.to_parquet(
        processed / "actionability_labels.parquet", index=False, compression="snappy"
    )

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    write_run_manifest(
        processed,
        stage="train",
        config=cfg,
        inputs={
            "gene_drug_annotations": str(processed / "gene_drug_annotations.parquet"),
            "allele_frequencies": str(processed / "allele_frequencies.parquet"),
        },
        extra={
            "n_pairs": len(y),
            "n_positive": int(y.sum()),
            "n_features_primary": int(x_matrix.shape[1]),
            "best_model": best,
            "primary_metric": str(cfg.get("modeling.primary_metric")),
            "calibration_method": trained.calibration_method,
            "calibration_brier": trained.metrics,
            "leakage_audit_pr_auc_delta": audit_delta,
            "cv_warnings": list(comparison.attrs.get("cv_warnings", [])),
            "figures": [p.name for p in figures],
            "elapsed_ms": elapsed_ms,
        },
    )

    return {
        "pairs": len(y),
        "positive": int(y.sum()),
        "features": int(x_matrix.shape[1]),
        "models_compared": int(comparison.shape[0]),
        "cv_folds": int(comparison.iloc[0]["n_folds"]),
        "cv_splits": int(comparison.attrs.get("n_splits", 0)),
        "figures": len(figures),
        "_best_model": best,
        "_calibration": trained.calibration_method,
        "_comparison": comparison,
        "_audit_delta": audit_delta,
        "_warnings": list(comparison.attrs.get("cv_warnings", [])),
        "_elapsed_ms": elapsed_ms,
    }
