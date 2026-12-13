"""SHAP global and local explanations for the calibrated final model (Phase 5).

A probability without an explanation is not usable in a clinical-adjacent
setting. These figures answer, for every prediction, *which feature moved it*.

Two mechanics are worth knowing before reading the code.

**The calibrator has to be unwrapped.** ``CalibratedClassifierCV`` holds a list
of fitted clones, each wrapped again in the preprocessing Pipeline. SHAP's
``TreeExplainer`` needs the bare booster and the *transformed* matrix, so
:func:`unwrap_estimator` digs out the first calibrated clone's classifier and
its preprocessor. The explanations therefore describe the underlying model, not
the isotonic map laid over it — the map is monotone, so it reorders nothing,
but it does mean a SHAP value is in log-odds of the uncalibrated model rather
than in calibrated probability. That is stated on every figure.

**Feature names are the transformed ones.** After one-hot encoding,
``phenotype_category`` has become ``cat__phenotype_category_toxicity`` and
friends. :func:`~mypgx.modeling.features.readable_feature` turns those back into
prose for the plots, so a reader sees "Phenotype category: toxicity" rather
than a transformer prefix.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from mypgx.logging_utils import get_logger
from mypgx.modeling.features import readable_feature

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config

__all__ = [
    "build",
    "compute_shap",
    "explain_model",
    "explain_single_pair",
    "shap_frame",
    "transformed_matrix",
    "unwrap_estimator",
]

logger = get_logger(__name__)

#: Tree models SHAP's TreeExplainer handles directly. Anything else falls back
#: to the linear or the model-agnostic explainer.
_TREE_CLASSES = ("RandomForest", "LGBM", "XGB", "GradientBoosting", "ExtraTrees")


class ExplanationError(RuntimeError):
    """Raised when the model cannot be explained."""


def unwrap_estimator(estimator: Any) -> tuple[Any, Any]:
    """Dig the bare classifier and its preprocessor out of a calibrated pipeline.

    Parameters
    ----------
    estimator : estimator
        Typically ``Pipeline([("calibrated", CalibratedClassifierCV(Pipeline([
        ("prep", ...), ("clf", ...)])))])`` as
        :func:`~mypgx.modeling.train.train_final_model` builds it.

    Returns
    -------
    tuple
        ``(classifier, preprocessor)``. The preprocessor is None when the
        estimator carries none.

    Raises
    ------
    ExplanationError
        If no classifier can be reached.

    Notes
    -----
    ``CalibratedClassifierCV`` with ``cv=5`` fits five clones, one per fold,
    and averages their calibrated outputs. Only the **first** clone is
    explained: explaining all five and averaging the SHAP values would blur
    five slightly different models together and misstate the attribution for
    any one of them. The figures say so.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import Pipeline

    current = estimator
    if isinstance(current, Pipeline) and "calibrated" in dict(current.named_steps):
        current = current.named_steps["calibrated"]
    if isinstance(current, CalibratedClassifierCV):
        if not getattr(current, "calibrated_classifiers_", None):  # pragma: no cover
            raise ExplanationError(
                "CalibratedClassifierCV has no fitted calibrated_classifiers_; the "
                "model must be fitted before it can be explained."
            )
        current = current.calibrated_classifiers_[0].estimator
    if isinstance(current, Pipeline):
        steps = dict(current.named_steps)
        classifier = steps.get("clf")
        if classifier is None:  # pragma: no cover - defensive
            raise ExplanationError(
                f"Pipeline has no 'clf' step; found {sorted(steps)}."
            )
        return classifier, steps.get("prep")
    return current, None


def transformed_matrix(
    preprocessor: Any, x_matrix: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    """Apply the fitted preprocessor and keep readable column names.

    Parameters
    ----------
    preprocessor : transformer or None
        The fitted ColumnTransformer. When None, ``x_matrix`` is returned
        unchanged.
    x_matrix : pandas.DataFrame
        Raw design matrix.

    Returns
    -------
    tuple of (pandas.DataFrame, list of str)
        The transformed matrix with encoded column names, and the matching
        human-readable labels in the same order.
    """
    if preprocessor is None:
        names = [str(c) for c in x_matrix.columns]
        return x_matrix.copy(), [readable_feature(n) for n in names]
    values = preprocessor.transform(x_matrix)
    names = [str(name) for name in preprocessor.get_feature_names_out()]
    frame = pd.DataFrame(np.asarray(values), columns=names, index=x_matrix.index)
    return frame, [readable_feature(name) for name in names]


def _explainer(classifier: Any, background: pd.DataFrame, rng: np.random.Generator) -> Any:
    """Pick the SHAP explainer that matches the model class.

    Parameters
    ----------
    classifier : estimator
        The unwrapped classifier.
    background : pandas.DataFrame
        Transformed training matrix, used as the reference distribution.
    rng : numpy.random.Generator
        Seeded generator. SHAP's sampling explainers take an integer seed, so a
        draw from this generator supplies it — the seed is never read from the
        global state.

    Returns
    -------
    shap.Explainer
        A fitted explainer.
    """
    import shap

    name = type(classifier).__name__
    if any(name.startswith(prefix) for prefix in _TREE_CLASSES):
        return shap.TreeExplainer(classifier, feature_perturbation="tree_path_dependent")
    if name.startswith("LogisticRegression"):
        return shap.LinearExplainer(classifier, background)
    seed = int(rng.integers(0, 2**31 - 1))  # pragma: no cover - fallback path
    return shap.Explainer(  # pragma: no cover - fallback path
        classifier.predict_proba, background, seed=seed
    )


def _positive_class_values(values: Any) -> np.ndarray:
    """Reduce SHAP output to a 2-D array of positive-class attributions.

    Parameters
    ----------
    values : numpy.ndarray or list
        SHAP values as the explainer returned them. Binary tree models return
        either ``(n, f)``, ``(n, f, 2)`` or a two-element list.

    Returns
    -------
    numpy.ndarray
        ``(n_rows, n_features)`` attributions for the positive class.
    """
    if isinstance(values, list):
        return np.asarray(values[-1])
    array = np.asarray(values)
    if array.ndim == 3:
        return array[:, :, -1]
    return array


def _base_value(explainer: Any) -> float:
    """Extract the scalar expected value from an explainer.

    Parameters
    ----------
    explainer : shap.Explainer
        A fitted explainer.

    Returns
    -------
    float
        The model's expected output, the point every waterfall starts from.
    """
    expected = getattr(explainer, "expected_value", 0.0)
    if isinstance(expected, (list, tuple, np.ndarray)):
        array = np.asarray(expected).ravel()
        return float(array[-1])
    return float(expected)


def compute_shap(
    estimator: Any, x_matrix: pd.DataFrame, rng: np.random.Generator
) -> tuple[np.ndarray, list[str], float]:
    """Compute SHAP attributions for a fitted estimator, ready to serve.

    Parameters
    ----------
    estimator : estimator
        The calibrated pipeline from
        :func:`~mypgx.modeling.train.train_final_model`.
    x_matrix : pandas.DataFrame
        The design matrix to explain.
    rng : numpy.random.Generator
        Seeded generator, passed to any sampling explainer.

    Returns
    -------
    tuple
        ``(values, encoded_feature_names, base_value)``, where ``values`` is
        ``(n_rows, n_features)`` positive-class attributions.

    Notes
    -----
    This is the entry point the API uses at startup, so that an explanation can
    be served from memory rather than by running an explainer inside a request
    handler. It wraps the same steps :func:`explain_model` performs before it
    draws anything.
    """
    classifier, preprocessor = unwrap_estimator(estimator)
    transformed, _ = transformed_matrix(preprocessor, x_matrix)
    explainer = _explainer(classifier, transformed, rng)
    values = _positive_class_values(explainer.shap_values(transformed))
    return values, [str(c) for c in transformed.columns], _base_value(explainer)


def shap_frame(
    values: np.ndarray, names: list[str], meta: pd.DataFrame, base_value: float
) -> pd.DataFrame:
    """Lay SHAP values out long, one row per (pair, feature).

    Parameters
    ----------
    values : numpy.ndarray
        ``(n_rows, n_features)`` positive-class attributions.
    names : list of str
        Encoded feature names, in column order.
    meta : pandas.DataFrame
        Identifier columns, aligned to ``values`` by row.
    base_value : float
        The explainer's expected value.

    Returns
    -------
    pandas.DataFrame
        ``pair_id``, ``gene``, ``drug``, ``variant``, ``feature``,
        ``feature_label``, ``shap_value``, ``base_value``, sorted by
        ``(pair_id, feature)`` so the Parquet is byte-stable.
    """
    records: list[dict[str, object]] = []
    for position, (_, row) in enumerate(meta.iterrows()):
        for column, name in enumerate(names):
            records.append(
                {
                    "pair_id": str(row["pair_id"]),
                    "gene": str(row["gene"]),
                    "drug": str(row["drug"]),
                    "variant": str(row["variant"]),
                    "feature": name,
                    "feature_label": readable_feature(name),
                    "shap_value": float(values[position, column]),
                    "base_value": float(base_value),
                }
            )
    frame = pd.DataFrame.from_records(records)
    ordered: pd.DataFrame = frame.sort_values(
        ["pair_id", "feature"], kind="stable"
    ).reset_index(drop=True)
    return ordered


def explain_single_pair(
    values: np.ndarray, names: list[str], prediction: float, base_value: float
) -> dict[str, object]:
    """Build the API's ``/predict-drug`` explanation payload for one pair.

    Parameters
    ----------
    values : numpy.ndarray
        One row of SHAP attributions, length ``n_features``.
    names : list of str
        Encoded feature names, in the same order.
    prediction : float
        The model's predicted probability for the pair.
    base_value : float
        The explainer's expected value.

    Returns
    -------
    dict
        ``{"prediction", "base_value", "contributions"}``, where
        ``contributions`` maps the readable feature label to its SHAP value,
        ordered by descending magnitude so the caller can take the top *k*
        without sorting.

    Examples
    --------
    >>> import numpy as np
    >>> payload = explain_single_pair(
    ...     np.array([0.4, -0.1]), ["num__delta_af", "num__is_hla"], 0.8, 0.5
    ... )
    >>> list(payload["contributions"])[0]
    'Malaysia-Europe allele frequency difference'
    """
    pairs = sorted(
        zip(names, np.asarray(values).ravel().tolist(), strict=True),
        key=lambda item: (-abs(item[1]), item[0]),
    )
    return {
        "prediction": float(prediction),
        "base_value": float(base_value),
        "contributions": {readable_feature(name): float(value) for name, value in pairs},
    }


def explain_model(
    estimator: Any,
    x_matrix: pd.DataFrame,
    meta: pd.DataFrame,
    out_dir: Path,
    rng: np.random.Generator,
    cfg: Config,
) -> dict[str, Path]:
    """Produce every SHAP artefact for the calibrated final model.

    Parameters
    ----------
    estimator : estimator
        The calibrated pipeline from
        :func:`~mypgx.modeling.train.train_final_model`.
    x_matrix : pandas.DataFrame
        Design matrix the model was fitted on.
    meta : pandas.DataFrame
        Identifier columns aligned to ``x_matrix``.
    out_dir : pathlib.Path
        Directory for the figures and ``shap_values.parquet``.
    rng : numpy.random.Generator
        Seeded generator, passed to any sampling explainer.
    cfg : Config
        Active configuration; ``modeling.shap.max_display`` and
        ``modeling.shap.local_pairs``.

    Returns
    -------
    dict of str to pathlib.Path
        Artefact name to path: ``beeswarm``, ``bar``, ``dependence_delta_af``,
        ``shap_values``, and one ``waterfall_<gene>_<drug>`` per configured
        local pair.

    Notes
    -----
    ``shap_values.parquet`` exists so the Streamlit app can render an
    explanation without re-running an explainer on every page load; Phase 8
    reads it directly.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    out_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(cfg.get("modeling.figure_dpi", 150))
    max_display = int(cfg.get("modeling.shap.max_display", 15))

    classifier, preprocessor = unwrap_estimator(estimator)
    transformed, labels = transformed_matrix(preprocessor, x_matrix)
    explainer = _explainer(classifier, transformed, rng)
    values = _positive_class_values(explainer.shap_values(transformed))
    base = _base_value(explainer)
    names = [str(c) for c in transformed.columns]

    note = (
        "SYNTHETIC SAMPLE DATA — illustrative only"
        if cfg.data_mode == "sample"
        else f"data_mode={cfg.data_mode}"
    )
    subtitle = (
        f"{type(classifier).__name__}, uncalibrated log-odds (first calibration "
        f"fold) — {note}"
    )
    display_frame = transformed.copy()
    display_frame.columns = labels
    written: dict[str, Path] = {}

    # --- global beeswarm ---------------------------------------------------
    plt.figure(dpi=dpi)
    shap.summary_plot(
        values, display_frame, max_display=max_display, show=False, plot_size=(9, 6)
    )
    plt.title(f"Feature effects on predicted actionability\n{subtitle}", fontsize=9)
    path = out_dir / "shap_beeswarm.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")
    written["beeswarm"] = path

    # --- global bar --------------------------------------------------------
    plt.figure(dpi=dpi)
    shap.summary_plot(
        values,
        display_frame,
        plot_type="bar",
        max_display=max_display,
        show=False,
        plot_size=(9, 6),
    )
    plt.title(f"Mean |SHAP| by feature\n{subtitle}", fontsize=9)
    path = out_dir / "shap_bar.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")
    written["bar"] = path

    # --- dependence on delta_af -------------------------------------------
    delta_column = next(
        (name for name in names if name.endswith("delta_af") and "abs" not in name),
        None,
    )
    if delta_column is not None:
        plt.figure(dpi=dpi)
        shap.dependence_plot(
            names.index(delta_column),
            values,
            display_frame,
            interaction_index=None,
            show=False,
        )
        plt.title(
            "Effect of the Malaysia-Europe allele frequency difference\n" + subtitle,
            fontsize=9,
        )
        path = out_dir / "shap_dependence_delta_af.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close("all")
        written["dependence_delta_af"] = path
    else:  # pragma: no cover - the primary matrix always carries delta_af
        logger.warning("No delta_af column in the matrix; dependence plot skipped")

    # --- local waterfalls ---------------------------------------------------
    probability = estimator.predict_proba(x_matrix)[:, 1]
    for entry in cfg.get("modeling.shap.local_pairs", []):
        gene = str(entry.get("gene", ""))
        drug = str(entry.get("drug", ""))
        matches = meta.index[(meta["gene"] == gene) & (meta["drug"] == drug)].tolist()
        if not matches:
            logger.warning(
                "No %s-%s pair in the annotation set; its waterfall plot is skipped. "
                "On real data this pair exists; on the sample set it may not.",
                gene,
                drug,
            )
            continue
        position = int(matches[0])
        explanation = shap.Explanation(
            values=values[position],
            base_values=base,
            data=transformed.iloc[position].to_numpy(),
            feature_names=labels,
        )
        plt.figure(dpi=dpi)
        shap.plots.waterfall(explanation, max_display=max_display, show=False)
        plt.title(
            f"{gene} - {drug}: predicted actionability "
            f"{probability[position]:.3f}\n{subtitle}",
            fontsize=9,
        )
        key = f"waterfall_{gene}_{drug}".replace("*", "").replace(":", "")
        path = out_dir / f"{key}.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close("all")
        written[key] = path

    # --- persisted values ---------------------------------------------------
    frame = shap_frame(values, names, meta, base)
    path = out_dir / "shap_values.parquet"
    frame.to_parquet(path, index=False, compression="snappy")
    written["shap_values"] = path

    logger.info(
        "Wrote %d SHAP artefacts to %s (%d rows of attributions)",
        len(written),
        out_dir,
        len(frame),
    )
    return written


def build(cfg: Config) -> dict[str, object]:
    """Run the whole Phase 5 explanation stage.

    Loads the persisted calibrated model, rebuilds the design matrix it was
    fitted on, and writes every SHAP artefact.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    dict
        Summary counts for the CLI, including ``_figures`` and
        ``_elapsed_ms``.

    Raises
    ------
    ExplanationError
        If no model artefact exists, naming ``mypgx train`` as the fix.
    """
    import joblib

    from mypgx.config import rng as make_rng
    from mypgx.logging_utils import write_run_manifest
    from mypgx.modeling.features import build_feature_matrix
    from mypgx.modeling.labels import build_actionability_label
    from mypgx.modeling.train import load_training_frames

    started = time.perf_counter()
    artefact = cfg.path("models") / "actionability_model.joblib"
    if not artefact.exists():
        raise ExplanationError(
            f"No trained model at {artefact}. Run 'mypgx train' first — the "
            "explanation stage explains a model, it does not fit one."
        )
    estimator = joblib.load(artefact)

    frames = load_training_frames(cfg)
    labelled = build_actionability_label(frames["gene_drug_annotations"], cfg)
    x_matrix, y, meta = build_feature_matrix(
        labelled,
        frames["allele_frequencies"],
        cfg,
        definitions=frames["cpic_allele_definitions"],
        vocabulary=frames["drug_vocabulary"],
        shares=frames["population_shares"],
        cpic_pairs=frames["cpic_pairs"],
    )

    out_dir = cfg.path("figures") / "shap"
    written = explain_model(estimator, x_matrix, meta, out_dir, make_rng(cfg.seed), cfg)

    processed = cfg.path("data_processed")
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    write_run_manifest(
        processed,
        stage="explain",
        config=cfg,
        inputs={"model": str(artefact)},
        extra={
            "n_pairs": len(y),
            "artifacts": {name: path.name for name, path in sorted(written.items())},
            "figure_dir": str(out_dir),
            "elapsed_ms": elapsed_ms,
        },
    )

    figures = sorted(
        path.name for path in written.values() if path.suffix.lower() == ".png"
    )
    return {
        "pairs_explained": len(x_matrix),
        "artifacts": len(written),
        "figures": len(figures),
        "_figures": figures,
        "_elapsed_ms": elapsed_ms,
    }
