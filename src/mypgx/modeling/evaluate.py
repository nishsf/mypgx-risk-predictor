"""ROC-AUC, PR-AUC, Brier score, calibration curves and threshold choice (Phase 5).

**PR-AUC is the headline metric.** The actionable class is the minority, and
ROC-AUC on an imbalanced target flatters a model that is mostly confident about
the easy negatives. Average precision answers the question a screening
programme actually asks: of the pairs this model flags, how many are real?

**The operating point is reported two ways.** ``max_f1`` balances the two error
types; ``min_recall`` accepts whatever precision is necessary to catch a target
share of the actionable pairs, because a missed actionable pair means a patient
is prescribed a drug their genotype cannot handle, while a false positive means
a pharmacist reads one more advisory.

Every metric here is computed from **out-of-fold** predictions. A metric
computed on the rows the model was fitted on is not an estimate of anything.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from mypgx.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config
    from mypgx.modeling.train import TrainedModel

__all__ = [
    "METRIC_COLUMNS",
    "choose_threshold",
    "evaluate",
    "plot_confusion_at_threshold",
    "plot_roc_pr_calibration",
    "score_predictions",
]

logger = get_logger(__name__)

#: Metrics reported for every model, in table order. ``average_precision`` is
#: PR-AUC; ``brier_score`` is the only one where lower is better.
METRIC_COLUMNS: tuple[str, ...] = (
    "roc_auc",
    "average_precision",
    "brier_score",
    "f1",
    "balanced_accuracy",
)


def score_predictions(
    y_true: np.ndarray, y_prob: np.ndarray, *, threshold: float = 0.5
) -> dict[str, float]:
    """Score one set of probabilistic predictions.

    Parameters
    ----------
    y_true : numpy.ndarray
        Binary ground truth, 0 or 1.
    y_prob : numpy.ndarray
        Predicted probability of the positive class, in [0, 1].
    threshold : float, optional
        Cut-off for the threshold-dependent metrics (F1, balanced accuracy).
        Default 0.5; :func:`choose_threshold` supplies a tuned one.

    Returns
    -------
    dict
        One entry per :data:`METRIC_COLUMNS`. Ranking metrics are ``nan`` when
        ``y_true`` holds a single class — undefined, and reporting 0.5 there
        would invent a result.

    Examples
    --------
    >>> import numpy as np
    >>> scores = score_predictions(np.array([0, 1]), np.array([0.2, 0.9]))
    >>> scores["roc_auc"], scores["brier_score"] < 0.03
    (1.0, True)
    """
    truth = np.asarray(y_true).astype(int)
    probability = np.asarray(y_prob).astype(float)
    predicted = (probability >= threshold).astype(int)
    single_class = len(np.unique(truth)) < 2

    return {
        "roc_auc": float("nan") if single_class else float(roc_auc_score(truth, probability)),
        "average_precision": float("nan")
        if single_class
        else float(average_precision_score(truth, probability)),
        "brier_score": float(brier_score_loss(truth, probability)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "balanced_accuracy": float("nan")
        if single_class
        else float(balanced_accuracy_score(truth, predicted)),
    }


def evaluate(model: Any, x_matrix: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Score a fitted model on a dataset.

    Parameters
    ----------
    model : estimator
        Any fitted estimator exposing ``predict_proba``.
    x_matrix : pandas.DataFrame
        Design matrix.
    y : pandas.Series
        Binary target.

    Returns
    -------
    dict
        One entry per :data:`METRIC_COLUMNS`.

    Warnings
    --------
    Scoring on the rows the model was fitted on measures memorisation, not
    skill. Pass held-out rows, or use the out-of-fold predictions that
    :func:`~mypgx.modeling.train.cross_validate_models` returns in its
    ``attrs``.
    """
    probability = model.predict_proba(x_matrix)[:, 1]
    return score_predictions(y.to_numpy(), probability)


def choose_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    strategy: str = "max_f1",
    *,
    target_recall: float = 0.9,
) -> float:
    """Pick a decision threshold.

    Parameters
    ----------
    y_true : numpy.ndarray
        Binary ground truth.
    y_prob : numpy.ndarray
        Predicted probability of the positive class.
    strategy : str, optional
        ``"max_f1"`` maximises F1. ``"min_recall"`` returns the highest
        threshold whose recall is at least ``target_recall``, trading precision
        for sensitivity.
    target_recall : float, optional
        Required recall under ``min_recall``. Default 0.9.

    Returns
    -------
    float
        A threshold in [0, 1].

    Raises
    ------
    ValueError
        If ``strategy`` is unknown, or ``target_recall`` is outside (0, 1].

    Notes
    -----
    In a screening context a false negative — an actionable pair the model
    calls safe — costs more than a false positive, which costs a pharmacist one
    extra advisory. ``min_recall`` encodes that asymmetry explicitly rather than
    hiding it in a weighted F-score.

    Examples
    --------
    >>> import numpy as np
    >>> truth = np.array([0, 0, 1, 1])
    >>> probs = np.array([0.1, 0.4, 0.6, 0.9])
    >>> float(choose_threshold(truth, probs, "max_f1"))
    0.6
    >>> float(choose_threshold(truth, probs, "min_recall", target_recall=1.0))
    0.6
    """
    truth = np.asarray(y_true).astype(int)
    probability = np.asarray(y_prob).astype(float)
    if not 0.0 < target_recall <= 1.0:
        raise ValueError(
            f"target_recall must be in (0, 1]; got {target_recall}."
        )
    if len(np.unique(truth)) < 2:
        raise ValueError(
            "Cannot choose a threshold from a single-class target: both an "
            "actionable and a non-actionable pair are needed."
        )

    precision, recall, thresholds = precision_recall_curve(truth, probability)
    # precision_recall_curve returns one more point than thresholds; the last
    # point is the degenerate (recall=0, precision=1) corner, which has no
    # threshold and must not be selected.
    precision, recall = precision[:-1], recall[:-1]

    if strategy == "max_f1":
        denominator = precision + recall
        f1 = np.divide(
            2 * precision * recall,
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 0,
        )
        return float(thresholds[int(np.argmax(f1))])
    if strategy == "min_recall":
        eligible = np.flatnonzero(recall >= target_recall)
        if eligible.size == 0:  # pragma: no cover - defensive
            return float(thresholds.min())
        return float(thresholds[eligible[int(np.argmax(thresholds[eligible]))]])
    raise ValueError(
        f"Unknown threshold strategy '{strategy}'; expected 'max_f1' or 'min_recall'."
    )


def _figure(cfg: Config) -> tuple[Any, Any]:
    """Create a matplotlib figure and axis with the configured resolution.

    Parameters
    ----------
    cfg : Config
        Active configuration; ``modeling.figure_dpi``.

    Returns
    -------
    tuple
        ``(figure, axis)``. The Agg backend is forced, so figures render with
        no display attached.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 5), dpi=int(cfg.get("modeling.figure_dpi", 150)))
    return figure, axis


def _disclaim(figure: Any, cfg: Config) -> None:
    """Stamp the data mode on a figure so no plot travels without it.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to annotate.
    cfg : Config
        Active configuration.
    """
    note = (
        "SYNTHETIC SAMPLE DATA — illustrative only, not a population estimate"
        if cfg.data_mode == "sample"
        else f"data_mode={cfg.data_mode}"
    )
    figure.text(
        0.5,
        0.005,
        note,
        ha="center",
        fontsize=7,
        color="firebrick" if cfg.data_mode == "sample" else "dimgray",
    )


def plot_roc_pr_calibration(
    y: pd.Series,
    oof_predictions: pd.DataFrame,
    trained: TrainedModel | None,
    x_matrix: pd.DataFrame,
    out_dir: Path,
    cfg: Config,
) -> list[Path]:
    """Write the ROC, precision-recall and reliability figures.

    Parameters
    ----------
    y : pandas.Series
        Binary target.
    oof_predictions : pandas.DataFrame
        One column per model, holding that model's out-of-fold probability for
        every row — from ``cross_validate_models(...).attrs["oof_predictions"]``.
    trained : TrainedModel or None
        The calibrated final model, for the reliability diagram. When None the
        reliability diagram is skipped.
    x_matrix : pandas.DataFrame
        Design matrix, for re-predicting with the calibrated model.
    out_dir : pathlib.Path
        Directory to write into; created if absent.
    cfg : Config
        Active configuration.

    Returns
    -------
    list of pathlib.Path
        Paths written, in a deterministic order.

    Notes
    -----
    The ROC and PR curves are drawn from **out-of-fold** predictions, so the
    curves describe generalisation. The reliability diagram is drawn from the
    calibrated model's in-sample predictions and is labelled as such on the
    figure: its purpose is to show the shape of the calibration map, and the
    honest Brier comparison is the out-of-fold one in the model card.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    truth = y.to_numpy().astype(int)
    written: list[Path] = []

    # --- ROC ---------------------------------------------------------------
    figure, axis = _figure(cfg)
    for name in sorted(oof_predictions.columns):
        probability = oof_predictions[name].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(truth, probability)
        axis.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(truth, probability):.3f})")
    axis.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="chance")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("ROC — out-of-fold, gene-grouped folds")
    axis.legend(loc="lower right", fontsize=8)
    _disclaim(figure, cfg)
    roc_path = out_dir / "roc_curves.png"
    figure.savefig(roc_path, bbox_inches="tight")
    plt.close(figure)
    written.append(roc_path)

    # --- Precision-recall --------------------------------------------------
    figure, axis = _figure(cfg)
    baseline = float(truth.mean())
    for name in sorted(oof_predictions.columns):
        probability = oof_predictions[name].to_numpy(dtype=float)
        precision, recall, _ = precision_recall_curve(truth, probability)
        axis.plot(
            recall,
            precision,
            label=f"{name} (AP {average_precision_score(truth, probability):.3f})",
        )
    axis.axhline(baseline, color="k", linestyle="--", linewidth=0.8, label=f"baseline {baseline:.2f}")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-recall — out-of-fold (PR-AUC is the headline metric)")
    axis.legend(loc="lower left", fontsize=8)
    _disclaim(figure, cfg)
    pr_path = out_dir / "pr_curves.png"
    figure.savefig(pr_path, bbox_inches="tight")
    plt.close(figure)
    written.append(pr_path)

    # --- Reliability -------------------------------------------------------
    if trained is not None:
        from sklearn.calibration import calibration_curve

        probability = trained.estimator.predict_proba(x_matrix)[:, 1]
        bins = min(10, max(3, int(len(truth) // 10)))
        # strategy is passed explicitly: its scikit-learn default changes in
        # 1.12, and a figure that silently rebins between library versions is
        # not reproducible.
        fraction, mean_predicted = calibration_curve(
            truth, probability, n_bins=bins, strategy="uniform"
        )
        figure, axis = _figure(cfg)
        axis.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="perfect calibration")
        axis.plot(mean_predicted, fraction, "o-", label=f"{trained.name} ({trained.calibration_method})")
        axis.set_xlabel("Mean predicted probability")
        axis.set_ylabel("Observed actionable fraction")
        axis.set_title(
            f"Reliability — calibrated {trained.name}, in-sample "
            f"({bins} bins; out-of-fold Brier in the model card)"
        )
        axis.legend(loc="upper left", fontsize=8)
        _disclaim(figure, cfg)
        calibration_path = out_dir / "calibration_curve.png"
        figure.savefig(calibration_path, bbox_inches="tight")
        plt.close(figure)
        written.append(calibration_path)

        threshold = choose_threshold(
            truth,
            probability,
            str(cfg.get("modeling.threshold_strategy", "max_f1")),
            target_recall=float(cfg.get("modeling.target_recall", 0.9)),
        )
        written.append(
            plot_confusion_at_threshold(
                trained.estimator, x_matrix, y, threshold, out_dir, cfg
            )
        )

    logger.info("Wrote %d evaluation figures to %s", len(written), out_dir)
    return written


def plot_confusion_at_threshold(
    model: Any,
    x_matrix: pd.DataFrame,
    y: pd.Series,
    threshold: float,
    out_dir: Path,
    cfg: Config,
) -> Path:
    """Write the confusion matrix at one operating point.

    Parameters
    ----------
    model : estimator
        Fitted estimator exposing ``predict_proba``.
    x_matrix : pandas.DataFrame
        Design matrix.
    y : pandas.Series
        Binary target.
    threshold : float
        Decision threshold, from :func:`choose_threshold`.
    out_dir : pathlib.Path
        Directory to write into.
    cfg : Config
        Active configuration.

    Returns
    -------
    pathlib.Path
        The written figure.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    probability = model.predict_proba(x_matrix)[:, 1]
    predicted = (probability >= threshold).astype(int)
    matrix = confusion_matrix(y.to_numpy().astype(int), predicted, labels=[0, 1])

    figure, axis = _figure(cfg)
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], ["predicted not actionable", "predicted actionable"])
    axis.set_yticks([0, 1], ["not actionable", "actionable"])
    for i in range(2):
        for j in range(2):
            axis.text(
                j,
                i,
                str(int(matrix[i, j])),
                ha="center",
                va="center",
                color="black" if matrix[i, j] < matrix.max() / 2 else "white",
            )
    missed = int(matrix[1, 0])
    axis.set_title(
        f"Confusion at threshold {threshold:.3f} — {missed} actionable pair(s) missed"
    )
    _disclaim(figure, cfg)
    path = out_dir / "confusion_matrix.png"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path
