import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from loan_predictor import config

METRIC_NAMES = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "ks",
    "brier",
    "expected_cost_per_applicant",
    "approval_rate",
]


def bayes_threshold(
    cost_false_approval: float = config.COST_FALSE_APPROVAL,
    cost_false_rejection: float = config.COST_FALSE_REJECTION,
) -> float:
    """Risk above which rejecting is cheaper in expectation, if probabilities are calibrated."""
    return cost_false_rejection / (cost_false_rejection + cost_false_approval)


def decisions_at_threshold(risk_scores: np.ndarray, threshold: float) -> np.ndarray:
    """Return 1 (reject) where the risk score reaches the threshold, else 0 (approve)."""
    return (np.asarray(risk_scores) >= threshold).astype(int)


def expected_cost_per_applicant(
    y_true: np.ndarray,
    rejected: np.ndarray,
    cost_false_approval: float = config.COST_FALSE_APPROVAL,
    cost_false_rejection: float = config.COST_FALSE_REJECTION,
) -> float:
    """Average misclassification cost under the configured cost matrix."""
    y_true = np.asarray(y_true)
    rejected = np.asarray(rejected)
    false_approvals = np.sum((y_true == 1) & (rejected == 0))
    false_rejections = np.sum((y_true == 0) & (rejected == 1))
    total = cost_false_approval * false_approvals + cost_false_rejection * false_rejections
    return float(total / len(y_true))


def ks_statistic(y_true: np.ndarray, risk_scores: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic: the widest gap between risky and good score distributions."""
    good_share, risky_share, _ = roc_curve(y_true, risk_scores)
    return float(np.max(risky_share - good_share))


def classification_metrics(
    y_true: np.ndarray, risk_scores: np.ndarray, rejected: np.ndarray
) -> dict[str, float]:
    """Compute threshold and ranking metrics with high risk (rejection) as the positive class."""
    y_true = np.asarray(y_true)
    risk_scores = np.asarray(risk_scores)
    rejected = np.asarray(rejected)
    return {
        "accuracy": float(accuracy_score(y_true, rejected)),
        "precision": float(precision_score(y_true, rejected, zero_division=0)),
        "recall": float(recall_score(y_true, rejected, zero_division=0)),
        "f1": float(f1_score(y_true, rejected, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, risk_scores)),
        "pr_auc": float(average_precision_score(y_true, risk_scores)),
        "ks": ks_statistic(y_true, risk_scores),
        "brier": float(brier_score_loss(y_true, risk_scores)),
        "expected_cost_per_applicant": expected_cost_per_applicant(y_true, rejected),
        "approval_rate": float(1.0 - rejected.mean()),
    }


def confusion_counts(y_true: np.ndarray, rejected: np.ndarray) -> dict[str, int]:
    """Name the four confusion-matrix cells in lending terms."""
    matrix = confusion_matrix(y_true, rejected, labels=[0, 1])
    return {
        "good_applicant_approved": int(matrix[0, 0]),
        "good_applicant_rejected": int(matrix[0, 1]),
        "risky_applicant_approved": int(matrix[1, 0]),
        "risky_applicant_rejected": int(matrix[1, 1]),
    }


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    risk_scores: np.ndarray,
    rejected: np.ndarray,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    confidence: float = config.CONFIDENCE_LEVEL,
    seed: int = config.RANDOM_SEED,
) -> dict[str, dict[str, float]]:
    """Percentile bootstrap intervals for every metric, resampling applicants with replacement."""
    y_true = np.asarray(y_true)
    risk_scores = np.asarray(risk_scores)
    rejected = np.asarray(rejected)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in METRIC_NAMES}
    for _ in range(n_resamples):
        rows = rng.integers(0, len(y_true), size=len(y_true))
        if y_true[rows].min() == y_true[rows].max():
            continue
        for name, value in classification_metrics(
            y_true[rows], risk_scores[rows], rejected[rows]
        ).items():
            samples[name].append(value)
    tail = (1.0 - confidence) / 2.0 * 100.0
    return {
        name: {
            "lower": float(np.percentile(values, tail)),
            "upper": float(np.percentile(values, 100.0 - tail)),
        }
        for name, values in samples.items()
    }


def paired_bootstrap_differences(
    y_true: np.ndarray,
    challenger: tuple[np.ndarray, np.ndarray],
    reference: tuple[np.ndarray, np.ndarray],
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    seed: int = config.RANDOM_SEED,
) -> dict[str, dict[str, float]]:
    """Intervals for challenger minus reference, resampling the same applicants for both."""
    y_true = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    differences: dict[str, list[float]] = {name: [] for name in METRIC_NAMES}
    for _ in range(n_resamples):
        rows = rng.integers(0, len(y_true), size=len(y_true))
        if y_true[rows].min() == y_true[rows].max():
            continue
        first = classification_metrics(y_true[rows], challenger[0][rows], challenger[1][rows])
        second = classification_metrics(y_true[rows], reference[0][rows], reference[1][rows])
        for name in METRIC_NAMES:
            differences[name].append(first[name] - second[name])
    return {
        name: {
            "lower": float(np.percentile(values, 2.5)),
            "upper": float(np.percentile(values, 97.5)),
        }
        for name, values in differences.items()
    }


def summarise_fold_scores(fold_scores: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Mean and standard deviation of each metric across cross-validation folds."""
    return {
        name: {
            "mean": float(np.mean([fold[name] for fold in fold_scores])),
            "std": float(np.std([fold[name] for fold in fold_scores])),
        }
        for name in fold_scores[0]
    }
