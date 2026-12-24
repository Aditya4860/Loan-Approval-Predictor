import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from loan_predictor import config
from loan_predictor.metrics import decisions_at_threshold, expected_cost_per_applicant

METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC (high-risk class)",
    "ks": "KS statistic",
    "brier": "Brier score (lower is better)",
    "recall": "Recall: risky applicants rejected",
    "precision": "Precision: rejections that were risky",
    "f1": "F1",
    "accuracy": "Accuracy",
    "expected_cost_per_applicant": "Expected cost per applicant (lower is better)",
    "approval_rate": "Approval rate",
}
GAP_LABELS = {
    "approval_rate": "Approval rate",
    "true_positive_rate": "Creditworthy applicants approved",
    "false_positive_rate": "Risky applicants approved",
}
TRADEOFF_THRESHOLDS = np.round(np.arange(0.02, 0.99, 0.01), 2)


def load_report(path: Path) -> dict[str, Any] | None:
    """A JSON report, or None when it has not been generated."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def held_out_metric_rows(metrics: dict[str, Any]) -> pd.DataFrame:
    """Held-out metrics with 95% bootstrap intervals, in reading order."""
    test = metrics["test"]
    return pd.DataFrame(
        [
            {
                "metric": label,
                "value": test["metrics"][key],
                "ci_lower": test["ci95"][key]["lower"],
                "ci_upper": test["ci95"][key]["upper"],
            }
            for key, label in METRIC_LABELS.items()
            if key in test["metrics"] and key in test["ci95"]
        ]
    )


def baseline_comparison_table(metrics: dict[str, Any]) -> pd.DataFrame:
    """Original model against the final one on the same test applicants."""
    return pd.DataFrame(
        [
            {
                "metric": METRIC_LABELS.get(key, key),
                "original": values["baseline"],
                "final": values["final"],
                "change": values["change"],
                "change_ci_lower": values["change_ci95"]["lower"],
                "change_ci_upper": values["change_ci95"]["upper"],
            }
            for key, values in metrics["baseline_comparison"].items()
        ]
    )


def cost_tradeoff(
    is_high_risk: np.ndarray,
    risk: np.ndarray,
    cost_false_approval: float,
    cost_false_rejection: float,
    thresholds: np.ndarray = TRADEOFF_THRESHOLDS,
) -> pd.DataFrame:
    """Expected cost, approval rate and share of risky applicants caught at each threshold."""
    rows = []
    risky = np.asarray(is_high_risk) == 1
    for threshold in thresholds:
        rejected = decisions_at_threshold(risk, threshold)
        rows.append(
            {
                "threshold": float(threshold),
                "expected_cost": expected_cost_per_applicant(
                    is_high_risk, rejected, cost_false_approval, cost_false_rejection
                ),
                "approval_rate": float(1.0 - rejected.mean()),
                "risky_rejected": float(rejected[risky].mean()) if risky.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def cheapest_threshold(tradeoff: pd.DataFrame) -> pd.Series:
    """The row of a trade-off table with the lowest expected cost."""
    return tradeoff.loc[tradeoff["expected_cost"].idxmin()]


def group_rates_table(fairness: dict[str, Any], audit: str = "test_audits") -> pd.DataFrame:
    """Per-group approval and error rates for every audited attribute."""
    return pd.DataFrame(
        [
            {
                "attribute": attribute.replace("_", " "),
                "group": group.replace("_", " "),
                "applicants": int(values["applicants"]),
                "approval_rate": values["approval_rate"],
                "historical_approval_rate": values["historical_approval_rate"],
                "creditworthy_approved": values["true_positive_rate"],
                "risky_approved": values["false_positive_rate"],
            }
            for attribute, result in fairness[audit].items()
            for group, values in result["by_group"].items()
        ]
    )


def gap_table(fairness: dict[str, Any], audit: str = "test_audits") -> pd.DataFrame:
    """Largest gap between groups per attribute and rate, with its interval and Holm p-value."""
    rows = [
        {
            "attribute": attribute.replace("_", " "),
            "rate": GAP_LABELS.get(metric, metric),
            "gap": values["gap"],
            "ci_lower": values["ci95"]["lower"],
            "ci_upper": values["ci95"]["upper"],
            "p_value_holm": values["p_value_holm"],
            "significant": values["p_value_holm"] < config.FAIRNESS_ALPHA,
        }
        for attribute, result in fairness[audit].items()
        for metric, values in result["gaps"].items()
    ]
    return pd.DataFrame(rows).sort_values("p_value_holm", ignore_index=True)
