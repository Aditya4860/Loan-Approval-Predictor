import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    count,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from loan_predictor import config
from loan_predictor.data import load_training_frame, split_features_target
from loan_predictor.estimators import build_model_pipeline
from loan_predictor.evaluate import load_bundle
from loan_predictor.features import build_preprocessor
from loan_predictor.metrics import decisions_at_threshold, expected_cost_per_applicant
from loan_predictor.plots import plot_group_approval_rates
from loan_predictor.synthetic import RULE_WEIGHTS
from loan_predictor.train import (
    COMPARISON_THRESHOLD,
    calibrated_model,
    make_partition_cv,
    out_of_fold_risk,
)

SMALL_GROUP = 30
SIGNIFICANCE_LEVEL = config.FAIRNESS_ALPHA
WEAK_PROXY_AUC = 0.6
FLOAT_TOLERANCE = 1e-12
LABEL_RULE_ATTRIBUTES = [config.EDUCATION, config.EMPLOYMENT_STATUS, config.PROPERTY_AREA]
FIGURE_NAME = "fairness_approval_rates.png"
GAP_METRICS = {
    "approval_rate": ("approval-rate gap (demographic parity difference)", None),
    "true_positive_rate": ("TPR gap (equal opportunity difference)", 0),
    "false_positive_rate": ("FPR gap", 1),
}
SHORT_NAMES = {
    "approval_rate": "approval rate",
    "true_positive_rate": "TPR",
    "false_positive_rate": "FPR",
}
CHANGE_METRICS = ["approval_rate_gap", "pr_auc", "expected_cost_per_applicant"]


def label_approval_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of applicants that were historically approved (the label base rate)."""
    return float(np.mean(y_true))


def group_metrics(predictions: pd.DataFrame, attribute: str) -> MetricFrame:
    """Approval rate, TPR and FPR per group, framed so that 'positive' means approved."""
    good_applicant = 1 - predictions["is_high_risk"].to_numpy()
    approved = 1 - predictions["rejected"].to_numpy()
    return MetricFrame(
        metrics={
            "applicants": count,
            "historical_approval_rate": label_approval_rate,
            "approval_rate": selection_rate,
            "true_positive_rate": true_positive_rate,
            "false_positive_rate": false_positive_rate,
        },
        y_true=good_applicant,
        y_pred=approved,
        sensitive_features=predictions[attribute],
    )


def approval_gap(approved: np.ndarray, groups: np.ndarray) -> float:
    """Largest difference in approval rate between any two groups present."""
    _, codes = np.unique(groups, return_inverse=True)
    rates = np.bincount(codes, weights=approved) / np.bincount(codes)
    return float(rates.max() - rates.min())


def percentile_interval(values: list[float]) -> dict[str, float]:
    """Central interval at the configured confidence level."""
    tail = (1.0 - config.CONFIDENCE_LEVEL) / 2.0 * 100.0
    return {
        "lower": float(np.percentile(values, tail)),
        "upper": float(np.percentile(values, 100.0 - tail)),
    }


def bootstrap_interval(
    statistic: Callable[[np.ndarray], float],
    n_rows: int,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    seed: int = config.RANDOM_SEED,
) -> dict[str, float]:
    """Percentile bootstrap interval of a statistic of resampled row positions."""
    rng = np.random.default_rng(seed)
    values = [statistic(rng.integers(0, n_rows, size=n_rows)) for _ in range(n_resamples)]
    return percentile_interval(values)


def permutation_p_value(
    approved: np.ndarray,
    groups: np.ndarray,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    seed: int = config.RANDOM_SEED,
) -> float:
    """Chance of a gap at least this wide if approval were independent of the group."""
    rng = np.random.default_rng(seed)
    observed = approval_gap(approved, groups)
    shuffled = np.array(
        [approval_gap(approved, rng.permutation(groups)) for _ in range(n_resamples)]
    )
    exceeding = int(np.sum(shuffled >= observed - FLOAT_TOLERANCE))
    return (1 + exceeding) / (1 + n_resamples)


def holm_adjusted(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, controlling the family-wise error rate."""
    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    for rank, index in enumerate(np.argsort(p_values, kind="stable")):
        running_max = max(running_max, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running_max
    return adjusted


def gap_statistics(approved: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    """Interval and permutation p-value for the approval gap within a set of applicants."""
    return {
        "ci95": bootstrap_interval(
            lambda rows: approval_gap(approved[rows], groups[rows]), len(approved)
        ),
        "p_value": permutation_p_value(approved, groups),
    }


def audit_attribute(predictions: pd.DataFrame, attribute: str) -> dict[str, Any]:
    """Per-group rates and gaps with uncertainty for one attribute."""
    frame = group_metrics(predictions, attribute)
    differences = frame.difference(method="between_groups")
    approved = 1 - predictions["rejected"].to_numpy()
    groups = predictions[attribute].astype(str).to_numpy()
    outcome = predictions["is_high_risk"].to_numpy()
    risk = predictions["risk_probability"].to_numpy()
    gaps = {}
    for metric, (_, outcome_value) in GAP_METRICS.items():
        rows = np.full(len(outcome), True) if outcome_value is None else outcome == outcome_value
        gaps[metric] = {
            "gap": float(differences[metric]),
            **gap_statistics(approved[rows], groups[rows]),
        }
    risky_per_group = predictions.groupby(attribute)["is_high_risk"].sum()
    return {
        "by_group": {
            str(group): {name: float(value) for name, value in row.items()}
            for group, row in frame.by_group.iterrows()
        },
        "gaps": gaps,
        "historical_approval_rate_gap": float(differences["historical_approval_rate"]),
        "approval_rate_gap_at_0_5": approval_gap(
            1 - decisions_at_threshold(risk, COMPARISON_THRESHOLD), groups
        ),
        "small_groups_for_fpr": [
            str(group) for group, risky in risky_per_group.items() if risky < SMALL_GROUP
        ],
    }


def audit_all(predictions: pd.DataFrame) -> dict[str, Any]:
    """Audit every sensitive attribute and Holm-adjust all gap p-values together."""
    audits = {
        attribute: audit_attribute(predictions, attribute)
        for attribute in config.SENSITIVE_ATTRIBUTES
    }
    keys = [(attribute, metric) for attribute in audits for metric in GAP_METRICS]
    raw = [audits[attribute]["gaps"][metric]["p_value"] for attribute, metric in keys]
    for (attribute, metric), adjusted in zip(keys, holm_adjusted(raw), strict=True):
        audits[attribute]["gaps"][metric]["p_value_holm"] = adjusted
    return audits


def decision_frame(
    features: pd.DataFrame, target: pd.Series, risk: np.ndarray, threshold: float
) -> pd.DataFrame:
    """Sensitive attributes, outcome, risk and decision per applicant, as the audit expects."""
    frame = features[config.SENSITIVE_ATTRIBUTES].reset_index(drop=True)
    return frame.assign(
        is_high_risk=np.asarray(target),
        risk_probability=risk,
        rejected=decisions_at_threshold(risk, threshold),
    )


def blinded(features: pd.DataFrame, attribute: str) -> pd.DataFrame:
    """Replace an attribute with a single constant so a model cannot use it."""
    return features.assign(**{attribute: config.CATEGORY_LEVELS[attribute][0]})


def proxy_strength(features: pd.DataFrame, attribute: str) -> float:
    """Cross-validated ROC-AUC of predicting an attribute from the other inputs; 0.5 = none."""
    classifier = LGBMClassifier(
        n_estimators=200, learning_rate=0.05, random_state=config.RANDOM_SEED, verbose=-1
    )
    model = Pipeline([*build_preprocessor().steps, ("model", classifier)])
    target = features[attribute].astype(str)
    probabilities = cross_val_predict(
        model, blinded(features, attribute), target, cv=make_partition_cv(), method="predict_proba"
    )
    if probabilities.shape[1] == 2:
        return float(roc_auc_score(target, probabilities[:, 1]))
    return float(roc_auc_score(target, probabilities, multi_class="ovr"))


def variant_summary(
    target: np.ndarray, risk: np.ndarray, groups: np.ndarray, threshold: float
) -> dict[str, float]:
    """Approval gap, PR-AUC and cost for one set of out-of-fold predictions."""
    rejected = decisions_at_threshold(risk, threshold)
    return {
        "approval_rate_gap": approval_gap(1 - rejected, groups),
        "pr_auc": float(average_precision_score(target, risk)),
        "expected_cost_per_applicant": expected_cost_per_applicant(target, rejected),
    }


def paired_changes(
    target: np.ndarray,
    reference_risk: np.ndarray,
    blind_risk: np.ndarray,
    groups: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, float]]:
    """Intervals for without-minus-with changes, resampling the same applicants for both."""

    def change(rows: np.ndarray) -> dict[str, float]:
        blind = variant_summary(target[rows], blind_risk[rows], groups[rows], threshold)
        reference = variant_summary(target[rows], reference_risk[rows], groups[rows], threshold)
        return {name: blind[name] - reference[name] for name in CHANGE_METRICS}

    rng = np.random.default_rng(config.RANDOM_SEED)
    samples = [
        change(rng.integers(0, len(target), size=len(target)))
        for _ in range(config.BOOTSTRAP_RESAMPLES)
    ]
    return {
        name: percentile_interval([sample[name] for sample in samples]) for name in CHANGE_METRICS
    }


def unawareness_experiment(
    model: BaseEstimator,
    features: pd.DataFrame,
    target: pd.Series,
    reference_risk: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Retrain without each label-rule attribute (out of fold) and compare with the full model."""
    outcome = np.asarray(target)
    results = {}
    for attribute in LABEL_RULE_ATTRIBUTES:
        blind_risk = out_of_fold_risk(model, blinded(features, attribute), target)
        groups = features[attribute].astype(str).to_numpy()
        results[attribute] = {
            "with_attribute": variant_summary(outcome, reference_risk, groups, threshold),
            "without_attribute": variant_summary(outcome, blind_risk, groups, threshold),
            "change_ci95": paired_changes(outcome, reference_risk, blind_risk, groups, threshold),
        }
    return results


def percent(value: float) -> str:
    """Format a share as a percentage with one decimal."""
    return f"{value * 100:.1f}%"


def listed(names: list[str]) -> str:
    """Comma-separated names, or 'none'."""
    return ", ".join(names) if names else "none"


def group_table(audit: dict[str, Any]) -> list[str]:
    """Markdown table of per-group metrics for one attribute."""
    lines = [
        "| Group | Applicants | Historical approval | Model approval | TPR (good approved) "
        "| FPR (risky approved) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group, row in audit["by_group"].items():
        lines.append(
            f"| {group} | {row['applicants']:.0f} | {percent(row['historical_approval_rate'])} "
            f"| {percent(row['approval_rate'])} | {percent(row['true_positive_rate'])} "
            f"| {percent(row['false_positive_rate'])} |"
        )
    return lines


def gap_phrase(label: str, stats: dict[str, Any]) -> str:
    """One gap with its interval, raw p-value and Holm-adjusted p-value."""
    interval = stats["ci95"]
    return (
        f"{label} {percent(stats['gap'])} (95% CI {percent(interval['lower'])} to "
        f"{percent(interval['upper'])}; p = {stats['p_value']:.3f}, Holm-adjusted "
        f"{stats['p_value_holm']:.3f})"
    )


def attribute_summary(audit: dict[str, Any]) -> list[str]:
    """Bullet list of the gaps for one attribute."""
    lines = [
        f"- {gap_phrase(label[0].upper() + label[1:], audit['gaps'][metric])}"
        for metric, (label, _) in GAP_METRICS.items()
    ]
    lines.append(
        f"- Historical approval gap {percent(audit['historical_approval_rate_gap'])}; the model's "
        f"approval gap at a 0.5 threshold would be {percent(audit['approval_rate_gap_at_0_5'])}."
    )
    if audit["small_groups_for_fpr"]:
        small = ", ".join(audit["small_groups_for_fpr"])
        lines.append(f"- Fewer than {SMALL_GROUP} risky applicants in: {small}; FPR is noisy.")
    return lines


def holm_cell(stats: dict[str, Any]) -> str:
    """Gap and Holm-adjusted p-value for a compact table cell."""
    return f"{percent(stats['gap'])} (p {stats['p_value_holm']:.3f})"


def compact_table(audits: dict[str, Any]) -> list[str]:
    """One row per attribute: historical gap, then model gaps with Holm-adjusted p-values."""
    lines = [
        "| Attribute | Historical approval gap | Approval gap | TPR gap | FPR gap |",
        "|---|---:|---:|---:|---:|",
    ]
    for attribute, audit in audits.items():
        gaps = audit["gaps"]
        lines.append(
            f"| {attribute} | {percent(audit['historical_approval_rate_gap'])} "
            f"| {holm_cell(gaps['approval_rate'])} | {holm_cell(gaps['true_positive_rate'])} "
            f"| {holm_cell(gaps['false_positive_rate'])} |"
        )
    return lines


def findings(audits: dict[str, Any], adjusted: bool) -> list[str]:
    """Gaps below the significance level, by Holm-adjusted or raw p-value."""
    key = "p_value_holm" if adjusted else "p_value"
    return [
        f"{attribute} {SHORT_NAMES[metric]}"
        for attribute, audit in audits.items()
        for metric, stats in audit["gaps"].items()
        if stats[key] < SIGNIFICANCE_LEVEL
    ]


def equal_rates_unequal_opportunity(audits: dict[str, Any]) -> list[str]:
    """Attributes with no detectable approval gap but a detectable TPR gap."""
    return [
        attribute
        for attribute, audit in audits.items()
        if audit["gaps"]["approval_rate"]["p_value_holm"] >= SIGNIFICANCE_LEVEL
        and audit["gaps"]["true_positive_rate"]["p_value_holm"] < SIGNIFICANCE_LEVEL
    ]


def interpretation(test_audits: dict[str, Any], training_audits: dict[str, Any]) -> list[str]:
    """Findings stated only as far as the numbers support them."""
    widest = max(test_audits, key=lambda name: test_audits[name]["gaps"]["approval_rate"]["gap"])
    tests_per_sample = len(test_audits) * len(GAP_METRICS)
    nominal_only = [
        name for name in findings(test_audits, False) if name not in findings(test_audits, True)
    ]
    lines = [
        f"- Test set: the widest approval-rate gap is for **{widest}** "
        f"({percent(test_audits[widest]['gaps']['approval_rate']['gap'])}).",
        f"- Test set, gaps distinguishable from chance after Holm correction across "
        f"{tests_per_sample} tests: {listed(findings(test_audits, True))}. Below p = "
        f"{SIGNIFICANCE_LEVEL} before correction only: {listed(nominal_only)}.",
        "- Training split, out of fold (about four times the test sample): gaps "
        f"distinguishable after correction: {listed(findings(training_audits, True))}.",
        f"- The labelling rule adds {RULE_WEIGHTS['graduate']} for graduates, "
        f"{RULE_WEIGHTS['salaried']} for salaried applicants and {RULE_WEIGHTS['semiurban']} for "
        f"semi-urban property, against {RULE_WEIGHTS['credit_good']} for a good credit history "
        f"and {RULE_WEIGHTS['unaffordable']} for an unaffordable loan, with noise of standard "
        "deviation 1 (`DECISIONS.md`, D1). Marital status and dependents are not in the rule.",
    ]
    contrast = equal_rates_unequal_opportunity(training_audits)
    if contrast:
        extremes = "; ".join(
            tpr_extremes(attribute, training_audits[attribute]) for attribute in contrast
        )
        lines.append(
            "- Training split, no detectable approval-rate gap but a detectable TPR gap for: "
            f"{extremes}. Groups with different base rates can be approved at the same rate "
            "while good applicants in one group are approved more often than in another; "
            "demographic parity and equal opportunity cannot both hold here."
        )
    return lines


def tpr_extremes(attribute: str, audit: dict[str, Any]) -> str:
    """The groups with the highest and lowest TPR for one attribute."""
    rates = {group: row["true_positive_rate"] for group, row in audit["by_group"].items()}
    highest, lowest = max(rates, key=rates.get), min(rates, key=rates.get)
    return (
        f"{attribute} (good applicants approved: {percent(rates[highest])} for {highest}, "
        f"{percent(rates[lowest])} for {lowest})"
    )


def change_phrase(result: dict[str, Any], metric: str, as_percent: bool) -> str:
    """'before → after (CI lower to upper)' for one unawareness metric."""
    before = result["with_attribute"][metric]
    after = result["without_attribute"][metric]
    interval = result["change_ci95"][metric]
    if as_percent:
        return (
            f"{percent(before)} → {percent(after)} (change 95% CI "
            f"{percent(interval['lower'])} to {percent(interval['upper'])})"
        )
    return (
        f"{before:.3f} → {after:.3f} (change 95% CI {interval['lower']:+.3f} to "
        f"{interval['upper']:+.3f})"
    )


def changed_beyond_noise(experiment: dict[str, Any], metric: str, direction: int) -> list[str]:
    """Attributes whose change interval lies entirely above (1) or below (-1) zero."""
    bound = "lower" if direction > 0 else "upper"
    return [
        attribute
        for attribute, result in experiment.items()
        if direction * result["change_ci95"][metric][bound] > 0
    ]


def unawareness_conclusions(experiment: dict[str, Any], proxies: dict[str, float]) -> list[str]:
    """What the unawareness experiment supports, with every list computed from intervals."""
    strongest_proxy = max(proxies[name] for name in experiment)
    lines = [
        "Changes whose 95% interval excludes zero: approval gap narrowed for "
        f"{listed(changed_beyond_noise(experiment, 'approval_rate_gap', -1))} and widened for "
        f"{listed(changed_beyond_noise(experiment, 'approval_rate_gap', 1))}; PR-AUC fell for "
        f"{listed(changed_beyond_noise(experiment, 'pr_auc', -1))}; expected cost rose for "
        f"{listed(changed_beyond_noise(experiment, 'expected_cost_per_applicant', 1))} and fell "
        f"for {listed(changed_beyond_noise(experiment, 'expected_cost_per_applicant', -1))}. "
        "Every other change is within noise.",
        "",
    ]
    if strongest_proxy < WEAK_PROXY_AUC:
        lines.append(
            f"The other inputs barely predict these attributes (proxy ROC-AUC at most "
            f"{strongest_proxy:.3f}, where 0.5 is chance), because the generator draws them "
            "independently. Removing a column therefore removes its information completely "
            "here. In real lending data, location, income and education are correlated, so a "
            "model can rebuild much of a removed attribute from proxies; the experiment would "
            "have to be repeated on real data before unawareness could be relied on."
        )
    else:
        lines.append(
            f"The other inputs predict at least one of these attributes well (proxy ROC-AUC up "
            f"to {strongest_proxy:.3f}), so removing a column does not remove its information."
        )
    lines += [
        "",
        "The deployed model keeps every attribute. Whether to drop one is a policy decision "
        "for the lender; this experiment is the evidence for that decision.",
    ]
    return lines


def unawareness_lines(experiment: dict[str, Any], proxies: dict[str, float]) -> list[str]:
    """Per-attribute results of removing the attribute, then the conclusions."""
    lines = [
        f"- **{attribute}**: approval gap {change_phrase(result, 'approval_rate_gap', True)}; "
        f"PR-AUC {change_phrase(result, 'pr_auc', False)}; cost per applicant "
        f"{change_phrase(result, 'expected_cost_per_applicant', False)}; proxy ROC-AUC "
        f"{proxies[attribute]:.3f}."
        for attribute, result in experiment.items()
    ]
    return [*lines, "", *unawareness_conclusions(experiment, proxies)]


def setup_lines(test_audits: dict[str, Any], training_rows: int, threshold: float) -> list[str]:
    """How the audit was run."""
    test_rows = sum(
        row["applicants"] for row in next(iter(test_audits.values()))["by_group"].values()
    )
    return [
        f"- Held-out test set: {test_rows:.0f} applicants, decisions at the cost-based threshold "
        f"(reject when predicted risk is at least {threshold:.2f}). A second audit uses "
        f"out-of-fold predictions for the {training_rows:,} training applicants: more power, "
        "and the threshold was chosen on these predictions but never on group differences.",
        "- Framing: *positive* means **approved**. Approval rate = share approved; "
        "TPR = share of good applicants (historically approved) that the model approves; "
        "FPR = share of risky applicants (historically rejected) that the model approves.",
        "- Attributes audited: " + ", ".join(test_audits) + ". The data has no gender, age, "
        "religion or caste column, so those cannot be audited directly; the attributes above are "
        "either protected in some jurisdictions (marital status, family size) or plausible "
        "proxies for socio-economic status and geography (education, employment type, property "
        "area).",
        "- Gap = highest minus lowest group rate, with a 95% interval from 1,000 bootstrap "
        "resamples. A max-minus-min gap is above zero even when groups are treated identically, "
        "so a permutation test (1,000 shuffles of group labels) asks whether a gap is larger "
        "than chance, and Holm's method corrects for testing many gaps at once.",
    ]


def render_report(results: dict[str, Any]) -> str:
    """The fairness report in Markdown, every number taken from the audit results."""
    test_audits, training_audits = results["test_audits"], results["training_audits"]
    lines = [
        "# Fairness audit",
        "",
        "Generated by `python -m loan_predictor.fairness`; do not edit by hand.",
        "",
        "## Setup",
        "",
        *setup_lines(test_audits, results["training_rows"], results["threshold"]),
        "",
        f"![Approval rate by group](figures/{FIGURE_NAME})",
        "",
        "## Results by attribute (test set)",
        "",
    ]
    for attribute, audit in test_audits.items():
        lines += [f"### {attribute}", "", *group_table(audit), "", *attribute_summary(audit), ""]
    lines += [
        "## Check on the training split (out of fold)",
        "",
        "Gaps with Holm-adjusted p-values in parentheses.",
        "",
        *compact_table(training_audits),
        "",
        "## Interpretation",
        "",
        *interpretation(test_audits, training_audits),
        "",
        "## Does removing the attribute help? (fairness through unawareness, tested)",
        "",
        "Each attribute in the labelling rule was replaced by a constant and the final model "
        "configuration retrained. Numbers are out of fold on the training split, so the test set "
        "is not reused; changes are without minus with, with paired bootstrap intervals. Proxy "
        "ROC-AUC is how well a LightGBM model predicts the attribute from every other input.",
        "",
        *unawareness_lines(results["unawareness_experiment"], results["proxy_roc_auc"]),
        "",
        "## Limits",
        "",
        "- This audit describes this synthetic dataset, not any real population.",
        "- Historical approval is a proxy for creditworthiness; equal TPR against biased labels "
        "can still be unfair.",
        "- Demographic parity, equal opportunity and calibration within groups cannot all hold "
        "at once when base rates differ, so choosing a criterion is a policy decision, not a "
        "technical one.",
        "- A gap that is not detectable is not evidence of fairness: with 1,000 test applicants, "
        "gaps of a few percentage points cannot be told apart from noise.",
        "- No mitigation was applied to the deployed model. Nothing in this report claims that "
        "the model is fair.",
        "",
    ]
    return "\n".join(lines)


def approval_rates_for_plot(audits: dict[str, Any]) -> dict[str, dict[str, dict[str, float]]]:
    """Historical and model approval rate per group, per attribute."""
    return {
        attribute: {
            group: {"historical": row["historical_approval_rate"], "model": row["approval_rate"]}
            for group, row in audit["by_group"].items()
        }
        for attribute, audit in audits.items()
    }


def run_audit(
    test_predictions: pd.DataFrame,
    bundle: dict[str, Any],
    train_frame: pd.DataFrame,
    reports_dir: Path = config.REPORTS_DIR,
) -> dict[str, Any]:
    """Audit test and out-of-fold training decisions, test unawareness, and write the report."""
    features, target = split_features_target(train_frame)
    threshold = bundle["threshold"]
    pipeline = build_model_pipeline(
        bundle["model_name"], bundle["imbalance_strategy"], bundle["params"]
    )
    model = calibrated_model(pipeline, bundle["calibration_method"])
    reference_risk = out_of_fold_risk(model, features, target)
    results = {
        "threshold": threshold,
        "training_rows": len(features),
        "test_audits": audit_all(test_predictions),
        "training_audits": audit_all(decision_frame(features, target, reference_risk, threshold)),
        "proxy_roc_auc": {
            attribute: proxy_strength(features, attribute)
            for attribute in config.SENSITIVE_ATTRIBUTES
        },
        "unawareness_experiment": unawareness_experiment(
            model, features, target, reference_risk, threshold
        ),
    }
    figure_path = reports_dir / config.FIGURES_DIR.name / FIGURE_NAME
    plot_group_approval_rates(approval_rates_for_plot(results["test_audits"]), figure_path)
    (reports_dir / config.FAIRNESS_METRICS_PATH.name).write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (reports_dir / config.FAIRNESS_REPORT_PATH.name).write_text(
        render_report(results), encoding="utf-8"
    )
    return results


def main() -> None:
    """Run the fairness audit on the saved test predictions."""
    predictions = pd.read_csv(config.TEST_PREDICTIONS_PATH, dtype={config.DEPENDENTS: "str"})
    results = run_audit(predictions, load_bundle(), load_training_frame())
    print(f"Gaps beyond chance (test): {listed(findings(results['test_audits'], True))}")
    print(f"Gaps beyond chance (training): {listed(findings(results['training_audits'], True))}")


if __name__ == "__main__":
    main()
