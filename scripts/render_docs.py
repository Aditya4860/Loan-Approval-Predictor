import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from loan_predictor import config
from loan_predictor.dashboard import METRIC_LABELS
from loan_predictor.fairness import (
    changed_beyond_noise,
    compact_table,
    findings,
    interpretation,
    listed,
    unawareness_conclusions,
)
from loan_predictor.train import best_strategy_per_model

TEMPLATES_DIR = config.PROJECT_ROOT / "docs"
PUBLISHED_OUTPUTS = {"README.template.md": "README.md"}
LOCAL_OUTPUTS = {"RESUME.template.md": "RESUME.md"}
OUTPUTS = PUBLISHED_OUTPUTS | LOCAL_OUTPUTS
SOURCES = {
    "metrics": config.METRICS_PATH,
    "baseline": config.BASELINE_PATH,
    "cv": config.CV_RESULTS_PATH,
    "fairness": config.FAIRNESS_METRICS_PATH,
    "shap": config.SHAP_IMPORTANCE_PATH,
    "latency": config.LATENCY_PATH,
    "tests": config.TEST_SUMMARY_PATH,
    "coverage": config.COVERAGE_PATH,
    "monitoring": config.MONITORING_PATH,
    "realdata": config.REAL_DATA_REPORT_PATH,
}
PLACEHOLDER = re.compile(r"\{\{\s*(\w+):([^|}]+?)\s*(?:\|\s*([^}]+?))?\s*\}\}")
MODEL_LABELS = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "lightgbm": "LightGBM",
}
STRATEGY_LABELS = {
    "none": "None",
    "class_weight": "Class weights",
    "random_oversampling": "Random oversampling",
    "smote": "SMOTE",
}
STRATEGY_PHRASES = {
    "none": "no imbalance handling",
    "class_weight": "class weights",
    "random_oversampling": "random oversampling",
    "smote": "SMOTE oversampling",
}
CALIBRATION_LABELS = {
    "uncalibrated": "Uncalibrated",
    "sigmoid": "Platt (sigmoid)",
    "isotonic": "Isotonic",
}
TOP_SHAP_FIELDS = 5
REAL_DATA_METRICS = ["roc_auc", "pr_auc", "ks", "recall", "precision"]
COST_METRIC = "expected_cost_per_applicant"


def strategy_spreads(cv: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Per model: best-minus-worst mean PR-AUC across strategies, and the mean fold std."""
    by_model: dict[str, list[dict[str, float]]] = {}
    for entry in cv["comparison"]:
        by_model.setdefault(entry["model"], []).append(entry["metrics"]["pr_auc"])
    return {
        model: (
            max(score["mean"] for score in scores) - min(score["mean"] for score in scores),
            sum(score["std"] for score in scores) / len(scores),
        )
        for model, scores in by_model.items()
    }


def fresh_fold_leads(cv: dict[str, Any]) -> int:
    """Reshuffles in which the selected model beat every other finalist on mean PR-AUC."""
    scores = {
        entry["model"]: entry["pr_auc_by_repeat"]
        for entry in cv["finalists_on_fresh_folds"]["models"]
    }
    selected = scores.pop(cv["winner"]["model"])
    return sum(
        score > max(rivals) for score, *rivals in zip(selected, *scores.values(), strict=True)
    )


def real_cost_change(realdata: dict[str, Any]) -> float:
    """Model minus late-payment rule, in expected cost per held-out real client."""
    test = realdata["test"]
    return test["metrics"][COST_METRIC] - test["late_payment_rule"][COST_METRIC]


def derived_values(reports: dict[str, Any]) -> dict[str, Any]:
    """Numbers and phrases computed from the reports rather than stored in them."""
    metrics = reports["metrics"]
    cost = metrics["baseline_comparison"]["expected_cost_per_applicant"]
    model_only = metrics["test"]["metrics_at_threshold_0_5"]["expected_cost_per_applicant"]
    total_reduction = cost["baseline"] - cost["final"]
    spreads = strategy_spreads(reports["cv"]).values()
    below_noise = all(spread < fold_std for spread, fold_std in spreads)
    fairness = reports["fairness"]
    experiment = fairness["unawareness_experiment"]
    gap_changes = changed_beyond_noise(experiment, "approval_rate_gap", -1) + changed_beyond_noise(
        experiment, "approval_rate_gap", 1
    )
    ceiling = metrics["noise_ceiling"]["test_split"]
    return {
        "real_cost_change": real_cost_change(reports["realdata"]),
        "fresh_fold_leads": fresh_fold_leads(reports["cv"]),
        "roc_auc_below_ceiling": ceiling["roc_auc"] - metrics["test"]["metrics"]["roc_auc"],
        "pr_auc_below_ceiling": ceiling["pr_auc"] - metrics["test"]["metrics"]["pr_auc"],
        "fairness_test_findings": listed(findings(fairness["test_audits"], True)),
        "fairness_training_findings": listed(findings(fairness["training_audits"], True)),
        "unawareness_gap_changes": listed(gap_changes),
        "cost_reduction_from_model_share": (cost["baseline"] - model_only) / total_reduction,
        "cost_reduction_from_threshold_share": (model_only - cost["final"]) / total_reduction,
        "max_strategy_spread": max(spread for spread, _ in spreads),
        "strategy_spread_comparison": "smaller than" if below_noise else "not always smaller than",
    }


def load_reports() -> dict[str, Any]:
    """Every generated report the documents may quote, plus values derived from them."""
    reports = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in SOURCES.items()}
    return {**reports, "derived": derived_values(reports)}


def lookup(data: Any, dotted_path: str) -> Any:
    """Follow a dotted path through nested dicts and lists."""
    value = data
    for key in dotted_path.strip().split("."):
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def format_value(value: Any, spec: str | None) -> str:
    """Python format spec, or a named format: pp, model, strategy, verdict or lower."""
    if spec is None:
        return str(value)
    if spec == "pp":
        return f"{value * 100:+.1f} pts"
    if spec == "model":
        return MODEL_LABELS[value]
    if spec == "lower":
        return str(value).lower()
    if spec == "strategy":
        return STRATEGY_PHRASES[value]
    if spec == "verdict":
        return "excludes zero" if value["lower"] > 0 or value["upper"] < 0 else "includes zero"
    return format(value, spec)


def mean_std(stats: dict[str, float]) -> str:
    """'mean ± std' to three decimals."""
    return f"{stats['mean']:.3f} ± {stats['std']:.3f}"


def interval(bounds: dict[str, float], spec: str = ".3f") -> str:
    """'lower to upper' in one format."""
    return f"{bounds['lower']:{spec}} to {bounds['upper']:{spec}}"


def cv_comparison_table(reports: dict[str, Any]) -> list[str]:
    """Every model and imbalance strategy, best mean PR-AUC first."""
    cv = reports["cv"]
    kept = {
        (entry["model"], entry["imbalance_strategy"]) for entry in cv["best_strategy_per_model"]
    }
    rows = sorted(cv["comparison"], key=lambda entry: -entry["metrics"]["pr_auc"]["mean"])
    lines = [
        "| Model | Imbalance handling | PR-AUC | ROC-AUC | Brier | Recall at 0.5 "
        "| Best for model |",
        "|---|---|---:|---:|---:|---:|:---:|",
    ]
    for entry in rows:
        scores = entry["metrics"]
        mark = "✓" if (entry["model"], entry["imbalance_strategy"]) in kept else ""
        lines.append(
            f"| {MODEL_LABELS[entry['model']]} | {STRATEGY_LABELS[entry['imbalance_strategy']]} "
            f"| {mean_std(scores['pr_auc'])} | {mean_std(scores['roc_auc'])} "
            f"| {mean_std(scores['brier'])} | {mean_std(scores['recall'])} | {mark} |"
        )
    return lines


def tuning_table(reports: dict[str, Any]) -> list[str]:
    """Default versus tuned CV PR-AUC for each tuned family."""
    lines = [
        "| Model | Imbalance handling | Optuna trials | PR-AUC, default parameters "
        "| PR-AUC, best trial | Tuned parameters kept |",
        "|---|---|---:|---:|---:|:---:|",
    ]
    for entry in reports["cv"]["tuning"]:
        lines.append(
            f"| {MODEL_LABELS[entry['model']]} | {STRATEGY_LABELS[entry['imbalance_strategy']]} "
            f"| {entry['n_trials']} | {entry['default_params_score']:.3f} "
            f"| {entry['best_trial_score']:.3f} | {'yes' if entry['kept_tuned_params'] else 'no'} |"
        )
    return lines


def fresh_folds_table(reports: dict[str, Any]) -> list[str]:
    """Tuned finalists re-scored on reshuffled training folds."""
    lines = ["| Model | PR-AUC | ROC-AUC | KS |", "|---|---:|---:|---:|"]
    for entry in reports["cv"]["finalists_on_fresh_folds"]["models"]:
        scores = entry["metrics"]
        lines.append(
            f"| {MODEL_LABELS[entry['model']]} | {mean_std(scores['pr_auc'])} "
            f"| {mean_std(scores['roc_auc'])} | {mean_std(scores['ks'])} |"
        )
    return lines


def calibration_table(reports: dict[str, Any]) -> list[str]:
    """Out-of-fold Brier score and log loss for each calibration option."""
    calibration = reports["cv"]["calibration"]
    lines = ["| Calibration | Brier score | Log loss | Chosen |", "|---|---:|---:|:---:|"]
    for method, scores in calibration["scores"].items():
        chosen = "✓" if method == calibration["chosen_method"] else ""
        lines.append(
            f"| {CALIBRATION_LABELS[method]} | {scores['brier']:.4f} "
            f"| {scores['log_loss']:.3f} | {chosen} |"
        )
    return lines


def held_out_metrics_table(reports: dict[str, Any]) -> list[str]:
    """Held-out test metrics at the cost-based threshold, with bootstrap intervals."""
    test = reports["metrics"]["test"]
    lines = ["| Metric | Test value | 95% CI |", "|---|---:|---:|"]
    for metric, label in METRIC_LABELS.items():
        lines.append(
            f"| {label} | {test['metrics'][metric]:.3f} | {interval(test['ci95'][metric])} |"
        )
    return lines


def baseline_comparison_table(reports: dict[str, Any]) -> list[str]:
    """Original versus new model on the same test applicants, with paired intervals."""
    comparison = reports["metrics"]["baseline_comparison"]
    threshold = reports["metrics"]["model"]["threshold"]
    lines = [
        f"| Metric | Original model (threshold 0.5) | New model (threshold {threshold:.2f}) "
        "| Change | 95% CI of change |",
        "|---|---:|---:|---:|---:|",
    ]
    for metric, label in METRIC_LABELS.items():
        row = comparison[metric]
        lines.append(
            f"| {label} | {row['baseline']:.3f} | {row['final']:.3f} | {row['change']:+.3f} "
            f"| {interval(row['change_ci95'], '+.3f')} |"
        )
    return lines


def real_data_models_table(reports: dict[str, Any]) -> list[str]:
    """Each model family's best imbalance strategy on the real training clients."""
    lines = [
        "| Model | Imbalance handling | PR-AUC | ROC-AUC | KS |",
        "|---|---|---:|---:|---:|",
    ]
    for entry in best_strategy_per_model(reports["realdata"]["comparison"]):
        scores = entry["metrics"]
        lines.append(
            f"| {MODEL_LABELS[entry['model']]} | {STRATEGY_LABELS[entry['imbalance_strategy']]} "
            f"| {mean_std(scores['pr_auc'])} | {mean_std(scores['roc_auc'])} "
            f"| {mean_std(scores['ks'])} |"
        )
    return lines


def real_data_test_table(reports: dict[str, Any]) -> list[str]:
    """Held-out real clients: the model against rejecting anyone behind on the last payment."""
    test = reports["realdata"]["test"]
    lines = [
        "| Metric | Model | 95% CI | Late-payment rule |",
        "|---|---:|---:|---:|",
    ]
    for metric in [*REAL_DATA_METRICS, "approval_rate", COST_METRIC]:
        lines.append(
            f"| {METRIC_LABELS[metric]} | {test['metrics'][metric]:.3f} "
            f"| {interval(test['ci95'][metric])} | {test['late_payment_rule'][metric]:.3f} |"
        )
    return lines


def shap_table(reports: dict[str, Any]) -> list[str]:
    """The fields with the largest mean absolute SHAP contribution."""
    lines = ["| Field | Mean absolute SHAP (log-odds) |", "|---|---:|"]
    for field, value in list(reports["shap"].items())[:TOP_SHAP_FIELDS]:
        lines.append(f"| {field} | {value:.3f} |")
    return lines


TABLES: dict[str, Callable[[dict[str, Any]], list[str]]] = {
    "cv_comparison": cv_comparison_table,
    "tuning": tuning_table,
    "fresh_folds": fresh_folds_table,
    "calibration": calibration_table,
    "test_metrics": held_out_metrics_table,
    "baseline_comparison": baseline_comparison_table,
    "realdata_models": real_data_models_table,
    "realdata_test": real_data_test_table,
    "shap_top": shap_table,
    "fairness_test": lambda reports: compact_table(reports["fairness"]["test_audits"]),
    "fairness_training": lambda reports: compact_table(reports["fairness"]["training_audits"]),
    "fairness_interpretation": lambda reports: interpretation(
        reports["fairness"]["test_audits"], reports["fairness"]["training_audits"]
    ),
    "fairness_unawareness": lambda reports: unawareness_conclusions(
        reports["fairness"]["unawareness_experiment"], reports["fairness"]["proxy_roc_auc"]
    ),
}


def render(template: str, reports: dict[str, Any]) -> str:
    """Replace every placeholder with a value or table from the reports."""

    def replace(match: re.Match[str]) -> str:
        source, path, spec = match.group(1), match.group(2), match.group(3)
        if source == "table":
            return "\n".join(TABLES[path.strip()](reports))
        return format_value(lookup(reports[source], path), spec)

    return PLACEHOLDER.sub(replace, template)


def render_all(templates_dir: Path = TEMPLATES_DIR) -> dict[str, str]:
    """Rendered text for every document, keyed by output file name."""
    reports = load_reports()
    return {
        output: render((templates_dir / template).read_text(encoding="utf-8"), reports)
        for template, output in OUTPUTS.items()
    }


def main() -> None:
    """Write the committed README.md and the local, untracked RESUME.md from the reports."""
    for output, text in render_all().items():
        (config.PROJECT_ROOT / output).write_text(text, encoding="utf-8", newline="\n")
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
