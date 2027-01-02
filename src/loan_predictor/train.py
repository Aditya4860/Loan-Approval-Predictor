import argparse
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict

import loan_predictor
from loan_predictor import config, tracking
from loan_predictor.data import encode_target, load_training_frame, split_features_target
from loan_predictor.drift import reference_distribution
from loan_predictor.estimators import (
    COMPLEXITY_RANK,
    DEFAULT_PARAMS,
    IMBALANCE_STRATEGIES,
    MODEL_NAMES,
    build_model_pipeline,
    suggest_params,
)
from loan_predictor.metrics import (
    bayes_threshold,
    classification_metrics,
    decisions_at_threshold,
    expected_cost_per_applicant,
    summarise_fold_scores,
)
from loan_predictor.plots import plot_calibration_curves, plot_cost_curve
from loan_predictor.ranges import training_ranges
from loan_predictor.synthetic import rule_high_risk_probability, unaffordable_flag

LOGGER = logging.getLogger("loan_predictor.train")
SELECTION_METRIC = "pr_auc"
COMPARISON_THRESHOLD = 0.5
CALIBRATION_METHODS = ["sigmoid", "isotonic"]
THRESHOLD_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)

CrossValidator = StratifiedKFold | RepeatedStratifiedKFold
PipelineBuilder = Callable[..., BaseEstimator]


def make_cv(n_rows: int, seed: int = config.RANDOM_SEED) -> CrossValidator:
    """Stratified k-fold, repeated when the dataset is small."""
    if n_rows < config.SMALL_DATASET_ROWS:
        return RepeatedStratifiedKFold(
            n_splits=config.CV_FOLDS, n_repeats=config.CV_REPEATS_FOR_SMALL_DATA, random_state=seed
        )
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=seed)


def make_partition_cv(seed: int = config.RANDOM_SEED) -> StratifiedKFold:
    """Single-pass stratified k-fold, used where every row needs exactly one prediction."""
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=seed)


def make_fresh_cv(repeats: int, seed: int = config.RANDOM_SEED) -> RepeatedStratifiedKFold:
    """Reshuffled folds from an offset seed; the plain seed would repeat the tuning folds first."""
    return RepeatedStratifiedKFold(
        n_splits=config.CV_FOLDS, n_repeats=repeats, random_state=seed + 1
    )


def cross_validate_pipeline(
    pipeline: BaseEstimator, features: pd.DataFrame, target: pd.Series, cv: CrossValidator
) -> list[dict[str, float]]:
    """Fit a fresh copy on each training fold and score it on the matching validation fold."""
    fold_scores = []
    for train_rows, valid_rows in cv.split(features, target):
        fitted = clone(pipeline).fit(features.iloc[train_rows], target.iloc[train_rows])
        risk = fitted.predict_proba(features.iloc[valid_rows])[:, 1]
        rejected = decisions_at_threshold(risk, COMPARISON_THRESHOLD)
        fold_scores.append(classification_metrics(target.iloc[valid_rows], risk, rejected))
    return fold_scores


def compare_candidates(
    features: pd.DataFrame,
    target: pd.Series,
    cv: CrossValidator,
    build_pipeline: PipelineBuilder = build_model_pipeline,
) -> list[dict[str, Any]]:
    """Cross-validate every model family under every class-imbalance strategy."""
    results = []
    for model_name in MODEL_NAMES:
        for strategy in IMBALANCE_STRATEGIES:
            pipeline = build_pipeline(model_name, strategy)
            summary = summarise_fold_scores(cross_validate_pipeline(pipeline, features, target, cv))
            tracking.log_nested_run(
                f"compare/{model_name}/{strategy}",
                {"model": model_name, "imbalance_strategy": strategy, **DEFAULT_PARAMS[model_name]},
                tracking.flatten_summary(summary, "cv"),
            )
            LOGGER.info(
                "%s/%s: PR-AUC %.4f", model_name, strategy, summary[SELECTION_METRIC]["mean"]
            )
            results.append(
                {
                    "model": model_name,
                    "imbalance_strategy": strategy,
                    "params": DEFAULT_PARAMS[model_name],
                    "metrics": summary,
                }
            )
    return results


def selection_score(result: dict[str, Any]) -> float:
    """Mean cross-validated PR-AUC of the high-risk class, the model selection criterion."""
    return result["metrics"][SELECTION_METRIC]["mean"]


def standard_error(result: dict[str, Any], n_splits: int) -> float:
    """Standard error of the mean CV selection score."""
    return result["metrics"][SELECTION_METRIC]["std"] / np.sqrt(n_splits)


def choose_winner(tuned: list[dict[str, Any]], n_splits: int) -> dict[str, Any]:
    """One-standard-error rule: the simplest model within one SE of the best mean score."""
    best = max(tuned, key=selection_score)
    floor = selection_score(best) - standard_error(best, n_splits)
    eligible = [result for result in tuned if selection_score(result) >= floor]
    return min(eligible, key=lambda result: COMPLEXITY_RANK[result["model"]])


def best_strategy_per_model(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the winning imbalance strategy for each model family, best family first."""
    winners = [
        max((r for r in results if r["model"] == model_name), key=selection_score)
        for model_name in MODEL_NAMES
    ]
    return sorted(winners, key=selection_score, reverse=True)


def tune_model(
    candidate: dict[str, Any],
    features: pd.DataFrame,
    target: pd.Series,
    cv: CrossValidator,
    n_trials: int,
    build_pipeline: PipelineBuilder = build_model_pipeline,
) -> dict[str, Any]:
    """Optuna TPE search over the model's hyperparameters, scored by mean CV PR-AUC."""
    model_name, strategy = candidate["model"], candidate["imbalance_strategy"]

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, model_name)
        pipeline = build_pipeline(model_name, strategy, params)
        summary = summarise_fold_scores(cross_validate_pipeline(pipeline, features, target, cv))
        trial.set_user_attr("params", params)
        trial.set_user_attr("metrics", summary)
        tracking.log_nested_run(
            f"tune/{model_name}/trial-{trial.number:03d}",
            {"model": model_name, "imbalance_strategy": strategy, **params},
            tracking.flatten_summary(summary, "cv"),
        )
        return summary[SELECTION_METRIC]["mean"]

    sampler = optuna.samplers.TPESampler(seed=config.RANDOM_SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    tuned = {
        "model": model_name,
        "imbalance_strategy": strategy,
        "params": study.best_trial.user_attrs["params"],
        "metrics": study.best_trial.user_attrs["metrics"],
    }
    LOGGER.info("tuned %s: PR-AUC %.4f", model_name, selection_score(tuned))
    tuning_won = selection_score(tuned) >= selection_score(candidate)
    kept = tuned if tuning_won else candidate
    return {
        **kept,
        "n_trials": n_trials,
        "best_trial_score": selection_score(tuned),
        "default_params_score": selection_score(candidate),
        "kept_tuned_params": tuning_won,
    }


def check_finalists_on_fresh_folds(
    finalists: list[dict[str, Any]],
    features: pd.DataFrame,
    target: pd.Series,
    repeats: int = config.FINALIST_CHECK_REPEATS,
    build_pipeline: PipelineBuilder = build_model_pipeline,
) -> dict[str, Any]:
    """Re-score the finalists on folds tuning never used; reported only, never used to select."""
    cv = make_fresh_cv(repeats)
    models = []
    for finalist in finalists:
        pipeline = build_pipeline(
            finalist["model"], finalist["imbalance_strategy"], finalist["params"]
        )
        fold_scores = cross_validate_pipeline(pipeline, features, target, cv)
        by_repeat = np.reshape([fold[SELECTION_METRIC] for fold in fold_scores], (repeats, -1))
        models.append(
            {
                "model": finalist["model"],
                "imbalance_strategy": finalist["imbalance_strategy"],
                "metrics": summarise_fold_scores(fold_scores),
                "pr_auc_by_repeat": by_repeat.mean(axis=1).tolist(),
            }
        )
    return {"repeats": repeats, "folds": config.CV_FOLDS, "models": models}


def calibrated_model(pipeline: BaseEstimator, method: str) -> CalibratedClassifierCV:
    """Wrap a pipeline so its probabilities are calibrated on out-of-fold predictions."""
    return CalibratedClassifierCV(
        clone(pipeline), method=method, cv=make_partition_cv(), ensemble=False
    )


def out_of_fold_risk(
    estimator: BaseEstimator, features: pd.DataFrame, target: pd.Series
) -> np.ndarray:
    """Predicted high-risk probability for every training row from a model that did not see it."""
    return cross_val_predict(
        estimator, features, target, cv=make_partition_cv(), method="predict_proba"
    )[:, 1]


def compare_calibration(
    pipeline: BaseEstimator, features: pd.DataFrame, target: pd.Series
) -> dict[str, Any]:
    """Score uncalibrated, Platt (sigmoid) and isotonic variants on out-of-fold predictions."""
    risk_by_method = {"uncalibrated": out_of_fold_risk(pipeline, features, target)}
    for method in CALIBRATION_METHODS:
        risk_by_method[method] = out_of_fold_risk(
            calibrated_model(pipeline, method), features, target
        )
    scores = {
        name: {
            "brier": float(brier_score_loss(target, risk)),
            "log_loss": float(log_loss(target, risk)),
        }
        for name, risk in risk_by_method.items()
    }
    chosen = min(CALIBRATION_METHODS, key=lambda method: scores[method]["brier"])
    return {"chosen_method": chosen, "scores": scores, "risk_by_method": risk_by_method}


def cost_by_threshold(target: pd.Series, risk: np.ndarray) -> np.ndarray:
    """Expected cost per applicant for every threshold on the grid."""
    return np.array(
        [
            expected_cost_per_applicant(target, decisions_at_threshold(risk, threshold))
            for threshold in THRESHOLD_GRID
        ]
    )


def choose_threshold(target: pd.Series, risk: np.ndarray) -> dict[str, Any]:
    """Pick the grid threshold with the lowest expected cost on out-of-fold predictions."""
    costs = cost_by_threshold(target, risk)
    best = int(np.argmin(costs))
    theory = bayes_threshold()
    return {
        "threshold": float(THRESHOLD_GRID[best]),
        "expected_cost_per_applicant": float(costs[best]),
        "bayes_threshold": theory,
        "bayes_threshold_expected_cost_per_applicant": expected_cost_per_applicant(
            target, decisions_at_threshold(risk, theory)
        ),
        "default_threshold_expected_cost_per_applicant": expected_cost_per_applicant(
            target, decisions_at_threshold(risk, 0.5)
        ),
        "grid": THRESHOLD_GRID.tolist(),
        "cost_curve": costs.tolist(),
    }


def noise_ceiling(train_frame: pd.DataFrame) -> dict[str, float]:
    """Scores of the true generating rule on the training rows: the best any model can reach."""
    unaffordable_rate = float(unaffordable_flag(train_frame).mean())
    risk = rule_high_risk_probability(train_frame, unaffordable_rate)
    target = encode_target(train_frame[config.TARGET_COLUMN])
    rejected = decisions_at_threshold(risk, bayes_threshold())
    metrics = classification_metrics(target, risk, rejected)
    kept = ["roc_auc", "pr_auc", "ks", "brier", "expected_cost_per_applicant"]
    return {"unaffordable_rate": unaffordable_rate, **{name: metrics[name] for name in kept}}


def save_model_bundle(bundle: dict[str, Any], path: Path) -> Path:
    """Persist the calibrated pipeline, threshold and metadata as one artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def build_bundle(
    model: CalibratedClassifierCV,
    winner: dict[str, Any],
    calibration_method: str,
    threshold: float,
    features: pd.DataFrame,
) -> dict[str, Any]:
    """Everything inference needs, plus provenance."""
    background_rows = min(config.EXPLAINER_BACKGROUND_ROWS, len(features))
    return {
        "model": model,
        "threshold": threshold,
        "explainer_background": features.sample(background_rows, random_state=config.RANDOM_SEED),
        "model_name": winner["model"],
        "imbalance_strategy": winner["imbalance_strategy"],
        "params": winner["params"],
        "calibration_method": calibration_method,
        "feature_columns": config.FEATURE_COLUMNS,
        "positive_class": config.POSITIVE_CLASS_DESCRIPTION,
        "cost_false_approval": config.COST_FALSE_APPROVAL,
        "cost_false_rejection": config.COST_FALSE_REJECTION,
        "training_rows": len(features),
        "training_ranges": training_ranges(features),
        "reference_distribution": reference_distribution(features),
        "seed": config.RANDOM_SEED,
        "package_version": loan_predictor.__version__,
        "sklearn_version": sklearn.__version__,
    }


def save_training_figures(
    target: pd.Series, calibration: dict[str, Any], threshold: dict[str, Any], figures_dir: Path
) -> list[Path]:
    """Calibration comparison and cost curve, both from out-of-fold training predictions."""
    calibration_path = plot_calibration_curves(
        target.to_numpy(),
        calibration["risk_by_method"],
        "Calibration, out-of-fold on the training split",
        figures_dir / "calibration_cv.png",
    )
    cost_path = plot_cost_curve(
        np.array(threshold["grid"]),
        np.array(threshold["cost_curve"]),
        threshold["threshold"],
        threshold["bayes_threshold"],
        figures_dir / "threshold_cost.png",
    )
    return [calibration_path, cost_path]


def develop_model(
    features: pd.DataFrame,
    target: pd.Series,
    n_trials: int,
    build_pipeline: PipelineBuilder = build_model_pipeline,
) -> dict[str, Any]:
    """Compare, tune, calibrate and pick the threshold, using training rows only."""
    cv = make_cv(len(features))
    comparison = compare_candidates(features, target, cv, build_pipeline)
    ranked = best_strategy_per_model(comparison)
    tuned = [
        tune_model(candidate, features, target, cv, n_trials, build_pipeline)
        for candidate in ranked[: config.TOP_MODELS_TO_TUNE]
    ]
    winner = choose_winner(tuned, cv.get_n_splits())
    pipeline = build_pipeline(winner["model"], winner["imbalance_strategy"], winner["params"])
    calibration = compare_calibration(pipeline, features, target)
    risk = calibration["risk_by_method"][calibration["chosen_method"]]
    threshold = choose_threshold(target, risk)
    return {
        "cv": cv,
        "comparison": comparison,
        "ranked": ranked,
        "tuned": tuned,
        "fresh_folds": check_finalists_on_fresh_folds(
            tuned, features, target, build_pipeline=build_pipeline
        ),
        "winner": winner,
        "pipeline": pipeline,
        "calibration": calibration,
        "threshold": threshold,
        "oof_metrics": classification_metrics(
            target, risk, decisions_at_threshold(risk, threshold["threshold"])
        ),
    }


def run_training(
    train_frame: pd.DataFrame,
    n_trials: int,
    model_path: Path,
    results_path: Path,
    figures_dir: Path,
) -> dict[str, Any]:
    """Compare, tune, calibrate, pick the threshold, fit the final model and write results."""
    features, target = split_features_target(train_frame)
    developed = develop_model(features, target, n_trials)
    winner, calibration = developed["winner"], developed["calibration"]
    threshold, oof_metrics = developed["threshold"], developed["oof_metrics"]
    final_model = calibrated_model(developed["pipeline"], calibration["chosen_method"]).fit(
        features, target
    )
    bundle = build_bundle(
        final_model, winner, calibration["chosen_method"], threshold["threshold"], features
    )
    save_model_bundle(bundle, model_path)
    figures = save_training_figures(target, calibration, threshold, figures_dir)

    results = {
        "dataset": {
            "training_rows": len(features),
            "training_ranges": training_ranges(features),
            "high_risk_rate": float(target.mean()),
            "cv_scheme": f"{type(developed['cv']).__name__}({config.CV_FOLDS} folds)",
            "selection_metric": SELECTION_METRIC,
            "comparison_threshold": COMPARISON_THRESHOLD,
        },
        "comparison": developed["comparison"],
        "best_strategy_per_model": [
            {"model": r["model"], "imbalance_strategy": r["imbalance_strategy"]}
            for r in developed["ranked"]
        ],
        "tuning": developed["tuned"],
        "winner": {
            key: winner[key] for key in ["model", "imbalance_strategy", "params", "metrics"]
        },
        "winner_rule": "simplest tuned model within one standard error of the best mean PR-AUC",
        "best_mean_model": max(developed["tuned"], key=selection_score)["model"],
        "finalists_on_fresh_folds": developed["fresh_folds"],
        "calibration": {
            "chosen_method": calibration["chosen_method"],
            "scores": calibration["scores"],
        },
        "threshold": threshold,
        "out_of_fold_at_chosen_threshold": oof_metrics,
        "noise_ceiling": noise_ceiling(train_frame),
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2))
    tracking.log_to_active_run(
        {
            "model": winner["model"],
            "imbalance_strategy": winner["imbalance_strategy"],
            "calibration": calibration["chosen_method"],
            "threshold": threshold["threshold"],
            **winner["params"],
        },
        {f"oof_{name}": value for name, value in oof_metrics.items()},
        [results_path, *figures],
    )
    return results


def parse_args() -> argparse.Namespace:
    """Command-line options for the training entry point."""
    parser = argparse.ArgumentParser(description="Train the loan approval model.")
    parser.add_argument("--trials", type=int, default=config.OPTUNA_TRIALS_PER_MODEL)
    return parser.parse_args()


def main() -> None:
    """Train on the saved training split and write models/ and reports/cv_results.json."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args = parse_args()
    tracking.configure_tracking()
    with tracking.start_parent_run("training"):
        results = run_training(
            load_training_frame(),
            args.trials,
            config.MODEL_PATH,
            config.CV_RESULTS_PATH,
            config.FIGURES_DIR,
        )
    winner = results["winner"]
    LOGGER.info(
        "winner %s/%s, threshold %.2f",
        winner["model"],
        winner["imbalance_strategy"],
        results["threshold"]["threshold"],
    )


if __name__ == "__main__":
    main()
