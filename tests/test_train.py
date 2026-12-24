import json

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from loan_predictor import config, tracking, train
from loan_predictor.data import load_training_frame, split_features_target
from loan_predictor.estimators import (
    CLASS_WEIGHT,
    LIGHTGBM,
    LOGISTIC_REGRESSION,
    NO_HANDLING,
    SMOTE_OVERSAMPLING,
    build_model_pipeline,
)
from loan_predictor.metrics import bayes_threshold


def result(model: str, strategy: str, mean: float, std: float = 0.01) -> dict:
    return {
        "model": model,
        "imbalance_strategy": strategy,
        "params": {},
        "metrics": {"pr_auc": {"mean": mean, "std": std}},
    }


def test_small_datasets_use_repeated_cross_validation() -> None:
    assert isinstance(train.make_cv(config.SMALL_DATASET_ROWS - 1), RepeatedStratifiedKFold)
    assert isinstance(train.make_cv(config.SMALL_DATASET_ROWS), StratifiedKFold)


def test_bayes_threshold_follows_the_cost_ratio() -> None:
    assert bayes_threshold(cost_false_approval=5, cost_false_rejection=1) == pytest.approx(1 / 6)
    assert bayes_threshold(cost_false_approval=1, cost_false_rejection=1) == pytest.approx(0.5)


def test_choose_threshold_minimises_expected_cost() -> None:
    target = pd.Series([0, 0, 0, 1, 1])
    risk = np.array([0.05, 0.10, 0.20, 0.30, 0.90])
    choice = train.choose_threshold(target, risk)
    assert 0.20 < choice["threshold"] <= 0.30
    assert choice["expected_cost_per_applicant"] == 0.0


def test_choose_threshold_prefers_rejecting_when_false_approvals_are_expensive() -> None:
    rng = np.random.default_rng(0)
    risk = rng.uniform(size=2000)
    target = pd.Series((rng.uniform(size=2000) < risk).astype(int))
    assert train.choose_threshold(target, risk)["threshold"] < 0.5


def test_best_strategy_per_model_keeps_the_top_strategy_and_ranks_models() -> None:
    results = [
        result(LOGISTIC_REGRESSION, NO_HANDLING, 0.70),
        result(LOGISTIC_REGRESSION, CLASS_WEIGHT, 0.72),
        result(LIGHTGBM, NO_HANDLING, 0.74),
        result(LIGHTGBM, SMOTE_OVERSAMPLING, 0.73),
        result("random_forest", NO_HANDLING, 0.60),
    ]
    ranked = train.best_strategy_per_model(results)
    assert [(r["model"], r["imbalance_strategy"]) for r in ranked[:2]] == [
        (LIGHTGBM, NO_HANDLING),
        (LOGISTIC_REGRESSION, CLASS_WEIGHT),
    ]


def test_choose_winner_prefers_simpler_model_within_one_standard_error() -> None:
    tuned = [
        result(LIGHTGBM, NO_HANDLING, 0.750, std=0.02),
        result(LOGISTIC_REGRESSION, NO_HANDLING, 0.745),
    ]
    assert train.choose_winner(tuned, n_splits=5)["model"] == LOGISTIC_REGRESSION


def test_choose_winner_keeps_complex_model_when_clearly_better() -> None:
    tuned = [
        result(LIGHTGBM, NO_HANDLING, 0.80, std=0.01),
        result(LOGISTIC_REGRESSION, NO_HANDLING, 0.70),
    ]
    assert train.choose_winner(tuned, n_splits=5)["model"] == LIGHTGBM


def test_fresh_fold_check_scores_finalists_on_folds_tuning_never_used() -> None:
    frame = load_training_frame().head(400)
    features, target = split_features_target(frame)
    finalist = {**result(LOGISTIC_REGRESSION, NO_HANDLING, 0.7), "params": {"C": 1.0}}
    check = train.check_finalists_on_fresh_folds([finalist], features, target, repeats=2)
    scores = check["models"][0]
    assert len(scores["pr_auc_by_repeat"]) == 2
    assert np.mean(scores["pr_auc_by_repeat"]) == pytest.approx(scores["metrics"]["pr_auc"]["mean"])
    tuning_folds = {tuple(rows) for _, rows in train.make_partition_cv().split(features, target)}
    fresh = train.make_fresh_cv(repeats=2)
    assert tuning_folds.isdisjoint(tuple(rows) for _, rows in fresh.split(features, target))


def test_cross_validate_pipeline_returns_one_score_per_fold() -> None:
    frame = load_training_frame().sample(400, random_state=config.RANDOM_SEED)
    features, target = (
        frame[config.FEATURE_COLUMNS],
        (frame[config.TARGET_COLUMN] == "N").astype(int),
    )
    scores = train.cross_validate_pipeline(
        build_model_pipeline(LOGISTIC_REGRESSION, NO_HANDLING), features, target, StratifiedKFold(3)
    )
    assert len(scores) == 3
    assert all(0.5 < fold["roc_auc"] <= 1.0 for fold in scores)


@pytest.fixture(scope="module")
def small_training_run(tmp_path_factory: pytest.TempPathFactory) -> dict:
    output = tmp_path_factory.mktemp("training")
    frame = load_training_frame().sample(800, random_state=config.RANDOM_SEED)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train, "MODEL_NAMES", [LOGISTIC_REGRESSION, LIGHTGBM])
        patch.setattr(train, "IMBALANCE_STRATEGIES", [NO_HANDLING, CLASS_WEIGHT])
        tracking.configure_tracking((output / "mlruns").as_uri())
        with tracking.start_parent_run("test"):
            results = train.run_training(
                frame, 2, output / "model.joblib", output / "cv.json", output / "figures"
            )
    return {"results": results, "dir": output}


def test_run_training_writes_model_results_and_figures(small_training_run: dict) -> None:
    output = small_training_run["dir"]
    bundle = joblib.load(output / "model.joblib")
    saved = json.loads((output / "cv.json").read_text())
    assert 0.0 < bundle["threshold"] < 1.0
    assert bundle["calibration_method"] in train.CALIBRATION_METHODS
    assert saved["winner"]["model"] in (LOGISTIC_REGRESSION, LIGHTGBM)
    assert (output / "figures" / "calibration_cv.png").exists()
    assert (output / "figures" / "threshold_cost.png").exists()


def test_run_training_model_predicts_probabilities(
    small_training_run: dict, applicant_frame: pd.DataFrame
) -> None:
    bundle = joblib.load(small_training_run["dir"] / "model.joblib")
    risk = bundle["model"].predict_proba(applicant_frame)[:, 1]
    assert 0.0 <= risk[0] <= 1.0


def test_run_training_logs_every_candidate_to_mlflow(small_training_run: dict) -> None:
    client = mlflow.tracking.MlflowClient((small_training_run["dir"] / "mlruns").as_uri())
    experiment = client.get_experiment_by_name(config.MLFLOW_EXPERIMENT_NAME)
    runs = client.search_runs([experiment.experiment_id], max_results=200)
    names = {run.info.run_name for run in runs}
    assert "compare/lightgbm/class_weight" in names
    assert any(name.startswith("tune/") for name in names)
