from collections.abc import Callable
from typing import Any

import optuna
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ResamplingPipeline
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from loan_predictor import config
from loan_predictor.features import build_preprocessor

LOGISTIC_REGRESSION = "logistic_regression"
RANDOM_FOREST = "random_forest"
LIGHTGBM = "lightgbm"
MODEL_NAMES = [LOGISTIC_REGRESSION, RANDOM_FOREST, LIGHTGBM]
COMPLEXITY_RANK = {LOGISTIC_REGRESSION: 0, RANDOM_FOREST: 1, LIGHTGBM: 2}

NO_HANDLING = "none"
CLASS_WEIGHT = "class_weight"
RANDOM_OVERSAMPLING = "random_oversampling"
SMOTE_OVERSAMPLING = "smote"
IMBALANCE_STRATEGIES = [NO_HANDLING, CLASS_WEIGHT, RANDOM_OVERSAMPLING, SMOTE_OVERSAMPLING]

DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    LOGISTIC_REGRESSION: {"C": 1.0},
    RANDOM_FOREST: {"n_estimators": 300, "min_samples_leaf": 1, "max_features": "sqrt"},
    LIGHTGBM: {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31},
}


def build_estimator(model_name: str, params: dict[str, Any], balanced: bool) -> BaseEstimator:
    """Instantiate one candidate classifier with the shared seed."""
    class_weight = "balanced" if balanced else None
    if model_name == LOGISTIC_REGRESSION:
        return LogisticRegression(max_iter=5000, class_weight=class_weight, **params)
    if model_name == RANDOM_FOREST:
        return RandomForestClassifier(
            class_weight=class_weight, random_state=config.RANDOM_SEED, n_jobs=-1, **params
        )
    if model_name == LIGHTGBM:
        return LGBMClassifier(
            class_weight=class_weight,
            random_state=config.RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
            **params,
        )
    raise ValueError(f"Unknown model '{model_name}'. Choose from {MODEL_NAMES}.")


def build_sampler(strategy: str) -> RandomOverSampler | SMOTE | None:
    """Return the resampler for a strategy, or None when no resampling is used."""
    if strategy == RANDOM_OVERSAMPLING:
        return RandomOverSampler(random_state=config.RANDOM_SEED)
    if strategy == SMOTE_OVERSAMPLING:
        return SMOTE(random_state=config.RANDOM_SEED)
    if strategy in (NO_HANDLING, CLASS_WEIGHT):
        return None
    raise ValueError(f"Unknown imbalance strategy '{strategy}'.")


def build_model_pipeline(
    model_name: str,
    strategy: str,
    params: dict[str, Any] | None = None,
    build_preprocessing: Callable[[], Pipeline] = build_preprocessor,
) -> Pipeline | ResamplingPipeline:
    """Preprocessing, optional resampling and classifier as one fit-on-train-only pipeline."""
    chosen_params = DEFAULT_PARAMS[model_name] if params is None else params
    estimator = build_estimator(model_name, chosen_params, balanced=strategy == CLASS_WEIGHT)
    sampler = build_sampler(strategy)
    preprocessing = build_preprocessing().steps
    if sampler is None:
        return Pipeline([*preprocessing, ("model", estimator)])
    return ResamplingPipeline([*preprocessing, ("resample", sampler), ("model", estimator)])


def suggest_params(trial: optuna.Trial, model_name: str) -> dict[str, Any]:
    """Optuna search space for each model family."""
    if model_name == LOGISTIC_REGRESSION:
        return {"C": trial.suggest_float("C", 1e-3, 100.0, log=True)}
    if model_name == RANDOM_FOREST:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600, step=100),
            "max_depth": trial.suggest_int("max_depth", 3, 16),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50, log=True),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.5, 0.8]),
        }
    if model_name == LIGHTGBM:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 64, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 200, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    raise ValueError(f"Unknown model '{model_name}'.")
