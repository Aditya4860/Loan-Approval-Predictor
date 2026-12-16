import os
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import mlflow

from loan_predictor import config


def configure_tracking(tracking_uri: str | None = None) -> None:
    """Point MLflow at the local file store and select the project experiment."""
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(tracking_uri or config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)


def start_parent_run(run_name: str) -> AbstractContextManager:
    """Open the top-level run that groups one training session."""
    return mlflow.start_run(run_name=run_name)


def flatten_summary(summary: dict[str, dict[str, float]], prefix: str) -> dict[str, float]:
    """Turn {metric: {mean, std}} into flat MLflow metric names such as cv_pr_auc_mean."""
    return {
        f"{prefix}_{metric}_{statistic}": value
        for metric, statistics in summary.items()
        for statistic, value in statistics.items()
    }


def log_nested_run(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    artifacts: list[Path] | None = None,
) -> None:
    """Record one experiment (a CV candidate, a tuning trial, a calibration) as a child run."""
    with mlflow.start_run(run_name=run_name, nested=True):
        mlflow.log_params({key: str(value) for key, value in params.items()})
        mlflow.log_metrics(metrics)
        for artifact in artifacts or []:
            mlflow.log_artifact(str(artifact))


def log_to_active_run(
    params: dict[str, Any], metrics: dict[str, float], artifacts: list[Path]
) -> None:
    """Attach the final model's parameters, metrics and files to the parent run."""
    mlflow.log_params({key: str(value) for key, value in params.items()})
    mlflow.log_metrics(metrics)
    for artifact in artifacts:
        mlflow.log_artifact(str(artifact))
