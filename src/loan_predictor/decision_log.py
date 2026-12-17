import json
import math
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from loan_predictor import config

WRITE_LOCK = threading.Lock()


def decision_log_path() -> Path | None:
    """The log file named by the environment, or None when decision logging is off."""
    value = os.environ.get(config.DECISION_LOG_ENV, "").strip()
    return Path(value) if value else None


def json_safe(value: Any) -> Any:
    """Plain JSON value: NaN becomes null and numpy scalars become Python numbers."""
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def log_record(
    inputs: dict[str, Any], result: dict[str, Any], bundle: dict[str, Any], logged_at: str
) -> dict[str, Any]:
    """One decision as it will be stored: inputs, outcome and the model that made it."""
    return {
        "logged_at": logged_at,
        "model_name": bundle.get("model_name"),
        "package_version": bundle.get("package_version"),
        "threshold": result["threshold"],
        "inputs": {column: json_safe(inputs.get(column)) for column in config.FEATURE_COLUMNS},
        "decision": result["decision"],
        "risk_probability": result["risk_probability"],
        "unusual_inputs": [item["feature"] for item in result["unusual_inputs"]],
    }


def append_decisions(
    path: Path, frame: pd.DataFrame, results: list[dict[str, Any]], bundle: dict[str, Any]
) -> None:
    """Append one JSON line per decision; a lock keeps concurrent requests from interleaving."""
    logged_at = datetime.now(UTC).isoformat(timespec="seconds")
    records = zip(frame.to_dict("records"), results, strict=True)
    lines = [json.dumps(log_record(row, result, bundle, logged_at)) for row, result in records]
    path.parent.mkdir(parents=True, exist_ok=True)
    with WRITE_LOCK, path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def log_decisions_if_enabled(
    frame: pd.DataFrame, results: list[dict[str, Any]], bundle: dict[str, Any]
) -> None:
    """Write decisions to the configured log, or do nothing when logging is off."""
    path = decision_log_path()
    if path is not None:
        append_decisions(path, frame, results, bundle)


def read_logged_inputs(path: Path) -> pd.DataFrame:
    """The applicant inputs of every logged decision, as a frame the model can read."""
    lines = path.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line)["inputs"] for line in lines if line.strip()]
    return pd.DataFrame(records, columns=config.FEATURE_COLUMNS)
