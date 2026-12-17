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
LOG_COLUMNS = [
    "logged_at",
    "decision",
    "risk_probability",
    "unusual_inputs",
    *config.FEATURE_COLUMNS,
]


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


def read_records(lines: list[str]) -> list[dict[str, Any]]:
    """Parsed log records, skipping blank lines."""
    return [json.loads(line) for line in lines if line.strip()]


def read_logged_inputs(path: Path) -> pd.DataFrame:
    """The applicant inputs of every logged decision, as a frame the model can read."""
    records = read_records(path.read_text(encoding="utf-8").splitlines())
    return pd.DataFrame([record["inputs"] for record in records], columns=config.FEATURE_COLUMNS)


def decision_log_frame(lines: list[str]) -> pd.DataFrame:
    """One row per logged decision: time, outcome, risk, range flags and the inputs."""
    records = read_records(lines)
    frame = pd.DataFrame(
        [
            {
                "logged_at": record["logged_at"],
                "decision": record["decision"],
                "risk_probability": record["risk_probability"],
                "unusual_inputs": len(record["unusual_inputs"]),
                **record["inputs"],
            }
            for record in records
        ],
        columns=LOG_COLUMNS,
    )
    frame["logged_at"] = pd.to_datetime(frame["logged_at"], utc=True)
    return frame


def decision_log_summary(log: pd.DataFrame) -> dict[str, Any]:
    """Headline numbers for a decision log."""
    if log.empty:
        return {"decisions": 0}
    return {
        "decisions": len(log),
        "approval_rate": float((log["decision"] == "approve").mean()),
        "mean_risk": float(log["risk_probability"].mean()),
        "share_with_unusual_inputs": float((log["unusual_inputs"] > 0).mean()),
        "first": log["logged_at"].min(),
        "last": log["logged_at"].max(),
    }


def decisions_by_day(log: pd.DataFrame) -> pd.DataFrame:
    """Decisions and approval rate per calendar day (UTC)."""
    day = log["logged_at"].dt.floor("D")
    grouped = log.assign(day=day, approved=log["decision"] == "approve").groupby("day")
    return grouped.agg(
        decisions=("decision", "size"), approval_rate=("approved", "mean")
    ).reset_index()
