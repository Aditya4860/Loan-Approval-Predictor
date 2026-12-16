import json
import platform
import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from api.schemas import EXAMPLE_APPLICANT, Applicant
from loan_predictor import config
from loan_predictor.predict import load_model_bundle, predict_applicant, predict_applicants

WARMUP_CALLS = 20
TIMED_CALLS = 300
BATCH_ROWS = 1000


def timed_calls(call: Callable[[], object], calls: int = TIMED_CALLS) -> list[float]:
    """Wall-clock seconds for each call, after warm-up calls that are not recorded."""
    for _ in range(WARMUP_CALLS):
        call()
    durations = []
    for _ in range(calls):
        start = time.perf_counter()
        call()
        durations.append(time.perf_counter() - start)
    return durations


def latency_summary(durations: list[float]) -> dict[str, float]:
    """Median, 95th percentile and mean, in milliseconds."""
    milliseconds = np.array(durations) * 1000.0
    return {
        "calls": len(durations),
        "p50_ms": round(float(np.percentile(milliseconds, 50)), 2),
        "p95_ms": round(float(np.percentile(milliseconds, 95)), 2),
        "mean_ms": round(float(milliseconds.mean()), 2),
    }


def batch_frame(rows: int) -> pd.DataFrame:
    """The demo applicants repeated to the requested number of rows."""
    sample = pd.read_csv(config.SAMPLE_BATCH_PATH, dtype={config.DEPENDENTS: "str"})
    repeats = -(-rows // len(sample))
    return pd.concat([sample] * repeats, ignore_index=True).head(rows)


def main() -> None:
    """Measure single and batch prediction latency, with SHAP reasons, on this machine."""
    bundle = load_model_bundle()
    applicant = Applicant(**EXAMPLE_APPLICANT).to_model_input()
    batch = batch_frame(BATCH_ROWS)
    with TestClient(app) as client:
        http = timed_calls(lambda: client.post("/predict", json=EXAMPLE_APPLICANT))
    start = time.perf_counter()
    predict_applicants(batch, bundle)
    batch_seconds = time.perf_counter() - start
    results = {
        "single_prediction_in_process": latency_summary(
            timed_calls(lambda: predict_applicant(applicant, bundle))
        ),
        "single_prediction_via_api_test_client": latency_summary(http),
        "batch_in_process": {
            "rows": BATCH_ROWS,
            "seconds": round(batch_seconds, 3),
            "ms_per_applicant": round(batch_seconds * 1000.0 / BATCH_ROWS, 3),
        },
        "includes": "calibrated prediction, affordability ratios and top-3 SHAP reasons",
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "note": "Measured on the development laptop. The API figures use FastAPI's TestClient: "
        "validation and JSON serialisation are included, network time is not.",
    }
    config.LATENCY_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
