import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from loan_predictor import config
from loan_predictor.data import load_test_frame
from loan_predictor.decision_log import read_logged_inputs
from loan_predictor.drift import STABLE, drift_report
from loan_predictor.predict import load_model_bundle, predict_applicants


def strongest_shift(report: dict[str, Any]) -> dict[str, Any]:
    """The input with the largest PSI in a drift report, plus the report itself."""
    top = report["features"][0]
    return {
        "max_psi": top["psi"],
        "max_psi_feature": top["label"],
        "shifted_inputs": [item["label"] for item in report["features"] if item["level"] != STABLE],
        "report": report,
    }


def unusual_input_share(features: pd.DataFrame, bundle: dict[str, Any]) -> dict[str, Any]:
    """Share of applicants with at least one input outside the training range, and by input."""
    results = predict_applicants(features, bundle, with_reasons=False)
    flagged = [result["unusual_inputs"] for result in results]
    by_input: dict[str, int] = {}
    for items in flagged:
        for item in items:
            by_input[item["label"]] = by_input.get(item["label"], 0) + 1
    return {
        "applicants": len(results),
        "share_with_any": sum(bool(items) for items in flagged) / len(results),
        "count_by_input": dict(sorted(by_input.items(), key=lambda pair: -pair[1])),
    }


def monitoring_summary(features: pd.DataFrame, bundle: dict[str, Any]) -> dict[str, Any]:
    """Drift of the held-out features against training, a known shift as a positive control,
    and how often the range check fires."""
    reference = bundle["reference_distribution"]
    factor = config.DRIFT_CONTROL_LOAN_FACTOR
    shifted = features.assign(**{config.LOAN_AMOUNT: features[config.LOAN_AMOUNT] * factor})
    return {
        "test_set": strongest_shift(drift_report(features, reference)),
        "loan_amount_multiplied": {
            "factor": factor,
            **strongest_shift(drift_report(shifted, reference)),
        },
        "unusual_inputs_on_test_set": unusual_input_share(features, bundle),
    }


def write_monitoring_summary(summary: dict[str, Any], path: Path) -> None:
    """Save the summary as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def logged_traffic_report(log_path: Path, bundle: dict[str, Any]) -> dict[str, Any]:
    """Drift of the applicants in a decision log against the training applicants."""
    return drift_report(read_logged_inputs(log_path), bundle.get("reference_distribution", {}))


def print_drift_table(report: dict[str, Any]) -> None:
    """One line per input, largest shift first."""
    print(f"{report['rows']} logged applicants. {report['detail']}")
    for item in report.get("features", []):
        print(f"  {item['label']:<28} PSI {item['psi']:>7.3f}  {item['level']}")


def main() -> None:
    """Check drift and range flags on the held-out features, or drift of a decision log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision-log", type=Path, help="JSON-lines log written by the API.")
    arguments = parser.parse_args()
    if arguments.decision_log is not None:
        print_drift_table(logged_traffic_report(arguments.decision_log, load_model_bundle()))
        return
    features = load_test_frame()[config.FEATURE_COLUMNS]
    summary = monitoring_summary(features, load_model_bundle())
    write_monitoring_summary(summary, config.MONITORING_PATH)
    unusual = summary["unusual_inputs_on_test_set"]
    print(
        f"test set: largest PSI {summary['test_set']['max_psi']} "
        f"({summary['test_set']['max_psi_feature']})"
    )
    print(
        f"loans x{config.DRIFT_CONTROL_LOAN_FACTOR:g}: "
        f"{summary['loan_amount_multiplied']['shifted_inputs']}"
    )
    print(f"test applicants with an unusual input: {unusual['share_with_any']:.1%}")


if __name__ == "__main__":
    main()
