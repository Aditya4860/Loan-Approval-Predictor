from pathlib import Path

import numpy as np

from loan_predictor.plots import (
    plot_calibration_curves,
    plot_confusion_matrix,
    plot_cost_curve,
    plot_feature_importance,
    plot_group_approval_rates,
    plot_precision_recall_curve,
    plot_roc_curve,
)

RNG = np.random.default_rng(0)
Y_TRUE = RNG.integers(0, 2, 300)
RISK = np.clip(Y_TRUE * 0.5 + RNG.uniform(0, 0.5, 300), 0, 1)


def is_png(path: Path) -> bool:
    return path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_curve_plots_write_png_files(tmp_path: Path) -> None:
    paths = [
        plot_roc_curve(Y_TRUE, RISK, 0.9, tmp_path / "roc.png"),
        plot_precision_recall_curve(Y_TRUE, RISK, 0.8, tmp_path / "pr.png"),
        plot_calibration_curves(Y_TRUE, {"a": RISK, "b": RISK**2}, "t", tmp_path / "cal.png"),
    ]
    assert all(is_png(path) for path in paths)


def test_summary_plots_write_png_files(tmp_path: Path) -> None:
    counts = {
        "good_applicant_approved": 10,
        "good_applicant_rejected": 2,
        "risky_applicant_approved": 1,
        "risky_applicant_rejected": 5,
    }
    grid = np.linspace(0.01, 0.99, 99)
    paths = [
        plot_confusion_matrix(counts, 0.2, tmp_path / "cm.png"),
        plot_cost_curve(grid, (grid - 0.3) ** 2, 0.3, 1 / 6, tmp_path / "cost.png"),
        plot_feature_importance({"Credit history": 1.2, "DTI": 0.4}, "t", tmp_path / "imp.png"),
        plot_group_approval_rates(
            {
                "Property_Area": {
                    "Urban": {"historical": 0.8, "model": 0.7},
                    "Rural": {"historical": 0.75, "model": 0.6},
                },
                "Education": {"Graduate": {"historical": 0.85, "model": 0.75}},
            },
            tmp_path / "g.png",
        ),
    ]
    assert all(is_png(path) for path in paths)
