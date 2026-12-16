from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

SERIES = ["#257de0", "#f47230", "#00b894"]
PRIMARY_INK = "#191919"
SECONDARY_INK = "#666666"
GRIDLINE = "#e7e7e7"
AXIS_LINE = "#c2c2c2"
REFERENCE_LINE = "#9c9c9c"
SURFACE = "#ffffff"
SEQUENTIAL_BLUES = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
DARK_CELL_SHARE = 0.55
DPI = 160


def style_axes(axes: Axes) -> None:
    """Recessive grid, thin axes and secondary-ink ticks."""
    axes.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        axes.spines[side].set_visible(False)
    for side in ["bottom", "left"]:
        axes.spines[side].set_color(AXIS_LINE)
    axes.tick_params(colors=SECONDARY_INK, labelsize=9)
    axes.grid(color=GRIDLINE, linewidth=0.8)
    axes.set_axisbelow(True)


def new_axes(width: float = 6.0, height: float = 4.5) -> tuple[Figure, Axes]:
    """Create a single-panel figure in the house style."""
    figure, axes = plt.subplots(figsize=(width, height))
    figure.patch.set_facecolor(SURFACE)
    style_axes(axes)
    return figure, axes


def label_axes(axes: Axes, title: str, x_label: str, y_label: str) -> None:
    """Title in primary ink, axis titles in secondary ink."""
    axes.set_title(title, color=PRIMARY_INK, fontsize=11, loc="left", pad=10)
    axes.set_xlabel(x_label, color=SECONDARY_INK, fontsize=9)
    axes.set_ylabel(y_label, color=SECONDARY_INK, fontsize=9)


def save_figure(figure: Figure, path: Path) -> Path:
    """Write the figure as PNG and release its memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=DPI, facecolor=figure.get_facecolor())
    plt.close(figure)
    return path


def plot_roc_curve(y_true: np.ndarray, risk: np.ndarray, roc_auc: float, path: Path) -> Path:
    """ROC curve of the final model against the chance diagonal."""
    figure, axes = new_axes()
    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, risk)
    axes.plot([0, 1], [0, 1], color=REFERENCE_LINE, linestyle="--", linewidth=1)
    axes.plot(false_positive_rate, true_positive_rate, color=SERIES[0], linewidth=2)
    axes.text(0.55, 0.12, f"ROC-AUC {roc_auc:.3f}", color=PRIMARY_INK, fontsize=10)
    axes.text(0.62, 0.55, "chance", color=SECONDARY_INK, fontsize=8, rotation=35)
    label_axes(
        axes,
        "ROC curve, held-out test set",
        "False positive rate (good applicants rejected)",
        "True positive rate (risky applicants caught)",
    )
    return save_figure(figure, path)


def plot_precision_recall_curve(
    y_true: np.ndarray, risk: np.ndarray, pr_auc: float, path: Path
) -> Path:
    """Precision-recall curve for the high-risk class with the prevalence reference line."""
    figure, axes = new_axes()
    precision, recall, _ = precision_recall_curve(y_true, risk)
    prevalence = float(np.mean(y_true))
    axes.axhline(prevalence, color=REFERENCE_LINE, linestyle="--", linewidth=1)
    axes.plot(recall, precision, color=SERIES[0], linewidth=2)
    axes.text(
        0.02, prevalence + 0.02, f"base rate {prevalence:.2f}", color=SECONDARY_INK, fontsize=8
    )
    axes.text(0.05, 0.12, f"PR-AUC {pr_auc:.3f}", color=PRIMARY_INK, fontsize=10)
    axes.set_ylim(0, 1.02)
    label_axes(
        axes,
        "Precision-recall curve (high-risk class), held-out test set",
        "Recall",
        "Precision",
    )
    return save_figure(figure, path)


def plot_confusion_matrix(counts: dict[str, int], threshold: float, path: Path) -> Path:
    """2x2 confusion matrix in lending terms at the chosen decision threshold."""
    matrix = np.array(
        [
            [counts["good_applicant_approved"], counts["good_applicant_rejected"]],
            [counts["risky_applicant_approved"], counts["risky_applicant_rejected"]],
        ]
    )
    figure, axes = plt.subplots(figsize=(5.2, 4.4))
    colour_map = LinearSegmentedColormap.from_list("blues", SEQUENTIAL_BLUES)
    axes.imshow(matrix, cmap=colour_map, vmin=0, vmax=matrix.max())
    for row in range(2):
        for column in range(2):
            value = matrix[row, column]
            ink = "#ffffff" if value > DARK_CELL_SHARE * matrix.max() else PRIMARY_INK
            axes.text(column, row, f"{value}", ha="center", va="center", color=ink, fontsize=14)
    axes.set_xticks([0, 1], ["Approved", "Rejected"])
    axes.set_yticks([0, 1], ["Good\n(historically Y)", "Risky\n(historically N)"])
    axes.tick_params(colors=SECONDARY_INK, length=0, labelsize=9)
    for spine in axes.spines.values():
        spine.set_visible(False)
    label_axes(axes, f"Confusion matrix at threshold {threshold:.2f}", "Model decision", "Truth")
    return save_figure(figure, path)


def plot_calibration_curves(
    y_true: np.ndarray, risk_by_label: dict[str, np.ndarray], title: str, path: Path
) -> Path:
    """Reliability diagram: observed high-risk rate against predicted risk, per model variant."""
    figure, axes = new_axes(6.0, 5.0)
    axes.plot([0, 1], [0, 1], color=REFERENCE_LINE, linestyle="--", linewidth=1)
    axes.text(0.88, 0.95, "perfect", color=SECONDARY_INK, fontsize=8, ha="right")
    for colour, (label, risk) in zip(SERIES, risk_by_label.items(), strict=False):
        observed, predicted = calibration_curve(y_true, risk, n_bins=10, strategy="quantile")
        axes.plot(
            predicted, observed, color=colour, linewidth=2, marker="o", markersize=5, label=label
        )
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    if len(risk_by_label) > 1:
        axes.legend(frameon=False, fontsize=9, labelcolor=PRIMARY_INK, loc="upper left")
    label_axes(axes, title, "Mean predicted risk (decile bins)", "Observed high-risk rate")
    return save_figure(figure, path)


def plot_cost_curve(
    thresholds: np.ndarray,
    costs: np.ndarray,
    chosen_threshold: float,
    theory_threshold: float,
    path: Path,
) -> Path:
    """Expected cost per applicant by threshold, marking the chosen and Bayes cut-offs."""
    figure, axes = new_axes()
    axes.plot(thresholds, costs, color=SERIES[0], linewidth=2)
    chosen_cost = float(np.interp(chosen_threshold, thresholds, costs))
    axes.scatter([chosen_threshold], [chosen_cost], color=SERIES[0], s=40, zorder=3)
    axes.annotate(
        f"chosen {chosen_threshold:.2f}",
        (chosen_threshold, chosen_cost),
        xytext=(8, 10),
        textcoords="offset points",
        color=PRIMARY_INK,
        fontsize=9,
    )
    axes.axvline(theory_threshold, color=REFERENCE_LINE, linestyle="--", linewidth=1)
    axes.text(
        theory_threshold + 0.01,
        float(np.max(costs)) * 0.95,
        f"Bayes threshold {theory_threshold:.2f}",
        color=SECONDARY_INK,
        fontsize=8,
    )
    label_axes(
        axes,
        "Expected cost per applicant vs threshold (out-of-fold, training split)",
        "Reject when predicted risk is at least",
        "Expected cost per applicant",
    )
    return save_figure(figure, path)


def plot_feature_importance(importance: dict[str, float], title: str, path: Path) -> Path:
    """Horizontal bars of mean absolute SHAP contribution, largest at the top."""
    names = list(importance)[::-1]
    values = [importance[name] for name in names]
    figure, axes = new_axes(6.5, 0.45 * len(names) + 1.2)
    axes.barh(names, values, color=SERIES[0], height=0.6)
    axes.grid(axis="y", visible=False)
    for position, value in enumerate(values):
        axes.text(value, position, f" {value:.3f}", va="center", color=SECONDARY_INK, fontsize=8)
    axes.set_xlim(0, max(values) * 1.18)
    label_axes(axes, title, "Mean |SHAP value| (log-odds of high risk)", "")
    return save_figure(figure, path)


def plot_group_approval_rates(rates: dict[str, dict[str, dict[str, float]]], path: Path) -> Path:
    """Historical and model approval rate per group, one panel per attribute."""
    series = {"historical": "Historical approval", "model": "Model approval"}
    figure, panels = plt.subplots(
        1, len(rates), figsize=(2.2 * len(rates) + 0.6, 3.6), sharey=True, squeeze=False
    )
    figure.patch.set_facecolor(SURFACE)
    for axes, (attribute, groups) in zip(panels[0], rates.items(), strict=True):
        style_axes(axes)
        axes.grid(axis="x", visible=False)
        positions = np.arange(len(groups))
        for offset, key, color in zip((-0.2, 0.2), series, SERIES[:2], strict=True):
            values = [groups[group][key] for group in groups]
            axes.bar(
                positions + offset,
                values,
                width=0.38,
                color=color,
                edgecolor=SURFACE,
                linewidth=1,
                label=series[key],
            )
        axes.set_xticks(positions, [group.replace("_", " ") for group in groups], fontsize=8)
        axes.set_title(attribute.replace("_", " "), color=PRIMARY_INK, fontsize=10, loc="left")
        axes.set_ylim(0, 1)
    panels[0][0].set_ylabel("Approval rate", color=SECONDARY_INK, fontsize=9)
    handles, labels = panels[0][0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper right",
        ncols=2,
        frameon=False,
        fontsize=9,
        labelcolor=SECONDARY_INK,
    )
    figure.suptitle(
        "Approval rate by group, held-out test set",
        x=0.01,
        ha="left",
        color=PRIMARY_INK,
        fontsize=11,
    )
    return save_figure(figure, path)
