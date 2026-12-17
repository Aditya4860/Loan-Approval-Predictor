import io
import textwrap
from datetime import date
from typing import Any

from matplotlib.figure import Figure

from loan_predictor import config
from loan_predictor.explain import FEATURE_LABELS
from loan_predictor.ranges import formatted

A4_INCHES = (8.27, 11.69)
WRAP_CHARACTERS = 88
LINE_STEP = 0.022
DISCLAIMER = (
    "Produced by a portfolio demonstration model trained on synthetic data. "
    "It is not a credit decision and is not issued by any lender."
)


def applicant_lines(applicant: dict[str, Any]) -> list[str]:
    """The inputs the decision was based on, one line each."""
    lines = []
    for column in config.FEATURE_COLUMNS:
        value = applicant.get(column)
        if value is None:
            text = "not provided"
        elif column == config.CREDIT_HISTORY:
            text = "meets guidelines" if value == 1.0 else "does not meet guidelines"
        elif column in (config.APPLICANT_INCOME, config.COAPPLICANT_INCOME, config.LOAN_AMOUNT):
            text = formatted(column, float(value))
        elif column == config.LOAN_TERM:
            text = f"{float(value):.0f} months"
        else:
            text = str(value).replace("_", " ")
        lines.append(f"{FEATURE_LABELS.get(column, column)}: {text}")
    return lines


def principal_reasons(result: dict[str, Any]) -> list[str]:
    """The strongest reasons pointing the same way as the decision: risk-raising for a rejection."""
    wanted = "decreases_risk" if result["decision"] == "approve" else "increases_risk"
    ranked = result.get("contributions") or result["reasons"]
    matching = [item for item in ranked if item["direction"] == wanted]
    return [f"{item['text']}." for item in (matching or ranked)[: config.TOP_REASONS]]


def letter_sections(
    applicant: dict[str, Any], result: dict[str, Any], recourse: dict[str, Any] | None
) -> list[tuple[str, list[str]]]:
    """Headed blocks of text, in the order they appear on the page."""
    approved = result["decision"] == "approve"
    outcome = "has been approved" if approved else "has not been approved"
    sections = [
        (
            "Decision",
            [
                f"Your application {outcome}.",
                f"Estimated risk of repayment difficulty: {result['risk_probability']:.1%}. "
                f"Applications are approved below {result['threshold']:.0%}.",
            ],
        ),
        ("Main reasons", principal_reasons(result)),
    ]
    if not approved and recourse is not None:
        changes = [option["text"] for option in recourse["options"]] or [recourse["detail"]]
        sections.append(("What could change the decision", changes))
    if result.get("unusual_inputs"):
        sections.append(("Please note", [item["text"] for item in result["unusual_inputs"]]))
    sections.append(("Details you provided", applicant_lines(applicant)))
    return sections


def decision_letter_pdf(
    applicant: dict[str, Any],
    result: dict[str, Any],
    recourse: dict[str, Any] | None = None,
    issued: date | None = None,
) -> bytes:
    """A one-page A4 PDF with the decision, its main reasons and, if rejected, what could help."""
    figure = Figure(figsize=A4_INCHES)
    y = 0.94
    figure.text(0.08, y, "Loan application decision", fontsize=18, fontweight="bold")
    y -= 0.03
    figure.text(0.08, y, (issued or date.today()).strftime("%d %B %Y"), fontsize=10, color="#555")
    y -= 0.045
    for heading, lines in letter_sections(applicant, result, recourse):
        figure.text(0.08, y, heading, fontsize=12, fontweight="bold")
        y -= LINE_STEP * 1.3
        for line in lines:
            for wrapped in textwrap.wrap(line, WRAP_CHARACTERS) or [""]:
                figure.text(0.1, y, wrapped, fontsize=10)
                y -= LINE_STEP
        y -= LINE_STEP * 0.8
    for index, wrapped in enumerate(textwrap.wrap(DISCLAIMER, 100)):
        figure.text(0.08, 0.05 - index * 0.016, wrapped, fontsize=8, color="#666")
    buffer = io.BytesIO()
    figure.savefig(buffer, format="pdf")
    return buffer.getvalue()
