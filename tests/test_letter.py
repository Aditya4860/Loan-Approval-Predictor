from datetime import date

import pytest

from loan_predictor import config
from loan_predictor.letter import (
    DISCLAIMER,
    applicant_lines,
    decision_letter_pdf,
    letter_sections,
    principal_reasons,
)


def contribution(text: str, direction: str) -> dict:
    return {"text": text, "direction": direction}


@pytest.fixture
def rejected() -> dict:
    return {
        "decision": "reject",
        "risk_probability": 0.32,
        "threshold": 0.18,
        "reasons": [
            contribution(
                "Debt-to-income ratio (11.1% of income) increased the risk", "increases_risk"
            )
        ],
        "contributions": [
            contribution(
                "Debt-to-income ratio (11.1% of income) increased the risk", "increases_risk"
            ),
            contribution("Credit history (meets guidelines) decreased the risk", "decreases_risk"),
            contribution("Loan amount (₹120,000) increased the risk", "increases_risk"),
        ],
        "unusual_inputs": [],
    }


def test_a_rejection_lists_only_reasons_that_raised_the_risk(rejected: dict) -> None:
    reasons = principal_reasons(rejected)
    assert reasons == [
        "Debt-to-income ratio (11.1% of income) increased the risk.",
        "Loan amount (₹120,000) increased the risk.",
    ]


def test_an_approval_lists_reasons_that_lowered_the_risk(rejected: dict) -> None:
    approved = {**rejected, "decision": "approve"}
    assert principal_reasons(approved) == ["Credit history (meets guidelines) decreased the risk."]


def test_rejection_letters_say_what_could_change_the_decision(
    rejected: dict, good_applicant: dict
) -> None:
    recourse = {"options": [{"text": "Borrow ₹35,000 instead of ₹120,000."}], "detail": ""}
    sections = dict(letter_sections(good_applicant, rejected, recourse))
    assert sections["Decision"][0] == "Your application has not been approved."
    assert sections["What could change the decision"] == ["Borrow ₹35,000 instead of ₹120,000."]
    approved = dict(letter_sections(good_applicant, {**rejected, "decision": "approve"}, None))
    assert "What could change the decision" not in approved
    assert approved["Decision"][0] == "Your application has been approved."


def test_details_cover_every_input_and_say_when_one_is_missing(good_applicant: dict) -> None:
    lines = applicant_lines({**good_applicant, config.CREDIT_HISTORY: None})
    assert len(lines) == len(config.FEATURE_COLUMNS)
    assert "Credit history: not provided" in lines
    assert "Loan amount: ₹40,000" in lines


def test_the_pdf_is_a_single_valid_page(rejected: dict, good_applicant: dict) -> None:
    pdf = decision_letter_pdf(good_applicant, rejected, None, issued=date(2026, 1, 2))
    assert pdf.startswith(b"%PDF")
    assert pdf.count(b"/Type /Page\n") + pdf.count(b"/Type /Page ") <= 1
    assert "synthetic data" in DISCLAIMER
