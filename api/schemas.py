from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from loan_predictor import config

FIELD_TO_COLUMN = {
    "applicant_income": config.APPLICANT_INCOME,
    "coapplicant_income": config.COAPPLICANT_INCOME,
    "loan_amount": config.LOAN_AMOUNT,
    "loan_term_months": config.LOAN_TERM,
    "credit_history": config.CREDIT_HISTORY,
    "employment_status": config.EMPLOYMENT_STATUS,
    "marital_status": config.MARITAL_STATUS,
    "dependents": config.DEPENDENTS,
    "education": config.EDUCATION,
    "property_area": config.PROPERTY_AREA,
}

EXAMPLE_APPLICANT = {
    "applicant_income": 8000,
    "coapplicant_income": 2000,
    "loan_amount": 40,
    "loan_term_months": 360,
    "credit_history": 1,
    "employment_status": "Salaried",
    "marital_status": "Yes",
    "dependents": "1",
    "education": "Graduate",
    "property_area": "Semiurban",
}


class Applicant(BaseModel):
    """One loan application, with the same fields the model was trained on."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE_APPLICANT]})

    applicant_income: float = Field(ge=0, le=10_000_000, description="Monthly income, rupees.")
    coapplicant_income: float = Field(
        default=0.0, ge=0, le=10_000_000, description="Co-applicant monthly income, rupees."
    )
    loan_amount: float = Field(
        gt=0, le=100_000, description="Requested amount, thousands of rupees."
    )
    loan_term_months: int = Field(gt=0, le=600, description="Repayment term in months.")
    credit_history: int | None = Field(
        default=None, ge=0, le=1, description="1 meets guidelines, 0 does not, null unknown."
    )
    employment_status: Literal["Salaried", "Self_Employed"]
    marital_status: Literal["Yes", "No"]
    dependents: Literal["0", "1", "2", "3+"]
    education: Literal["Graduate", "Not Graduate"]
    property_area: Literal["Urban", "Semiurban", "Rural"]

    def to_model_input(self) -> dict[str, Any]:
        """Rename fields to the dataset column names the model pipeline expects."""
        return {FIELD_TO_COLUMN[name]: value for name, value in self.model_dump().items()}


class Reason(BaseModel):
    """One input that pushed the predicted risk up or down, from SHAP."""

    feature: str
    label: str
    value: str
    direction: Literal["increases_risk", "decreases_risk"]
    contribution: float = Field(description="SHAP value in log-odds of high risk.")
    text: str


class UnusualInput(BaseModel):
    """An input outside the range the model saw for most training applicants."""

    feature: str
    label: str
    value: str
    typical_range: list[str] = Field(min_length=2, max_length=2)
    text: str


class Prediction(BaseModel):
    """Decision, calibrated probabilities, affordability ratios and reasons."""

    decision: Literal["approve", "reject"]
    approved: bool
    risk_probability: float
    approval_probability: float
    threshold: float = Field(description="Reject when risk_probability is at least this value.")
    emi: float = Field(description="Principal-only monthly instalment, rupees.")
    dti: float = Field(description="EMI divided by total monthly income.")
    lti: float = Field(description="Loan divided by total annual income.")
    reasons: list[Reason]
    contributions: list[Reason] = Field(
        default_factory=list, description="Every input's SHAP contribution, largest first."
    )
    unusual_inputs: list[UnusualInput] = Field(
        default_factory=list,
        description="Inputs outside the 1st to 99th percentile of training applicants.",
    )


class BatchRequest(BaseModel):
    """Up to 1,000 applications scored in one call."""

    model_config = ConfigDict(extra="forbid")

    applicants: list[Applicant] = Field(min_length=1, max_length=1000)


class DriftFeature(BaseModel):
    """Population stability of one input in the batch against training."""

    feature: str
    label: str
    psi: float
    level: Literal["stable", "moderate shift", "major shift"]


class DriftReport(BaseModel):
    """Whether the batch looks like the training applicants, input by input."""

    checked: bool
    rows: int
    detail: str
    features: list[DriftFeature] = Field(default_factory=list)


class BatchResponse(BaseModel):
    """Predictions in request order, with counts and a drift check of the batch."""

    predictions: list[Prediction]
    approved_count: int
    rejected_count: int
    drift: DriftReport


class RecourseChange(BaseModel):
    """One input to change, from its current value to the suggested one."""

    feature: str
    label: str
    current: float | None
    suggested: float
    text: str


class RecourseOption(BaseModel):
    """A set of changes that the model would approve."""

    changes: list[RecourseChange]
    approval_probability: float
    text: str


class RecourseResponse(BaseModel):
    """The smallest changes the applicant controls that turn a rejection into an approval."""

    already_approved: bool
    detail: str
    options: list[RecourseOption]


class Health(BaseModel):
    """Service status and the identity of the loaded model."""

    status: Literal["ok", "unavailable"]
    model_loaded: bool
    model_name: str | None = None
    threshold: float | None = None
    version: str
    detail: str | None = None
