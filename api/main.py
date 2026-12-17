import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.schemas import (
    Applicant,
    BatchRequest,
    BatchResponse,
    DriftReport,
    Health,
    Prediction,
    RecourseResponse,
)
from loan_predictor import __version__
from loan_predictor.decision_log import log_decisions_if_enabled
from loan_predictor.drift import drift_report
from loan_predictor.predict import load_model_bundle, predict_applicant, predict_applicants
from loan_predictor.recourse import recourse_options

LOGGER = logging.getLogger("loan_predictor.api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model at start-up so the first request is not slow."""
    try:
        load_model_bundle()
    except FileNotFoundError as error:
        LOGGER.warning("Starting without a model: %s", error)
    yield


app = FastAPI(
    title="Loan Approval Predictor API",
    version=__version__,
    description="Calibrated, cost-aware loan risk predictions with SHAP reasons.",
    lifespan=lifespan,
)


def get_bundle() -> dict[str, Any]:
    """Dependency returning the loaded model, or 503 if none has been trained."""
    try:
        return load_model_bundle()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


ModelBundle = Annotated[dict[str, Any], Depends(get_bundle)]


def readable_location(location: tuple[Any, ...]) -> str:
    """Turn a Pydantic error location such as ('body', 'applicants', 0, 'loan_amount') into text."""
    return ".".join(str(part) for part in location if part != "body") or "body"


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, error: RequestValidationError) -> JSONResponse:
    """Return every invalid field with a plain message in one response."""
    errors = [
        {"field": readable_location(item["loc"]), "message": item["msg"]} for item in error.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={"detail": "Request validation failed.", "errors": errors},
    )


@app.get("/health", response_model=Health)
def health() -> JSONResponse:
    """Report whether a model is loaded; 503 when the service cannot predict."""
    try:
        bundle = load_model_bundle()
    except FileNotFoundError as error:
        body = Health(
            status="unavailable", model_loaded=False, version=__version__, detail=str(error)
        )
        return JSONResponse(status_code=503, content=body.model_dump())
    body = Health(
        status="ok",
        model_loaded=True,
        model_name=bundle["model_name"],
        threshold=bundle["threshold"],
        version=__version__,
    )
    return JSONResponse(status_code=200, content=body.model_dump())


@app.post("/predict", response_model=Prediction)
def predict(applicant: Applicant, bundle: ModelBundle) -> Prediction:
    """Score one application and explain the decision."""
    inputs = applicant.to_model_input()
    result = predict_applicant(inputs, bundle)
    log_decisions_if_enabled(pd.DataFrame([inputs]), [result], bundle)
    return Prediction(**result)


@app.post("/recourse", response_model=RecourseResponse)
def recourse(applicant: Applicant, bundle: ModelBundle) -> RecourseResponse:
    """For a rejected applicant, the smallest changes they control that the model would approve."""
    return RecourseResponse(**recourse_options(applicant.to_model_input(), bundle))


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(request: BatchRequest, bundle: ModelBundle) -> BatchResponse:
    """Score many applications in one call; results keep the request order."""
    frame = pd.DataFrame([applicant.to_model_input() for applicant in request.applicants])
    results = predict_applicants(frame, bundle)
    log_decisions_if_enabled(frame, results, bundle)
    predictions = [Prediction(**result) for result in results]
    approved = sum(prediction.approved for prediction in predictions)
    return BatchResponse(
        predictions=predictions,
        approved_count=approved,
        rejected_count=len(predictions) - approved,
        drift=DriftReport(**drift_report(frame, bundle.get("reference_distribution", {}))),
    )
