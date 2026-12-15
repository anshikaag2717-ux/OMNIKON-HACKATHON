"""
Student Dropout Risk API.

Routes are thin: they validate the request (schemas.py), call the model
service (ML/src), and shape errors. All ML logic lives in the service.

Start from the repository root:
    uvicorn ML.API.main:app --reload
"""

import logging
import math
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError


# ============================================================
# PROJECT PATHS
# ============================================================

# Project root = ML/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Allow Python to import the model service and pipeline from ML/src/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import model_service  # noqa: E402
from model_service import InvalidStudentData, MetadataError  # noqa: E402
from student_risk import assess_student  # noqa: E402

from .config import API_VERSION, configure_logging, cors_origins  # noqa: E402
from .model_state import ModelProvider  # noqa: E402

# Before anything else logs, so every application message is formatted.
configure_logging()
logger = logging.getLogger("student_root.api")

try:
    # The request schema is generated from feature_metadata.json at import,
    # so the API cannot start without that file (unlike the model file, see
    # ModelProvider).
    from .schemas import (  # noqa: E402
        ErrorResponse,
        EvaluationSummary,
        HealthResponse,
        ModelInfoResponse,
        PredictionResponse,
        StudentData,
    )
except MetadataError as exc:
    logger.critical("Cannot start the API: %s", exc)
    raise


class ModelUnavailable(Exception):
    """The model artifacts are not loaded (yet, or after a failure)."""

    def __init__(self, retry_after):
        super().__init__()
        self.retry_after = retry_after


# load_artifacts is looked up at call time (not bound here) so that tests can
# substitute it; ModelProvider adds the retry limit and logging.
model_provider = ModelProvider(loader=lambda: model_service.load_artifacts())


# ============================================================
# MODEL LOADING (once per process)
# ============================================================

def _retry_after():
    return str(max(1, math.ceil(model_provider.seconds_until_retry())))


def get_artifacts():
    """
    Dependency: the loaded model artifacts, loaded once per process (at
    startup, see lifespan). While they are unavailable, raises
    ModelUnavailable (HTTP 503); ModelProvider retries at most every 30 s.
    """

    artifacts = model_provider.get()
    if artifacts is None:
        raise ModelUnavailable(_retry_after())
    return artifacts


@asynccontextmanager
async def lifespan(app):
    # Start even if this fails, so that / reports the problem; the failure
    # itself is logged by ModelProvider.
    model_provider.get()
    yield


# ============================================================
# CREATE FASTAPI APP
# ============================================================

app = FastAPI(
    title="Student Dropout Risk API",
    description=(
        "Advisor-facing dropout-risk estimates from a Logistic Regression model trained on a "
        "benchmark dataset. Estimates are decision support, not decisions about students."
    ),
    version=API_VERSION,
    lifespan=lifespan,
)

ERROR_RESPONSES = {
    422: {"model": ErrorResponse, "description": "Invalid input"},
    500: {"model": ErrorResponse, "description": "Unexpected server error"},
    503: {"model": ErrorResponse, "description": "Model not available"},
}


# ============================================================
# ERRORS
# ============================================================

def _error(status, error, message, detail=()):
    return JSONResponse(
        status_code=status,
        content={"error": error, "message": message, "detail": list(detail)},
    )


def _field_name(loc):
    parts = [str(p) for p in loc]
    if parts and parts[0] == "body":
        parts = parts[1:]
    return ".".join(parts) or None


def _message(err):
    if err["type"] == "extra_forbidden":
        return "Unknown field: not an input of this API (see GET /model-info for accepted fields)."
    if err["type"] == "missing":
        return "Field required."
    return err["msg"] + "."


@app.exception_handler(RequestValidationError)
async def request_validation_error(request: Request, exc: RequestValidationError):
    # Input values are deliberately not echoed back or logged (they describe a student).
    detail = [
        {"field": None, "message": "The request body is not valid JSON.", "type": err["type"]}
        if err["type"] == "json_invalid"
        else {"field": _field_name(err["loc"]), "message": _message(err), "type": err["type"]}
        for err in exc.errors()
    ]
    return _error(422, "invalid_input", f"The request has {len(detail)} invalid field(s).", detail)


@app.exception_handler(InvalidStudentData)
async def invalid_student_data(request: Request, exc: InvalidStudentData):
    # Normally unreachable (the schema enforces the same rules); kept so that
    # service-level validation can never surface as a 500.
    return _error(422, "invalid_input", f"The request has {len(exc.field_errors)} invalid field(s).",
                  exc.field_errors)


@app.exception_handler(ModelUnavailable)
async def model_unavailable(request: Request, exc: ModelUnavailable):
    response = _error(503, "model_unavailable", "The prediction model is not available. Try again later.")
    response.headers["Retry-After"] = exc.retry_after
    return response


@app.middleware("http")
async def unexpected_errors(request: Request, call_next):
    # Registered before CORS, so CORS stays the outer layer and even a 500
    # carries CORS headers. The traceback goes to the server log only.
    try:
        return await call_next(request)
    except Exception:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return _error(500, "internal_error", "An unexpected error occurred.")


app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
    allow_credentials=False,
)


# ============================================================
# ROUTES
# ============================================================

@app.get("/", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
def root():
    """Health check: is the API up and is the model loaded?"""

    body = {"message": "Student Dropout Risk API is running", "api_version": API_VERSION}
    artifacts = model_provider.get()
    if artifacts is None:
        return JSONResponse(
            status_code=503,
            content={**body, "status": "unavailable", "model_loaded": False, "model_version": None},
            headers={"Retry-After": _retry_after()},
        )

    return {**body, "status": "healthy", "model_loaded": True, "model_version": artifacts.version}


_evaluation_warning_logged = False


def _checked_evaluation(evaluation):
    """The optional evaluation summary if it matches its schema, otherwise None (logged)."""

    if evaluation is None:
        return None
    try:
        EvaluationSummary.model_validate(evaluation)
    except ValidationError as exc:
        global _evaluation_warning_logged
        if not _evaluation_warning_logged:  # the summary is cached, so the problem cannot change
            _evaluation_warning_logged = True
            logger.warning("Evaluation report does not match the expected structure (%d problem(s)); "
                           "/model-info returns evaluation: null", exc.error_count())
        return None
    return evaluation


@app.get("/model-info", response_model=ModelInfoResponse, responses=ERROR_RESPONSES)
def model_info(artifacts=Depends(get_artifacts)):
    """Model version, inputs and valid values, risk-band definitions and recorded evaluation figures."""

    info = model_service.describe_model(artifacts)
    return {**info, "evaluation": _checked_evaluation(info["evaluation"])}


@app.post("/predict", response_model=PredictionResponse, responses=ERROR_RESPONSES)
def predict_student(student: StudentData, artifacts=Depends(get_artifacts)):
    """Risk estimate, relative percentile, risk band, contributing factors and recommendations."""

    return assess_student(student.model_dump())
