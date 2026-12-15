"""
Student Dropout Risk API.

Routes are thin: they validate the request (schemas.py), call the model
service (ML/src), and shape errors. All ML logic lives in the service.

Start from the repository root:
    uvicorn ML.API.main:app --reload
"""

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse


# ============================================================
# PROJECT PATHS
# ============================================================

# Project root = ML/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Allow Python to import the model service and pipeline from ML/src/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import model_service  # noqa: E402
from model_service import InvalidStudentData  # noqa: E402
from student_risk import assess_student  # noqa: E402

from .config import API_VERSION, cors_origins  # noqa: E402
from .schemas import (  # noqa: E402
    ErrorResponse,
    HealthResponse,
    PredictionResponse,
    StudentData,
)


logger = logging.getLogger("student_root.api")


class ModelUnavailable(Exception):
    """The model artifacts could not be loaded."""


# ============================================================
# MODEL LOADING (once per process)
# ============================================================

def get_artifacts():
    """
    Dependency: the loaded model artifacts.

    load_artifacts() is cached, so the model is read from disk once per
    process (at startup, see lifespan). If loading failed, each request
    retries and gets a 503 until the artifacts are fixed.
    """

    try:
        return model_service.load_artifacts()
    except Exception as exc:
        logger.exception("Model artifacts could not be loaded")
        raise ModelUnavailable() from exc


@asynccontextmanager
async def lifespan(app):
    try:
        artifacts = model_service.load_artifacts()
        logger.info("Loaded model version %s", artifacts.version)
    except Exception:
        # Start anyway so that / reports the problem; prediction routes return 503.
        logger.exception("Model artifacts could not be loaded at startup")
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
    return _error(503, "model_unavailable", "The prediction model is not available. Try again later.")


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
    try:
        artifacts = model_service.load_artifacts()
    except Exception:
        logger.exception("Health check: model artifacts could not be loaded")
        return JSONResponse(
            status_code=503,
            content={**body, "status": "unavailable", "model_loaded": False, "model_version": None},
        )

    return {**body, "status": "healthy", "model_loaded": True, "model_version": artifacts.version}


@app.get("/model-info", responses=ERROR_RESPONSES)
def model_info(artifacts=Depends(get_artifacts)):
    """Model version, inputs and valid values, risk-band definitions and recorded evaluation figures."""

    return model_service.describe_model(artifacts)


@app.post("/predict", response_model=PredictionResponse, responses=ERROR_RESPONSES)
def predict_student(student: StudentData, artifacts=Depends(get_artifacts)):
    """Risk estimate, relative percentile, risk band, contributing factors and recommendations."""

    return assess_student(student.model_dump())
