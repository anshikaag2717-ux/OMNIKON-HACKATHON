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
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.routing import Match
from pydantic import ValidationError
from sqlalchemy.orm import Session
from sqlalchemy.exc import DataError, DBAPIError, InterfaceError, OperationalError, ProgrammingError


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
from .db import database  # noqa: E402
from .db import assessments as assessment_repository  # noqa: E402
from .db.assessments import AssessmentNotFound  # noqa: E402
from .db.interventions import (  # noqa: E402
    AssessmentNotForStudent, InterventionClosed, InterventionNotFound, InvalidTransition,
)
from .db.database import get_db  # noqa: E402
from .db.students import DuplicateStudentCode, StudentHasHistory, StudentNotFound  # noqa: E402
from .model_state import ModelProvider  # noqa: E402
from .query import NO_QUERY_PARAMETERS  # noqa: E402

# Before anything else logs, so every application message is formatted.
configure_logging()
logger = logging.getLogger("student_root.api")

try:
    # The request schema is generated from feature_metadata.json at import,
    # so the API cannot start without that file (unlike the model file, see
    # ModelProvider).
    from .schemas import (  # noqa: E402
        ASSESSMENT_NOTE,
        AssessmentCreated,
        ErrorResponse,
        EvaluationSummary,
        HealthResponse,
        ModelInfoResponse,
        PredictionResponse,
        StudentData,
    )
    from .students import router as students_router  # noqa: E402  (uses the same schemas)
    from .assessments import router as assessments_router  # noqa: E402
    from .interventions import router as interventions_router  # noqa: E402
    from .dashboard import router as dashboard_router  # noqa: E402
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
    database.dispose_engine()     # close pooled database connections (no-op if never used)


# ============================================================
# CREATE FASTAPI APP
# ============================================================

app = FastAPI(
    title="Student Dropout Risk API",
    description=(
        "Advisor-facing dropout-risk estimates from a Logistic Regression model trained on a "
        "benchmark dataset. Estimates are decision support, not decisions about students.\n\n"
        "**Demo only: there is no authentication.** Anyone who can reach this API can read, create "
        "and change every student, assessment and intervention. Use synthetic data only; never "
        "enter real student information. CORS settings limit which browser pages may read "
        "responses; they are not access control."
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
    if parts and parts[0] in ("body", "path", "query"):
        parts = parts[1:]
    return ".".join(parts) or None


def _message(err, path):
    if err["type"] == "extra_forbidden":
        if path.startswith("/predict"):
            return "Unknown field: not an input of this API (see GET /model-info for accepted fields)."
        return "Unknown field: not accepted by this endpoint (see /docs for accepted fields)."
    if err["type"] == "missing":
        return "Field required."
    return err["msg"] + "."


@app.exception_handler(RequestValidationError)
async def request_validation_error(request: Request, exc: RequestValidationError):
    # Input values are deliberately not echoed back or logged (they describe a student).
    detail = [
        {"field": None, "message": "The request body is not valid JSON.", "type": err["type"]}
        if err["type"] == "json_invalid"
        else {"field": _field_name(err["loc"]), "message": _message(err, request.url.path), "type": err["type"]}
        for err in exc.errors()
    ]
    return _error(422, "invalid_input", f"The request has {len(detail)} invalid field(s).", detail)


_HTTP_METHODS = ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS")


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    # Errors raised by the framework itself (no route for the path, method not
    # supported) get the same body as every other error. Headers are kept.
    if exc.status_code == 404:
        response = _error(404, "not_found", "No endpoint at this path (see /docs).")
    elif exc.status_code == 405:
        response = _error(405, "method_not_allowed",
                          "This method is not supported for this path; the Allow header lists the methods that are.")
    elif exc.status_code < 500:
        response = _error(exc.status_code, "invalid_input", "The request could not be processed.")
    else:
        response = _error(exc.status_code, "internal_error", "Unexpected server error.")
    for name, value in (exc.headers or {}).items():
        response.headers[name] = value
    if exc.status_code == 405:
        # Starlette's Allow lists only the first route that matched the path,
        # but a path can have one route per method (GET and PATCH
        # /interventions/{id}): ask every route which methods match in full.
        # Each probe gets its own copy of FastAPI's per-request scope data,
        # which matching writes to, so the real request scope is never touched.
        methods = [method for method in _HTTP_METHODS
                   if any(route.matches({**request.scope, "method": method,
                                         "fastapi": dict(request.scope.get("fastapi", {}))})[0] == Match.FULL
                          for route in request.app.router.routes)]
        if methods:
            response.headers["Allow"] = ", ".join(methods)
    return response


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


@app.exception_handler(StudentNotFound)
async def student_not_found(request: Request, exc: StudentNotFound):
    return _error(404, "not_found", "Student not found.",
                  [{"field": "student_id", "message": "No student has this id.", "type": "not_found"}])


@app.exception_handler(AssessmentNotFound)
async def assessment_not_found(request: Request, exc: AssessmentNotFound):
    return _error(404, "not_found", "Assessment not found.",
                  [{"field": "assessment_id", "message": "No assessment has this id.", "type": "not_found"}])


@app.exception_handler(InterventionNotFound)
async def intervention_not_found(request: Request, exc: InterventionNotFound):
    return _error(404, "not_found", "Intervention not found.",
                  [{"field": "intervention_id", "message": "No intervention has this id.", "type": "not_found"}])


@app.exception_handler(AssessmentNotForStudent)
async def assessment_not_for_student(request: Request, exc: AssessmentNotForStudent):
    # One answer for "no such assessment" and "another student's assessment",
    # so the response does not reveal other students' assessment ids.
    return _error(422, "invalid_input", "The request has 1 invalid field(s).",
                  [{"field": "assessment_id", "message": "No assessment with this id belongs to this student.",
                    "type": "assessment_not_for_student"}])


@app.exception_handler(InvalidTransition)
async def invalid_transition(request: Request, exc: InvalidTransition):
    if exc.current in ("completed", "cancelled"):
        reason = (f"A {exc.current} intervention is closed and cannot be reopened; "
                  "create a new intervention instead.")
    else:
        reason = "Status moves forward only: planned -> in_progress -> completed or cancelled."
    return _error(409, "conflict", f"Cannot change status from {exc.current} to {exc.requested}. {reason}",
                  [{"field": "status", "message": "Status change not allowed.", "type": "invalid_transition"}])


@app.exception_handler(InterventionClosed)
async def intervention_closed(request: Request, exc: InterventionClosed):
    return _error(
        409, "conflict",
        f"The intervention is {exc.status}: only outcome_notes can be changed (and not removed).",
        [{"field": field, "message": "Cannot be changed on a closed intervention.", "type": "intervention_closed"}
         for field in exc.fields],
    )


@app.exception_handler(DuplicateStudentCode)
async def duplicate_student_code(request: Request, exc: DuplicateStudentCode):
    return _error(409, "conflict", "A student with this student_code already exists.",
                  [{"field": "student_code", "message": "Already used by another student.", "type": "duplicate"}])


@app.exception_handler(StudentHasHistory)
async def student_has_history(request: Request, exc: StudentHasHistory):
    return _error(
        409, "conflict",
        f"The student has {exc.assessments} risk assessment(s) and {exc.interventions} intervention(s). "
        "Deleting the student would delete that history, so the request was refused.",
        [{"field": "student_id", "message": "Student has related records.", "type": "has_history"}],
    )


# ------------------------------------------------------------
# Logging database errors safely
# ------------------------------------------------------------
# The driver's error text can quote student data: PostgreSQL's DETAIL for a
# check violation is "Failing row contains (..., <code>, <name>, ...)". So
# database errors are never logged with their message. The log gets a summary
# (error class, SQLSTATE, table, column, constraint: schema names, not data)
# and the traceback's code locations without any exception message.

def _exception_chain(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)


def _is_database_error(exc):
    # SQLAlchemy's wrapper, or a driver (psycopg) error, which carries a SQLSTATE.
    return isinstance(exc, DBAPIError) or hasattr(exc, "sqlstate")


def _database_error_in(exc):
    return next((e for e in _exception_chain(exc) if _is_database_error(e)), None)


def _database_error_summary(exc):
    orig = getattr(exc, "orig", None) or exc
    diag = getattr(orig, "diag", None)
    name = type(exc).__name__ if orig is exc else f"{type(exc).__name__}/{type(orig).__name__}"
    fields = [("sqlstate", getattr(orig, "sqlstate", None)), ("table", getattr(diag, "table_name", None)),
              ("column", getattr(diag, "column_name", None)), ("constraint", getattr(diag, "constraint_name", None))]
    return " ".join([name] + [f"{label}={value}" for label, value in fields if value])


def _traceback_without_messages(exc):
    parts = []
    for link in reversed(list(_exception_chain(exc))):          # oldest cause first, like Python
        parts.append(f"{type(link).__module__}.{type(link).__qualname__} (message not logged) at:\n")
        parts.extend(traceback.format_tb(link.__traceback__))
    return "".join(parts)


def _route_path(request):
    # The route template (/students/{student_id}/assess), not the concrete URL:
    # ids in the URL identify a student, and the template says enough to debug.
    route = request.scope.get("route")
    return getattr(route, "path", None) or request.url.path


def _log_database_error(level, what, request, exc, with_traceback=True):
    summary = _database_error_summary(_database_error_in(exc) or exc)
    if with_traceback:
        logger.log(level, "%s on %s %s: %s\n%s", what, request.method, _route_path(request), summary,
                   _traceback_without_messages(exc))
    else:
        logger.log(level, "%s on %s %s: %s", what, request.method, _route_path(request), summary)


@app.exception_handler(DataError)
async def database_rejected_value(request: Request, exc: DataError):
    # A value passed validation but PostgreSQL cannot store or compare it.
    # Validation should prevent this; the cause is logged, not returned.
    _log_database_error(logging.WARNING, "Database rejected a value", request, exc, with_traceback=False)
    return _error(422, "invalid_input", "A value in the request cannot be stored by the database.")


@app.exception_handler(database.DatabaseConfigError)
async def database_not_configured(request: Request, exc: database.DatabaseConfigError):
    logger.error("Database not configured: %s", exc)
    return _error(503, "database_unavailable", "The database is not available. Try again later.")


# PostgreSQL errors that mean "the data is temporarily busy": the database is
# working, PostgreSQL rolled the transaction back, and the same request can be
# repeated. Every route commits once, at the end, so nothing was changed.
#   55P03 lock_not_available     waited longer than lock_timeout (database.LOCK_TIMEOUT_MS)
#   40P01 deadlock_detected      two transactions waited for each other; this one was chosen to abort
#   40001 serialization_failure  a concurrent change made this transaction's snapshot invalid
# The cause may be another API request, a migration, or manual maintenance, so
# the message does not name one.
_BUSY = {
    "55P03": "Database lock wait timed out",
    "40P01": "Database deadlock detected",
    "40001": "Database serialization failure",
}
BUSY_MESSAGE = ("The operation could not be completed because the data is temporarily busy. "
                "Nothing was changed; try again shortly.")

# 57014 query_canceled: a statement was cancelled before it finished, by a
# statement_timeout an operator configured or by an administrator. Not
# necessarily contention, so it is reported separately and without
# Retry-After (when a retry would help is unknown).
_CANCELLED = "57014"
CANCELLED_MESSAGE = ("The database cancelled the operation before it finished (for example, because it "
                     "exceeded a configured time limit). Nothing was changed; try again later.")


def _busy_retry_after():
    # Advisory only: derived from the API's default lock timeout, not from
    # whatever timeout an operator may have configured in PostgreSQL.
    return str(max(1, math.ceil(database.LOCK_TIMEOUT_MS / 1000)))


@app.exception_handler(OperationalError)
@app.exception_handler(InterfaceError)
async def database_unreachable(request: Request, exc):
    sqlstate = getattr(getattr(exc, "orig", None), "sqlstate", None)
    if sqlstate in _BUSY:
        # Expected under contention, not an outage: a warning, without a traceback.
        _log_database_error(logging.WARNING, _BUSY[sqlstate], request, exc, with_traceback=False)
        response = _error(503, "database_busy", BUSY_MESSAGE)
        response.headers["Retry-After"] = _busy_retry_after()
        return response
    if sqlstate == _CANCELLED:
        _log_database_error(logging.WARNING, "Database statement cancelled", request, exc, with_traceback=False)
        return _error(503, "database_cancelled", CANCELLED_MESSAGE)
    _log_database_error(logging.ERROR, "Database unavailable", request, exc)
    return _error(503, "database_unavailable", "The database is not available. Try again later.")


# PostgreSQL error codes meaning the tables/columns the code expects are not
# there: the migrations were not applied (or are behind the code).
_SCHEMA_MISSING = {"42P01": "undefined_table", "42703": "undefined_column"}


@app.exception_handler(ProgrammingError)
async def database_programming_error(request: Request, exc: ProgrammingError):
    sqlstate = getattr(exc.orig, "sqlstate", None)
    if sqlstate in _SCHEMA_MISSING:
        logger.error("Database schema missing or out of date on %s %s (%s): run 'alembic upgrade head' "
                     "from ML/", request.method, _route_path(request), _SCHEMA_MISSING[sqlstate])
        return _error(503, "database_unavailable", "The database is not available. Try again later.")
    # Any other ProgrammingError is a bug in our SQL: same as an unexpected error.
    _log_database_error(logging.ERROR, "Unhandled database error", request, exc)
    return _error(500, "internal_error", "An unexpected error occurred.")


@app.middleware("http")
async def unexpected_errors(request: Request, call_next):
    # Registered before CORS, so CORS stays the outer layer and even a 500
    # carries CORS headers. The traceback goes to the server log only.
    try:
        return await call_next(request)
    except Exception as exc:
        if _database_error_in(exc) is not None:
            _log_database_error(logging.ERROR, "Unhandled database error", request, exc)
        else:
            logger.exception("Unhandled error on %s %s", request.method, _route_path(request))
        return _error(500, "internal_error", "An unexpected error occurred.")


app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
    allow_credentials=False,
)


# ============================================================
# ROUTES
# ============================================================

@app.get("/", dependencies=NO_QUERY_PARAMETERS, response_model=HealthResponse, responses={503: {"model": HealthResponse}})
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


@app.get("/model-info", dependencies=NO_QUERY_PARAMETERS, response_model=ModelInfoResponse, responses=ERROR_RESPONSES)
def model_info(artifacts=Depends(get_artifacts)):
    """Model version, inputs and valid values, risk-band definitions and recorded evaluation figures."""

    info = model_service.describe_model(artifacts)
    return {**info, "evaluation": _checked_evaluation(info["evaluation"])}


@app.post("/predict", dependencies=NO_QUERY_PARAMETERS, response_model=PredictionResponse, responses=ERROR_RESPONSES)
def predict_student(student: StudentData, artifacts=Depends(get_artifacts)):
    """Risk estimate, relative percentile, risk band, contributing factors and recommendations."""

    return assess_student(student.model_dump())


ASSESS_RESPONSES = {
    404: {"model": ErrorResponse, "description": "Student not found"},
    422: {"model": ErrorResponse, "description": "Invalid input"},
    500: {"model": ErrorResponse, "description": "Unexpected server error"},
    503: {"model": ErrorResponse, "description": "Model or database not available, data temporarily busy, or operation cancelled"},
}


@app.post("/students/{student_id}/assess", dependencies=NO_QUERY_PARAMETERS, status_code=201,
          response_model=AssessmentCreated, responses=ASSESS_RESPONSES, tags=["assessments"])
def assess_and_store(student_id: uuid.UUID, student: StudentData, response: Response,
                     artifacts=Depends(get_artifacts), db: Session = Depends(get_db)):
    """
    Score a stored student with the same inputs and rules as POST /predict and
    save the result as a new assessment. The response is sent only after the
    assessment is committed; nothing is saved if anything fails. Earlier
    assessments are never changed, and no intervention is created.
    """

    # 404 before the model runs; the lock keeps the student from being
    # deleted until the assessment is committed.
    assessment_repository.lock_student(db, student_id)
    result = assess_student(student.model_dump())          # the only model call
    saved = assessment_repository.create_assessment(db, student_id, result)   # commits
    response.headers["Location"] = f"/assessments/{saved.id}"
    return {**result, "assessment_id": saved.id, "student_id": saved.student_id,
            "assessment_date": saved.assessment_date, "assessment_note": ASSESSMENT_NOTE}


app.include_router(students_router)
app.include_router(assessments_router)
app.include_router(interventions_router)
app.include_router(dashboard_router)
