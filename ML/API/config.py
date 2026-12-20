"""
API settings, read from environment variables.

STUDENT_ROOT_CORS_ORIGINS
    Comma-separated list of browser origins allowed to call the API, e.g.
    "https://advisor.example.edu,http://localhost:5173".
    Default (unset or empty): the local Vite dev server only,
    http://localhost:5173 and http://127.0.0.1:5173.
    "*" (any origin) is accepted only if set explicitly, and is logged as a
    warning; it is never the default.

STUDENT_ROOT_LOG_LEVEL
    DEBUG, INFO (default), WARNING, ERROR or CRITICAL. Applies to the
    application's own loggers ("student_root.*"), not to Uvicorn's.
"""

import logging
import os
import sys

logger = logging.getLogger("student_root.api")

LOG_LEVEL_ENV_VAR = "STUDENT_ROOT_LOG_LEVEL"
LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"
APP_LOGGER = "student_root"

API_VERSION = "2.0.0"

CORS_ENV_VAR = "STUDENT_ROOT_CORS_ORIGINS"
DEFAULT_CORS_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")


def cors_origins(environ=None):
    """Allowed CORS origins. Raises ValueError for a malformed origin (fail at startup, not per request)."""

    environ = os.environ if environ is None else environ
    raw = environ.get(CORS_ENV_VAR, "")

    origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
    if not origins:
        return list(DEFAULT_CORS_ORIGINS)

    for origin in origins:
        if origin == "*":
            logger.warning("%s allows any origin ('*'); do not use this in production.", CORS_ENV_VAR)
        elif not origin.startswith(("http://", "https://")):
            raise ValueError(
                f"{CORS_ENV_VAR}: '{origin}' is not an origin; use scheme://host[:port], "
                "e.g. http://localhost:5173"
            )

    return origins


def configure_logging(environ=None, stream=None):
    """
    Give the application's loggers ("student_root.*") one handler that writes
    timestamp, level, logger name and message (plus the traceback for
    logger.exception) to stderr.

    Idempotent: calling it again replaces nothing and adds no second handler.
    The "student_root" logger does not propagate to the root logger, so a
    root handler configured elsewhere (e.g. a custom Uvicorn log config)
    cannot print the same record twice. Returns the configured logger.
    """

    environ = os.environ if environ is None else environ
    name = environ.get(LOG_LEVEL_ENV_VAR, "INFO").strip().upper() or "INFO"
    level = logging.getLevelNamesMapping().get(name)
    if level is None:
        raise ValueError(f"{LOG_LEVEL_ENV_VAR}: '{name}' is not a log level; use DEBUG, INFO, WARNING, ERROR or CRITICAL")

    app_logger = logging.getLogger(APP_LOGGER)
    app_logger.setLevel(level)
    app_logger.propagate = False

    if not any(getattr(h, "_student_root", False) for h in app_logger.handlers):
        handler = logging.StreamHandler(stream or sys.stderr)
        handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT))
        handler._student_root = True
        app_logger.addHandler(handler)

    return app_logger
