"""
API settings, read from environment variables.

STUDENT_ROOT_CORS_ORIGINS
    Comma-separated list of browser origins allowed to call the API, e.g.
    "https://advisor.example.edu,http://localhost:5173".
    Default (unset or empty): the local Vite dev server only,
    http://localhost:5173 and http://127.0.0.1:5173.
    "*" (any origin) is accepted only if set explicitly, and is logged as a
    warning; it is never the default.
"""

import logging
import os

logger = logging.getLogger("student_root.api")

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
