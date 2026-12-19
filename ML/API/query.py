"""
Shared query-string rules for the list endpoints.

FastAPI keeps only the last value of a parameter that appears more than once
(?status=completed&status=planned filters by planned), silently. The list
endpoints take one value per parameter, so a repeated parameter is refused
with the usual 422 body instead of being half-ignored.
"""

from collections import Counter

from fastapi import Request
from fastapi.exceptions import RequestValidationError


def reject_repeated_query_parameters(request: Request):
    """Route dependency: 422 if any query parameter is given more than once."""

    counts = Counter(name for name, _ in request.query_params.multi_items())
    repeated = sorted(name for name, n in counts.items() if n > 1)
    if repeated:
        # Only the parameter names are reported, never their values.
        raise RequestValidationError([
            {"type": "duplicate_parameter", "loc": ("query", name), "input": None,
             "msg": "Query parameter given more than once; send it once"}
            for name in repeated
        ])
