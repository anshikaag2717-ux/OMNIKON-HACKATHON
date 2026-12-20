"""
Shared query-string rules.

FastAPI keeps only the last value of a parameter that appears more than once
(?status=completed&status=planned filters by planned), silently. The list
endpoints take one value per parameter, so a repeated parameter is refused
with the usual 422 body instead of being half-ignored.

FastAPI also ignores query parameters a route does not declare. The list
endpoints reject unknown ones through their parameter models (extra="forbid");
every other route takes no query parameters and lists NO_QUERY_PARAMETERS in
its dependencies, an empty parameter model with extra="forbid". Because it is
a parameter model rather than a check that raises, FastAPI reports its errors
together with the body's (every problem at once), and a dependency that fails
first, such as the model being unavailable (503), still wins.
"""

from collections import Counter
from typing import Annotated

from fastapi import Depends, Query, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict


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


class NoQueryParameters(BaseModel):
    """Query parameters of a route that takes none: any parameter is unknown."""

    model_config = ConfigDict(extra="forbid")


def no_query_parameters(_: Annotated[NoQueryParameters, Query()]) -> None:
    """Route dependency: 422 extra_forbidden for each query parameter (names only, never values)."""


NO_QUERY_PARAMETERS = [Depends(no_query_parameters)]   # for every route without query parameters
