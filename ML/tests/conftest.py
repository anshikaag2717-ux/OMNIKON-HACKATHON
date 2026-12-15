"""
Test setup: make ML/ (for train.py) and ML/src/ (for the prediction modules,
which import each other by bare name) importable, the same way ML/API/main.py
does at runtime.
"""

import sys
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent.parent

for path in (ML_DIR, ML_DIR / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "postgres: needs a real PostgreSQL server (TEST_DATABASE_URL); skipped, with the reason "
        "shown, when it is not configured. Select with -m postgres, exclude with -m 'not postgres'.",
    )
