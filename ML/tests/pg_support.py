"""
Shared setup for the PostgreSQL integration tests (test_db_postgres.py,
test_students_postgres.py). Not a test module.

* require_test_database(): call at module level. Skips the module (with the
  reason shown) if TEST_DATABASE_URL is unset; refuses a database whose name
  does not contain "test", because its schema is dropped and rebuilt.
* migrated_engine(): engine for a freshly migrated test database (Alembic,
  never create_all); fails, not skips, if the server is unreachable.
* rolled_back_session(): a session whose work is always rolled back, even if
  the code under test commits (commits become savepoint releases).
"""

from contextlib import contextmanager

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from API.db import database

from conftest import ML_DIR


def require_test_database():
    raw = database.get_setting(database.TEST_DATABASE_URL_ENV)
    if raw is None:
        pytest.skip(
            "TEST_DATABASE_URL is not set: PostgreSQL integration tests were NOT run "
            "(see ML/.env.example).",
            allow_module_level=True,
        )
    url = database.normalise_database_url(raw, database.TEST_DATABASE_URL_ENV)
    if "test" not in url.database.lower():
        raise RuntimeError(
            f"TEST_DATABASE_URL points at database '{url.database}'. These tests drop and recreate "
            "its schema, so its name must contain 'test'."
        )
    return url


def alembic_config(url):
    cfg = Config(str(ML_DIR / "alembic.ini"))
    cfg.attributes["database_url"] = url.render_as_string(hide_password=False)
    cfg.attributes["configure_logger"] = False
    return cfg


def migrated_engine(url):
    """Generator for a module-scoped fixture: clean schema, migrations applied, engine disposed after."""

    engine = database.create_db_engine(url)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except OperationalError as exc:
        pytest.fail(f"TEST_DATABASE_URL is set but PostgreSQL is unreachable: {exc.orig.__class__.__name__}")

    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))
    command.upgrade(alembic_config(url), "head")

    yield engine
    engine.dispose()


@contextmanager
def rolled_back_session(engine):
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint", expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()
