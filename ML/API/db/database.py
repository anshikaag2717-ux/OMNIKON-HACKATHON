"""
Database connection: configuration, engine, session factory and the
request-scoped session dependency.

Configuration
    DATABASE_URL (required to use the database), read from the environment
    or, if not set there, from ML/.env (see ML/.env.example). Only
    PostgreSQL URLs are accepted; "postgresql://" and "postgres://" are
    normalised to the psycopg 3 driver ("postgresql+psycopg://").

Nothing connects at import time: the engine is created on first use and
connections are opened only when a session runs a query. The prediction API
therefore keeps working without a database until database features are used.

Lifecycle
    get_engine()        one engine (connection pool) per process
    get_session_factory()  sessionmaker bound to that engine
    get_db()            FastAPI dependency: one session per request, rolled
                        back on error, always closed
    session_scope()     the same for scripts: commits on success
    dispose_engine()    closes pooled connections (application shutdown)
"""

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import os

from dotenv import dotenv_values
from sqlalchemy import create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import Session, sessionmaker


ML_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = ML_DIR / ".env"

DATABASE_URL_ENV = "DATABASE_URL"
TEST_DATABASE_URL_ENV = "TEST_DATABASE_URL"

_DRIVER = "postgresql+psycopg"


class DatabaseConfigError(RuntimeError):
    """DATABASE_URL is missing or not a usable PostgreSQL URL."""


def get_setting(name, environ=None):
    """A setting from the environment, falling back to ML/.env. None if unset or empty."""

    if environ is None:
        values = {**dotenv_values(ENV_FILE), **os.environ} if ENV_FILE.exists() else dict(os.environ)
    else:
        values = environ
    value = (values.get(name) or "").strip()
    return value or None


def normalise_database_url(url, setting=DATABASE_URL_ENV):
    """Validate a PostgreSQL URL and select the psycopg 3 driver. Raises DatabaseConfigError."""

    try:
        parsed = make_url(url)
    except ArgumentError as exc:
        raise DatabaseConfigError(f"{setting} is not a valid database URL.") from exc

    # Parse the scheme ourselves: asking SQLAlchemy for the driver would try to
    # load a dialect, which fails for aliases such as "postgres".
    backend, _, driver = parsed.drivername.partition("+")
    if backend == "postgres":           # Heroku-style alias
        backend = "postgresql"
    if backend != "postgresql":
        raise DatabaseConfigError(
            f"{setting} must be a PostgreSQL URL (postgresql+psycopg://...); got a '{backend}' URL. "
            "Other databases are not supported."
        )
    if driver not in ("", "psycopg", "psycopg2"):
        raise DatabaseConfigError(f"{setting}: unsupported PostgreSQL driver '{driver}'; use postgresql+psycopg://")
    if not parsed.database:
        raise DatabaseConfigError(f"{setting} must name a database, e.g. .../student_root_dev")

    return parsed.set(drivername=_DRIVER)


def get_database_url(environ=None, setting=DATABASE_URL_ENV):
    """The configured database URL (a sqlalchemy URL object). Raises DatabaseConfigError if unset or invalid."""

    raw = get_setting(setting, environ)
    if raw is None:
        raise DatabaseConfigError(
            f"{setting} is not set. Set it in the environment or in ML/.env "
            "(copy ML/.env.example), e.g. postgresql+psycopg://<user>:<password>@localhost:5432/student_root_dev"
        )
    return normalise_database_url(raw, setting)


def create_db_engine(url=None, **kwargs):
    """A new engine for ``url`` (default: DATABASE_URL). Does not connect yet."""

    url = normalise_database_url(url) if url is not None else get_database_url()
    options = {
        "pool_pre_ping": True,     # replace connections the server has closed
        # Error messages must not carry the SQL parameters: they are student
        # data, and errors are logged. The statement itself is still shown.
        "hide_parameters": True,
    }
    options.update(kwargs)
    return create_engine(url, **options)


# How long a statement of the API waits for a row or table lock held by
# another transaction before PostgreSQL gives up (error 55P03, answered as
# 503 database_unavailable, "try again later"). Without it a request queued
# behind a stuck transaction would wait, holding its connection, forever.
# Only the API's own engine uses it; migrations (Alembic) are not limited.
LOCK_TIMEOUT_MS = 5000


def _set_default_lock_timeout(dbapi_connection, connection_record):
    """
    Engine "connect" hook: SET lock_timeout on each new connection, unless
    one is already configured (e.g. options=-c lock_timeout=... in
    DATABASE_URL, PGOPTIONS, or the role/database defaults), which is kept.

    Set with a plain SET after connecting, not through the connection's
    "options" parameter: that would replace any options given in
    DATABASE_URL or PGOPTIONS (statement_timeout, search_path, or a hosted
    provider's routing setting). Run in autocommit mode so the setting is not
    undone by the rollback the pool performs when a connection is returned.
    """

    previous = dbapi_connection.autocommit
    dbapi_connection.autocommit = True
    try:
        with dbapi_connection.cursor() as cursor:
            cursor.execute("SHOW lock_timeout")
            if cursor.fetchone()[0] == "0":                    # PostgreSQL's default: wait forever
                cursor.execute(f"SET lock_timeout = {int(LOCK_TIMEOUT_MS)}")
    finally:
        dbapi_connection.autocommit = previous


def install_lock_timeout(engine):
    """Give every new connection of ``engine`` the API's default lock timeout (see LOCK_TIMEOUT_MS)."""

    event.listen(engine, "connect", _set_default_lock_timeout)
    return engine


@lru_cache(maxsize=1)
def get_engine():
    """The process-wide engine (connection pool) of the API, created on first use."""

    return install_lock_timeout(create_db_engine())


@lru_cache(maxsize=1)
def get_session_factory():
    """
    sessionmaker bound to get_engine().

    expire_on_commit=False keeps loaded attributes readable after commit
    (e.g. when building a response); autoflush stays on (the default).
    """

    return sessionmaker(bind=get_engine(), expire_on_commit=False)


def SessionLocal():
    """A new Session from the process-wide factory (conventional FastAPI name)."""

    return get_session_factory()()


def get_db():
    """
    FastAPI dependency: one session per request.

    The route commits explicitly; anything not committed is rolled back.
    An exception rolls back the transaction. The session is always closed,
    which returns its connection to the pool.
    """

    session = SessionLocal()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def session_scope(factory=None):
    """Session for scripts and jobs: commit on success, roll back on error, always close."""

    session = (factory or get_session_factory())()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def dispose_engine():
    """Close all pooled connections and forget the engine (call on application shutdown)."""

    if get_engine.cache_info().currsize:
        get_engine().dispose()
    get_engine.cache_clear()
    get_session_factory.cache_clear()


__all__ = [
    "DATABASE_URL_ENV", "TEST_DATABASE_URL_ENV", "DatabaseConfigError", "Session", "SessionLocal",
    "create_db_engine", "dispose_engine", "get_database_url", "get_db", "get_engine",
    "get_session_factory", "get_setting", "normalise_database_url", "session_scope",
]
