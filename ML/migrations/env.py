"""
Alembic environment for the Student Root database.

* Target metadata: the application's SQLAlchemy models (API/db/models.py).
* Database URL: DATABASE_URL from the environment or ML/.env, validated by
  API/db/database.py (PostgreSQL only). Tests may pass a URL explicitly via
  config.attributes["database_url"] instead.
"""

import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import pool

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from API.db import models  # noqa: E402,F401  (registers every table on Base.metadata)
from API.db.base import Base  # noqa: E402
from API.db.database import create_db_engine, get_database_url, normalise_database_url  # noqa: E402


config = context.config

if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def database_url():
    explicit = config.attributes.get("database_url")
    return normalise_database_url(explicit) if explicit else get_database_url()


def run_migrations_offline():
    """Emit SQL to stdout instead of connecting (alembic upgrade head --sql)."""

    context.configure(
        url=database_url().render_as_string(hide_password=False),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online():
    connection = config.attributes.get("connection")
    if connection is not None:
        _run(connection)
        return

    engine = create_db_engine(database_url(), poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            _run(connection)
    finally:
        engine.dispose()


def _run(connection):
    context.configure(connection=connection, target_metadata=target_metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
