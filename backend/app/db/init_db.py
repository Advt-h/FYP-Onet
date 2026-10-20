"""Deprecated. Schema changes now go through Alembic.

This module used to call Base.metadata.create_all() and then apply schema
changes as a growing stack of hand-written "add this column if the inspector
says it's missing" blocks. That is now app/db/migrations.py, backed by real
revision files under backend/alembic/versions/.

To change the schema:

    # edit app/models/models.py, then, from backend/:
    alembic revision --autogenerate -m "what changed"
    # read the generated file -- autogenerate is a draft, not an authority
    alembic upgrade head

The names below are kept so nothing that imported them breaks; both delegate.
Prefer importing run_migrations() from app.db.migrations directly.
"""

from app.db.migrations import run_migrations


def create_tables() -> None:
    """Deprecated alias for run_migrations()."""
    run_migrations()


def add_missing_columns() -> None:
    """No-op. Column additions are migrations now.

    Deliberately left as a no-op rather than deleted: if anything still calls
    this, silently doing nothing is correct (Alembic has already handled the
    schema), whereas an ImportError at startup is not.
    """


if __name__ == "__main__":
    run_migrations()
    print("Database is up to date.")
