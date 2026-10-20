"""Schema migration entry point.

Replaces the hand-rolled create_all() + seven stacked ALTER TABLE blocks that
used to live in init_db.py. That approach had no version record, no way to
change a column's type or backfill a value, no way back, and grew one more
`if "x" not in columns` branch per schema change.

The interesting case is a database that predates Alembic -- including the
development one, which has real data in it. Such a database already has every
table, so running the initial migration against it would fail on "table
already exists". run_migrations() detects that state and stamps it at the
baseline revision instead, then upgrades normally. Stamping at the baseline
rather than at head matters: a legacy database still receives every migration
written after the baseline, which is the whole point.
"""

import logging

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect

from app.core.config import BACKEND_DIR
from app.db.database import engine

logger = logging.getLogger("app.db.migrations")

ALEMBIC_INI = BACKEND_DIR / "alembic.ini"
ALEMBIC_DIR = BACKEND_DIR / "alembic"

# The first revision, representing the pre-Alembic schema. A database created
# before Alembic existed is, by definition, already at this point.
BASELINE_REVISION = "0001_initial_schema"

# Any table that only exists if the schema was already created. Used to tell a
# legacy database apart from a genuinely empty one.
SENTINEL_TABLE = "users"


def _alembic_config() -> Config:
    """Alembic config with absolute paths.

    Resolved against BACKEND_DIR rather than the working directory for the
    same reason DATABASE_URL is: the app must behave identically whether it
    was started from backend/ or from the repository root.
    """
    config = Config(str(ALEMBIC_INI))
    config.set_main_option("script_location", str(ALEMBIC_DIR))
    config.set_main_option("prepend_sys_path", str(BACKEND_DIR))
    return config


def _database_state() -> tuple[bool, bool]:
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    return SENTINEL_TABLE in tables, "alembic_version" in tables


def run_migrations() -> None:
    """Bring the database up to head, adopting a pre-Alembic database if needed."""
    config = _alembic_config()
    has_schema, has_version_table = _database_state()

    if has_schema and not has_version_table:
        logger.info(
            "database has tables but no alembic_version -- adopting it at %s",
            BASELINE_REVISION,
        )
        command.stamp(config, BASELINE_REVISION)

    command.upgrade(config, "head")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run_migrations()
    print("Database is up to date.")
