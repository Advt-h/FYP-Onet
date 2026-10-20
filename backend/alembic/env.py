"""Alembic environment.

Two deliberate choices here.

The database URL comes from app.core.config.settings, not from alembic.ini --
one source of truth, so a migration can never be applied to a different
database than the one the app opens.

render_as_batch=True is required, not optional: SQLite cannot ALTER a column
or drop a constraint in place, so Alembic has to rebuild the table around the
change. Without this, any migration beyond "add a nullable column" fails on
SQLite with a confusing error.
"""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from app.core.config import settings
from app.db.database import Base
from app.models import models  # noqa: F401 -- registers every table on Base.metadata

config = context.config
config.set_main_option("sqlalchemy.url", settings.DATABASE_URL)

if config.config_file_name is not None:
    # disable_existing_loggers=False is NOT optional here. run_migrations()
    # is called from the FastAPI lifespan, by which point app.pipeline.pipeline
    # and app.services.github_client have already created their own loggers at
    # import time. fileConfig's default would mark every logger it doesn't
    # name as disabled, silently switching off pipeline stage logging for the
    # life of the process.
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=True,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
