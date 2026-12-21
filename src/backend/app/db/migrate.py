"""Database schema migrations with Alembic."""
from __future__ import annotations

import logging
import time
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import OperationalError

ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"
INITIAL_REVISION = "0001"

logger = logging.getLogger("ticket_router.db")


def wait_for_database(url: str, attempts: int = 30, delay: float = 2.0) -> None:
    """Wait until the database accepts connections.

    The database container may still be starting, or its host name may not be
    registered in the container network yet, so the first attempts can fail.

    Args:
        url: SQLAlchemy database URL.
        attempts: Number of connection attempts.
        delay: Pause between attempts in seconds.

    Raises:
        OperationalError: If the database is still unreachable after all attempts.
    """
    engine = create_engine(url)
    try:
        for attempt in range(1, attempts + 1):
            try:
                with engine.connect() as conn:
                    conn.execute(text("SELECT 1"))
                return
            except OperationalError as exc:
                if attempt == attempts:
                    raise
                logger.warning("База данных недоступна (попытка %d из %d): %s", attempt, attempts,
                               exc.orig or exc)
                time.sleep(delay)
    finally:
        engine.dispose()


def upgrade_database(url: str) -> None:
    """Apply all pending migrations.

    A database created before migrations were introduced already has the
    tables but no ``alembic_version``; it is marked as being at the initial
    revision so that its data is kept.

    Args:
        url: SQLAlchemy database URL.
    """
    cfg = Config(str(ALEMBIC_INI))
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    cfg.attributes["configure_logging"] = False
    engine = create_engine(url)
    try:
        tables = set(inspect(engine).get_table_names())
    finally:
        engine.dispose()
    if "predictions" in tables and "alembic_version" not in tables:
        logger.info("Существующая схема без истории миграций, отмечаю ревизию %s", INITIAL_REVISION)
        command.stamp(cfg, INITIAL_REVISION)
    command.upgrade(cfg, "head")
