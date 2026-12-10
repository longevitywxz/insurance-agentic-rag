"""Dedicated persistent LangGraph checkpoints, separate from chat history.

PostgreSQL uses its own schema and bounded connections. SQLite is useful for the
offline teaching setup and tests; neither path falls back to in-memory storage.
"""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import threading


_SLOTS = threading.BoundedSemaphore(4)
_SETUP_LOCK = threading.Lock()
_INITIALIZED = set()


class CheckpointUnavailable(RuntimeError):
    pass


@contextmanager
def open_checkpointer(database_url, storage_dir, *, schema="insurance_agent"):
    """Open an actual saver without borrowing a business transaction.

    At most four executions may hold a dedicated saver connection per process.
    URLs/connection errors are deliberately not included in public exceptions.
    PostgreSQL autocommit is required by PostgresSaver.setup().
    """
    if not _SLOTS.acquire(timeout=2):
        raise CheckpointUnavailable("保险顾问检查点连接已满，请稍后重试。")
    try:
        if str(database_url).startswith(("postgresql://", "postgresql+psycopg://")):
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", schema):
                raise ValueError("Invalid checkpoint schema")
            import psycopg
            from psycopg import sql
            from psycopg.rows import dict_row
            from langgraph.checkpoint.postgres import PostgresSaver

            url = str(database_url).replace("postgresql+psycopg://", "postgresql://", 1)
            try:
                connection = psycopg.connect(
                    url, autocommit=True, prepare_threshold=0, row_factory=dict_row,
                    connect_timeout=5,
                )
            except psycopg.Error:
                raise CheckpointUnavailable("保险顾问检查点数据库连接失败。") from None
            with connection:
                try:
                    connection.execute(sql.SQL("SET search_path TO {}")
                                       .format(sql.Identifier(schema)))
                    saver = PostgresSaver(connection)
                    # First-use migrations are serialized within this process.
                    # Subsequent requests only set their private search path.
                    key = (hashlib.sha256(url.encode()).hexdigest(), schema)
                    with _SETUP_LOCK:
                        if key not in _INITIALIZED:
                            connection.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}")
                                               .format(sql.Identifier(schema)))
                            saver.setup()
                            _INITIALIZED.add(key)
                except psycopg.Error:
                    raise CheckpointUnavailable("保险顾问检查点数据库初始化失败。") from None
                yield saver
        elif str(database_url).startswith("sqlite"):
            from langgraph.checkpoint.sqlite import SqliteSaver

            directory = Path(storage_dir)
            directory.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(
                str(directory / "insurance-agent-checkpoints.sqlite"),
                check_same_thread=False, timeout=5,
            )
            try:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute("PRAGMA synchronous=FULL")
                saver = SqliteSaver(connection)
                saver.setup()
                yield saver
            finally:
                connection.close()
        else:
            raise CheckpointUnavailable("保险顾问仅支持PostgreSQL或SQLite持久化检查点。")
    finally:
        _SLOTS.release()


@contextmanager
def insurance_checkpointer(settings=None):
    """Use the active app database, keeping test SQLite databases isolated."""
    from app.business.database import engine
    if settings is None:
        from app.business.routes import rag
        settings = rag.settings

    url = engine.url.render_as_string(hide_password=False)
    directory = settings.storage_dir
    if url.startswith("sqlite"):
        identity = hashlib.sha256(url.encode()).hexdigest()[:20]
        directory = directory / ("checkpoints-" + identity)
    translated = engine.get_execution_options().get("schema_translate_map") or {}
    # BusinessTests already creates/drops this isolated test schema. Keeping its
    # checkpoint tables there avoids leaked schemas and formal database writes.
    schema = translated.get(None) or os.getenv("INSURANCE_CHECKPOINT_SCHEMA", "insurance_agent")
    with open_checkpointer(url, directory, schema=schema) as saver:
        yield saver
