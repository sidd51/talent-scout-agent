"""Helpers shared by the CLI and the web UI: build the app, start, inspect pauses, resume."""
from __future__ import annotations

import logging
import sqlite3
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command

from . import config
from .graph import build_graph

MEMORY_DB = Path(__file__).resolve().parent.parent / ".scout_memory.sqlite"


def make_app():
    """Checkpointer = short-term memory of ONE run (thread), so a paused run can resume.
    Store = long-term memory ACROSS runs (user preferences), persisted in SQLite."""
    # isolation_level=None = autocommit: SqliteStore manages its own transactions
    conn = sqlite3.connect(MEMORY_DB, check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn)
    store.setup()
    return build_graph(checkpointer=InMemorySaver(), store=store)


def new_config(user_id: str = "default", thread_id: str | None = None) -> dict:
    return {
        "configurable": {"thread_id": thread_id or uuid.uuid4().hex[:8], "user_id": user_id},
        "max_concurrency": config.MAX_PARALLEL_BATCHES,  # caps parallel Send workers
        "recursion_limit": 60,
    }


def pending_interrupt(app, cfg) -> dict | None:
    """The payload passed to interrupt() if the run is paused, else None."""
    snap = app.get_state(cfg)
    return snap.interrupts[0].value if snap.interrupts else None


def start(app, cfg, request: dict, auto_approve_plan: bool = True) -> dict:
    return app.invoke({"request": request, "auto_approve_plan": auto_approve_plan}, cfg)


def resume(app, cfg, value) -> dict:
    """Resume the paused thread: interrupt() inside the paused node returns `value`."""
    return app.invoke(Command(resume=value), cfg)


def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="  %(name)s | %(message)s")
    for noisy in ("httpx", "httpcore", "google_genai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
