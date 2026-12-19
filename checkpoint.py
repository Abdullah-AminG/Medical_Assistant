"""Local persistent per-chat checkpoint storage; synthetic data only.

Runtime files stay inside this standalone project. Each conversation has its own thread ID.
"""
import os
import sqlite3
import threading
from functools import lru_cache
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

ROOT = Path(__file__).resolve().parent / "runtime"
ROOT.mkdir(parents=True, exist_ok=True)

# Kept for backwards compatibility with older imports; hot paths use thread_lock() so one slow
# assessment no longer blocks every other chat in the server (audit P-01).
LOCK = threading.RLock()
_locks = {}
_locks_guard = threading.Lock()


def thread_lock(thread_id):
    """One re-entrant lock per chat thread."""
    key = str(thread_id)  # board and conversation may execute on different worker threads
    with _locks_guard:
        return _locks.setdefault(key, threading.RLock())


def _connect(name):
    return sqlite3.connect(str(ROOT / name), check_same_thread=False, timeout=15)


@lru_cache(maxsize=1)
def conversation_saver():
    """Checkpoints of the conversational graph (messages + patient facts)."""
    return SqliteSaver(_connect("conversation.sqlite"))


def chat_config(thread_id):
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}


def delete_chat_data(thread_id):
    """Remove the local checkpoints belonging to a chat."""
    with thread_lock(thread_id):
        conversation_saver().delete_thread("conversation:" + thread_id)
