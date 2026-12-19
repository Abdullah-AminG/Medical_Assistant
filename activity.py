"""Tiny progress channel for real tool/graph events, not model reasoning."""
from contextvars import ContextVar
from contextlib import contextmanager

_sink = ContextVar("activity_sink", default=None)

def emit(label):
    sink = _sink.get()
    if sink is not None:
        sink(str(label))

@contextmanager
def capture(sink):
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)
