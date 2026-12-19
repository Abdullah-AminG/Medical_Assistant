"""Synchronous facade over a PERSISTENT MCP stdio session.

Previous version spawned a new server process for every call, so the embedding model and ChromaDB were
loaded again for each research request (audit P-03). This client keeps one server alive in a background
event-loop thread, serialises calls, enforces a per-call timeout, restarts the server after a failure or
timeout, and terminates it on interpreter exit.
"""
import asyncio
import atexit
import concurrent.futures
import json
import logging
import os
import sys
import threading
from pathlib import Path

import config

_PASS_PREFIXES = ("HF_", "TRANSFORMERS_", "TORCH", "SENTENCE_", "CHROMA", "EMBEDDING_", "PUBMED_", "NCBI_", "DATA_",
                  "PYTHONPATH", "VIRTUAL_ENV", "LC_", "TMP", "TEMP", "SYSTEMROOT", "CRAG_", "MAX_DISTANCE", "TOP_K")

# Network settings (proxy / TLS certificates) are needed for PubMed and Europe PMC; they hold no API keys.
_NET_VARS = {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR",
             "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "PATH", "HOME"}


def _server_env():
    """Only what the research server needs: LLM API keys are NOT forwarded."""
    env = {k: v for k, v in os.environ.items() if k in ("LANG", "LANGUAGE") or k.upper() in _NET_VARS or k.startswith(_PASS_PREFIXES)}
    env["LANGSMITH_TRACING"] = "false"
    env["MCP_RESEARCH_ONLY"] = "1"
    return env


def _root():
    return Path(__file__).resolve().parents[1]


class SessionClosed(RuntimeError):
    """The request never reached the server (session ended first); it is safe to retry."""


class MCPClient:
    def __init__(self, module="tools.mcp_server", timeout=None, startup_timeout=25):
        self.module = module
        self.timeout = timeout or config.MCP_TIMEOUT
        self.startup_timeout = startup_timeout
        self._guard = threading.RLock()
        self._loop = None
        self._thread = None
        self._queue = None
        self._runner = None
        self._ready = None
        self._start_error = None
        self.starts = 0           # how many server processes were launched (observable in tests)

    # ---- background loop ----------------------------------------------------------------------
    def _ensure_loop(self):
        if self._loop and self._loop.is_running():
            return
        ready = threading.Event()
        def run():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._loop.call_soon(ready.set)
            self._loop.run_forever()
        self._thread = threading.Thread(target=run, name="mcp-client-loop", daemon=True)
        self._thread.start()
        ready.wait(10)

    async def _session_task(self, queue, ready_flag):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        params = StdioServerParameters(command=sys.executable, args=["-m", self.module], cwd=str(_root()), env=_server_env())
        pending = None
        try:
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await asyncio.wait_for(session.initialize(), self.startup_timeout)
                    ready_flag["ok"] = True
                    self._ready.set()
                    while True:
                        item = await queue.get()
                        if item is None:
                            return
                        name, arguments, fut, timeout = item
                        pending = fut
                        try:
                            result = await asyncio.wait_for(session.call_tool(name, arguments), timeout)
                        except asyncio.TimeoutError:
                            self._queue = None          # mark dead immediately; process shutdown takes a moment
                            fut.set_exception(TimeoutError(f"MCP tool '{name}' timed out after {timeout}s"))
                            return                      # hung server: leave the context so the process is terminated
                        except Exception as exc:        # protocol/connection failure
                            self._queue = None
                            fut.set_exception(RuntimeError(f"MCP call failed ({type(exc).__name__})"))
                            return
                        pending = None
                        if getattr(result, "isError", False):
                            text = " ".join(getattr(c, "text", "") for c in result.content)[:200]
                            fut.set_exception(RuntimeError(f"MCP tool error: {text}"))
                            continue                    # a tool error does not kill the session
                        structured = getattr(result, "structuredContent", None)
                        if structured is not None:
                            fut.set_result(structured)
                            continue
                        try:
                            fut.set_result(json.loads(next(c.text for c in result.content if c.type == "text")))
                        except Exception as exc:
                            fut.set_exception(RuntimeError(f"MCP returned an unreadable payload ({type(exc).__name__})"))
        except BaseException as exc:                    # includes ExceptionGroup from anyio
            if not ready_flag.get("ok"):
                self._start_error = f"MCP server failed to start ({type(exc).__name__})"
                self._ready.set()
            if pending is not None and not pending.done():
                pending.set_exception(RuntimeError(f"MCP session ended ({type(exc).__name__})"))
            if not isinstance(exc, Exception):
                raise
        finally:
            # fail everything still queued so no caller waits for a dead session
            while not queue.empty():
                item = queue.get_nowait()
                if item and not item[2].done():
                    item[2].set_exception(SessionClosed("MCP session closed"))
            if self._queue is queue:
                self._queue = None

    def _start_session(self):
        self._ensure_loop()
        self._start_error = None
        self._ready = threading.Event()
        flag = {}
        holder = {}
        def create():
            holder["queue"] = asyncio.Queue()
            self._queue = holder["queue"]
            self._runner = asyncio.ensure_future(self._session_task(holder["queue"], flag))
        self._loop.call_soon_threadsafe(create)
        ready=self._ready.wait(self.startup_timeout + 5)
        if not ready or not flag.get("ok"):
            self._stop_session()
            if not ready: raise TimeoutError("MCP server startup timed out")
            raise RuntimeError(self._start_error or "MCP server did not become ready")
        self.starts += 1

    def _stop_session(self):
        queue, runner = self._queue, self._runner
        if self._loop and queue is not None:
            self._loop.call_soon_threadsafe(queue.put_nowait, None)
        if runner is not None and self._loop:
            try:
                asyncio.run_coroutine_threadsafe(asyncio.wait_for(asyncio.shield(runner), 10), self._loop).result(15)
            except Exception:
                self._loop.call_soon_threadsafe(runner.cancel)
        self._runner = None

    def _alive(self):
        return self._runner is not None and not self._runner.done() and self._queue is not None

    # ---- public API ---------------------------------------------------------------------------
    def call(self, name, arguments, timeout=None):
        timeout = timeout or self.timeout
        for attempt in (0, 1):
            fut = concurrent.futures.Future()
            with self._guard:             # one call at a time: a single stdio pipe, bounded memory
                if not self._alive():
                    self._start_session()
                self._loop.call_soon_threadsafe(self._queue.put_nowait, (name, arguments, fut, timeout))
                try:
                    return fut.result(timeout + 15)
                except SessionClosed:
                    if attempt:           # the request was never executed, so one retry is safe
                        raise
                except concurrent.futures.TimeoutError:
                    if fut.done():        # the session task itself reported the timeout
                        raise
                    self._stop_session()
                    raise TimeoutError(f"MCP tool '{name}' did not answer in {timeout}s") from None

    def close(self):
        with self._guard:
            try:
                self._stop_session()
            except Exception:
                logging.exception("MCP shutdown failed")
            if self._loop and self._loop.is_running():
                self._loop.call_soon_threadsafe(self._loop.stop)


_default = None
_default_lock = threading.Lock()


def get_client():
    global _default
    with _default_lock:
        if _default is None:
            _default = MCPClient()
            atexit.register(_default.close)
        return _default


from langsmith import traceable

@traceable(name="MCP research tool", run_type="tool")
def call(name, arguments):
    return get_client().call(name, arguments)


def shutdown():
    global _default
    with _default_lock:
        client, _default = _default, None
    if client:
        client.close()
