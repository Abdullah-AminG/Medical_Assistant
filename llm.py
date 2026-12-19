"""LLM provider in ONE place + retry helpers. Change provider via LLM_PROVIDER in .env."""
import re
import math
import logging
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import config


class LLMError(RuntimeError):
    """Raised when the LLM cannot produce a usable answer."""


_SLOTS = threading.BoundedSemaphore(config.LLM_MAX_CONCURRENCY)


@contextmanager
def llm_slot():
    """Bound concurrent model calls so parallel specialists cannot burst through a free-tier TPM limit."""
    with _SLOTS:
        yield


@lru_cache(maxsize=1)
def get_llm():
    problem = config.llm_config_problem()
    if problem:
        raise LLMError(problem)
    if config.LLM_PROVIDER == "groq":
        from langchain.chat_models import init_chat_model
        return init_chat_model(config.GROQ_MODEL, model_provider="groq",
                               temperature=config.LLM_TEMPERATURE, api_key=config.GROQ_API_KEY,
                               max_retries=0, timeout=max(5,min(config.LLM_TIMEOUT, 25)),
                               **({"reasoning_effort": "low", "max_tokens": 1200} if "gpt-oss" in config.GROQ_MODEL else {}))
    if config.LLM_PROVIDER == "ollama":
        from langchain.chat_models import init_chat_model
        return init_chat_model(config.OLLAMA_MODEL, model_provider="ollama", base_url=config.OLLAMA_BASE_URL, temperature=config.LLM_TEMPERATURE)
    from langchain.chat_models import init_chat_model
    return init_chat_model(config.GEMINI_MODEL, model_provider="google_genai", google_api_key=config.GOOGLE_API_KEY, temperature=config.LLM_TEMPERATURE)


_blocked_until = 0.0
MAX_WAIT = 20.0   # seconds of free-tier cooldown we are willing to wait for
def cooldown_remaining():
    return max(0, math.ceil(_blocked_until - time.monotonic()))

_turn_deadline = ContextVar("llm_turn_deadline", default=None)
_turn_usage = ContextVar("llm_turn_usage", default=None)

@contextmanager
def turn_budget(seconds=150):
    started = time.monotonic()
    token = _turn_deadline.set(started + seconds)
    usage = {"calls": 0, "input": 0, "output": 0, "total": 0}
    usage_token = _turn_usage.set(usage)
    try:
        yield
    finally:
        logging.info("Turn summary: measured_calls=%d input=%d output=%d total=%d elapsed=%.1fs (reported usage only)", usage["calls"], usage["input"], usage["output"], usage["total"], time.monotonic()-started)
        _turn_usage.reset(usage_token)
        _turn_deadline.reset(token)



def _delay(exc, attempt):
    """Use provider reset hint; never retry earlier than requested."""
    headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
    try:
        delay = float(headers.get("retry-after", ""))
        if math.isfinite(delay) and delay >= 0:
            return delay + 0.2
    except (TypeError, ValueError):
        pass
    match = re.search(r"try again in (?:(\d+)h)?\s*(?:(\d+)m)?\s*([\d.]+)\s*(ms|s)", str(exc), re.I)
    if match:
        return 3600 * int(match[1] or 0) + 60 * int(match[2] or 0) + float(match[3]) / (1000 if match[4] == "ms" else 1) + 0.2
    return 2.0 if getattr(exc, "status_code", None) != 429 else 60.0


def record_usage(message):
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        totals = _turn_usage.get()
        if totals is not None:
            totals["calls"] += 1
            for key, source in (("input","input_tokens"),("output","output_tokens"),("total","total_tokens")):
                totals[key] += int(usage.get(source) or 0)
        logging.info("LLM tokens: input=%s output=%s total=%s", usage.get("input_tokens"), usage.get("output_tokens"), usage.get("total_tokens"))


def call_with_retry(fn, attempts=2):
    """Run one model call. Short provider rate-limit waits (tokens/minute) are waited out
    instead of abandoning the stage; other failures keep the bounded retry behaviour."""
    global _blocked_until
    last = None
    tries = 0
    waits = 0
    limit = min(2, attempts)
    while tries < limit:
        with llm_slot():
            deadline = _turn_deadline.get()
            if deadline is not None and time.monotonic() >= deadline:
                raise LLMError("Turn time budget exceeded; no new model request sent")
            if time.monotonic() < _blocked_until:
                remaining = _blocked_until - time.monotonic()
                if remaining <= 25 and (deadline is None or time.monotonic() + remaining + 3 < deadline):
                    time.sleep(remaining + 0.2)      # short cooldown: wait it out
                else:
                    raise LLMError("Provider rate-limit cooldown active; no new request sent")
            try:
                result = fn()
                record_usage(result)
                return result
            except LLMError:
                raise
            except Exception as exc:
                last = exc
                status = getattr(exc, "status_code", None)
                logging.warning("LLM request failure: category=%s HTTP=%s attempt=%d", type(exc).__name__, status if isinstance(status, int) else "unknown", tries+1)
                if type(exc).__name__ in ("OutputParserException", "ValidationError"):
                    # Parsing details help diagnose schema problems; excerpt only, never credentials.
                    logging.warning("Parse failure detail: %s", " ".join(str(exc).split())[:220])
                if status == 429:
                    delay = _delay(exc, tries)
                    detail=str(exc).lower()
                    quota=next((label for label,pattern in [('tokens/day','tokens per day'),('tokens/minute','tokens per minute'),('requests/day','requests per day'),('requests/minute','requests per minute')] if pattern in detail),'unspecified')
                    logging.warning('Groq quota category: %s',quota)
                    budget_ok = deadline is None or time.monotonic() + delay + 3 < deadline
                    if quota != 'tokens/day' and delay <= 25 and waits < 2 and budget_ok:
                        waits += 1
                        logging.warning("Rate limit: waiting %.1fs then retrying (wait %d/2)", delay, waits)
                        time.sleep(delay)
                        continue                       # a wait does not consume a normal attempt
                    _blocked_until = time.monotonic() + delay
                    logging.warning("LLM rate-limit cooldown: %.1fs; skipping further calls", delay)
                    break
                tries += 1
                if status in (400, 401, 403, 404) or isinstance(exc, ValueError) or type(exc).__name__ in ("OutputParserException", "ValidationError") or "timeout" in type(exc).__name__.lower() or tries >= limit:
                    break
                elif status is None or status >= 500:
                    time.sleep(0.5)
                else:
                    break
    raise LLMError(f"LLM call failed: {type(last).__name__}") from last


def _raw_text(raw):
    content = getattr(raw, "content", raw)
    if isinstance(content, list):
        content = " ".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content or "")


def recover_structured(schema, raw):
    """Some models answer with a JSON-Schema-shaped wrapper such as
    {"description": ..., "properties": {<the real fields>}}. Unwrap it locally instead of paying for
    another model call. Returns a validated schema instance, or None."""
    import json
    text = _raw_text(raw).strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):] if "{" in text else text
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return None
    fields = set(schema.model_fields)
    for _ in range(3):
        if not isinstance(data, dict):
            return None
        if fields & set(data) and not (set(data) <= {"description", "properties", "type", "title", "required"} and isinstance(data.get("properties"), dict) and fields & set(data["properties"])):
            break
        inner = data.get("properties")
        if isinstance(inner, dict):
            data = inner
        else:
            return None
    try:
        return schema.model_validate(data)
    except Exception:
        return None


def structured_call(schema, messages):
    """Prefer native schema; bounded JSON-mode fallback with local validation and local unwrapping."""
    native = config.LLM_PROVIDER == "groq" and "gpt-oss" in config.GROQ_MODEL
    def run(method=None, prompt=None):
        kwargs = {"method": method} if method else {}
        result = get_llm().with_structured_output(schema, include_raw=True, **kwargs).invoke(prompt or messages)
        record_usage(result.get("raw"))
        if result.get("parsing_error") is not None:
            fixed = recover_structured(schema, result.get("raw"))
            if fixed is not None:
                logging.info("Structured output recovered locally (schema wrapper removed)")
                return fixed
            raise result["parsing_error"]
        out = result.get("parsed")
        if out is None:
            fixed = recover_structured(schema, result.get("raw"))
            if fixed is not None:
                return fixed
            raise ValueError("empty structured output")
        return out if isinstance(out, schema) else schema.model_validate(out)
    try:
        return call_with_retry(lambda: run("json_schema" if native else None))
    except LLMError as exc:
        cause = exc.__cause__
        if cause is None or not native or getattr(cause, "status_code", None) in (401, 403, 404, 429) or isinstance(cause, (TimeoutError, ConnectionError)):
            raise
        if getattr(cause, "status_code", None) != 400 and not isinstance(cause, ValueError) and type(cause).__name__ not in ("OutputParserException", "ValidationError"):
            raise
        import json
        from langchain_core.messages import SystemMessage
        fields = ", ".join(schema.model_fields)
        prompt = [SystemMessage(content="Return ONE JSON object whose top-level keys are exactly: " + fields + ". Put the actual values directly under those keys. Do NOT include 'description', 'properties', 'type' or any JSON-Schema wrapper, and no prose or markdown. Field details: " + json.dumps(schema.model_json_schema().get("properties", {}))[:2500]), *messages]
        return call_with_retry(lambda: run("json_mode", prompt), attempts=1)
