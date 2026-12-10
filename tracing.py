"""Traces and metrics: what happened in every analysis or question, and how long it took.

A *trace* is one user request (analyse a notice, answer a question, run an eval). It holds
*spans*: one per step (read notice, retrieve law, decide, judge, draft) and one per LLM call.
LLM-call spans carry the latency metrics:
    ttft_s       time to first token (how long until text starts arriving)
    itl_ms       average inter-token latency (gap between streamed pieces)
    e2e_s        end-to-end time of the call
    prompt_tokens / completion_tokens, tokens_per_s (generation speed)
Everything is appended to data/traces/YYYY-MM-DD.jsonl (one JSON object per line), which
evals.py summarises. Nothing leaves the PC."""
import contextvars
import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from config import settings

_current_trace: contextvars.ContextVar = contextvars.ContextVar("trace", default=None)
_current_span: contextvars.ContextVar = contextvars.ContextVar("span", default=None)
_lock = threading.Lock()


def _short(value, limit: int = 600):
    """Keep traces small: long strings are cut, objects are stringified."""
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_short(v, limit // 2) for v in list(value)[:20]]
    if isinstance(value, dict):
        return {str(k): _short(v, limit // 2) for k, v in list(value.items())[:40]}
    s = str(value)
    return s if len(s) <= limit else s[:limit] + f"... (+{len(s) - limit} chars)"


class Trace:
    def __init__(self, name: str, **attrs):
        self.id = uuid.uuid4().hex[:12]
        self.name = name
        self.attrs = attrs
        self.spans: list[dict] = []
        self.signals: dict = {}
        self.start = time.perf_counter()
        self.started_at = datetime.now().isoformat(timespec="seconds")

    def add_span(self, span: dict) -> None:
        with _lock:
            self.spans.append(span)

    def summary(self) -> dict:
        llm = [s for s in self.spans if s.get("type") == "llm"]
        tot = lambda k: round(sum(s.get(k) or 0 for s in llm), 3)  # noqa: E731
        return {"llm_calls": len(llm), "llm_seconds": tot("e2e_s"),
                "prompt_tokens": int(tot("prompt_tokens")),
                "completion_tokens": int(tot("completion_tokens"))}

    def to_dict(self) -> dict:
        return {"trace_id": self.id, "name": self.name, "started_at": self.started_at,
                "duration_s": round(time.perf_counter() - self.start, 3),
                "attrs": _short(self.attrs), "summary": self.summary(),
                "signals": self.signals, "spans": self.spans}


def current_trace() -> Trace | None:
    return _current_trace.get()


@contextmanager
def trace(name: str, **attrs):
    """Start a trace for one request. Nested calls reuse the outer trace."""
    outer = _current_trace.get()
    if outer is not None:
        with span(name, **attrs) as s:
            yield outer, s
        return
    t = Trace(name, **attrs)
    tok = _current_trace.set(t)
    try:
        with span(name, **attrs) as s:
            yield t, s
    finally:
        _current_trace.reset(tok)
        save(t)


@contextmanager
def span(name: str, type: str = "step", **attrs):
    """Time one step. Use s['output'] = ... inside the block to record a result."""
    t = _current_trace.get()
    parent = _current_span.get()
    s = {"span_id": uuid.uuid4().hex[:8], "parent": parent["span_id"] if parent else None,
         "name": name, "type": type, "attrs": _short(attrs)}
    tok = _current_span.set(s)
    t0 = time.perf_counter()
    try:
        yield s
        s["status"] = "ok"
    except Exception as e:
        s["status"] = "error"
        s["error"] = f"{type_name(e)}: {e}"[:500]
        raise
    finally:
        s["duration_s"] = round(time.perf_counter() - t0, 3)
        if "output" in s:
            s["output"] = _short(s["output"])
        _current_span.reset(tok)
        if t is not None:
            t.add_span(s)


def type_name(e: Exception) -> str:
    return type(e).__name__


def record_llm_call(provider: str, model: str, *, e2e_s: float, ttft_s: float | None,
                    chunks: int, prompt_tokens: int | None, completion_tokens: int | None,
                    gen_seconds: float | None = None, load_s: float | None = None,
                    prompt_eval_s: float | None = None, json_mode: bool = False,
                    max_tokens: int = 0, error: str | None = None) -> dict:
    """Store the latency/throughput metrics of one LLM call in the current trace."""
    gen = gen_seconds if gen_seconds else ((e2e_s - (ttft_s or 0)) if completion_tokens else None)
    m = {
        "span_id": uuid.uuid4().hex[:8], "type": "llm", "name": f"llm:{provider}",
        "parent": (_current_span.get() or {}).get("span_id"),
        "model": model, "json_mode": json_mode, "max_tokens": max_tokens,
        "e2e_s": round(e2e_s, 3), "ttft_s": round(ttft_s, 3) if ttft_s is not None else None,
        "itl_ms": round(1000 * (e2e_s - ttft_s) / max(chunks - 1, 1), 1)
        if ttft_s is not None and chunks > 1 else None,
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "tokens_per_s": round(completion_tokens / gen, 2) if completion_tokens and gen else None,
        "load_s": round(load_s, 3) if load_s else None,
        "prompt_eval_s": round(prompt_eval_s, 3) if prompt_eval_s else None,
        "status": "error" if error else "ok", "error": error,
    }
    t = _current_trace.get()
    if t is not None:
        t.add_span(m)
    return m


def add_signals(**signals) -> None:
    """Quality signals for the current request (citation checks, judge scores ...)."""
    t = _current_trace.get()
    if t is not None:
        t.signals.update(_short(signals, 2000))


def save(t: Trace) -> None:
    try:
        folder = Path(settings.trace_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{datetime.now():%Y-%m-%d}.jsonl"
        with _lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False, default=str) + "\n")
    except Exception as e:  # tracing must never break the app
        print(f"[trace] could not save: {e}")
    if os.getenv("TRACE_PRINT", "1") == "1":
        s = t.summary()
        print(f"[trace {t.id}] {t.name}: {t.to_dict()['duration_s']}s total, {s['llm_calls']} LLM calls "
              f"({s['llm_seconds']}s), {s['prompt_tokens']} prompt + {s['completion_tokens']} output tokens",
              flush=True)


def load_traces(days: int = 30) -> list[dict]:
    folder = Path(settings.trace_dir)
    if not folder.exists():
        return []
    out = []
    for path in sorted(folder.glob("*.jsonl"))[-days:]:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out
