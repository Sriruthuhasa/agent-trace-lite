"""Spans and a tracer for LLM agent runs.

Nesting follows :mod:`contextvars`, so it is correct across ``asyncio`` tasks;
use :meth:`Tracer.wrap` to carry the current span into a thread.

>>> from agent_trace import InMemoryExporter
>>> mem = InMemoryExporter()
>>> tracer = Tracer(exporters=[mem])
>>> with tracer.span("agent", kind="agent") as root:
...     with tracer.span("search", kind="tool", query="weather") as tool:
...         _ = tool.set(results=3)
>>> [s["name"] for s in mem.spans]
['search', 'agent']
>>> mem.spans[0]["parent_id"] == mem.spans[1]["span_id"]
True
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import os
import threading
import time
import traceback
from typing import Any, Callable, Iterable, Mapping

from .usage import Pricing, add_usage, extract_model, extract_usage

KINDS = ("agent", "chain", "llm", "tool", "retrieval", "embedding", "guardrail", "other")

_current: contextvars.ContextVar["Span | None"] = contextvars.ContextVar("agent_trace_span", default=None)


def _new_id(nbytes: int) -> str:
    return os.urandom(nbytes).hex()


def _sampled(trace_id: str, rate: float) -> bool:
    """Deterministic per trace: the same trace id always gives the same answer."""
    if rate >= 1.0:
        return True
    if rate <= 0.0:
        return False
    return int(trace_id[:8], 16) / 0xFFFFFFFF < rate


def _jsonable(value: Any, depth: int = 0) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if depth > 6:
        return repr(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v, depth + 1) for v in value]
    return repr(value)


class Span:
    """One timed step: an agent turn, an LLM call, a tool call, a retrieval..."""

    def __init__(self, tracer: "Tracer", name: str, kind: str, parent: "Span | None",
                 attributes: Mapping[str, Any]):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        self.tracer = tracer
        self.name = name
        self.kind = kind
        self.trace_id = parent.trace_id if parent else _new_id(16)
        self.span_id = _new_id(8)
        self.parent_id = parent.span_id if parent else None
        self.sampled = parent.sampled if parent else _sampled(self.trace_id, tracer.sample_rate)
        self.attributes: dict[str, Any] = dict(attributes)
        self.events: list[dict[str, Any]] = []
        self.usage: dict[str, int] | None = None
        self.model: str | None = None
        self.cost: float | None = None
        self.status = "ok"
        self.error: dict[str, str] | None = None
        self.start = tracer.clock()
        self.end: float | None = None
        self._token: contextvars.Token | None = None

    # -- recording -------------------------------------------------------
    def set(self, **attributes: Any) -> "Span":
        self.attributes.update(attributes)
        return self

    def event(self, name: str, **attributes: Any) -> "Span":
        self.events.append({"name": name, "time": self.tracer.clock(), "attributes": attributes})
        return self

    def record_usage(self, response: Any = None, *, model: str | None = None,
                     input_tokens: int | None = None, output_tokens: int | None = None,
                     cached_input_tokens: int = 0, cache_write_tokens: int = 0) -> "Span":
        """Add token usage from an LLM response (or explicit numbers) to this span.

        Calling it several times adds up (for example one span around a retry loop).
        """
        usage = extract_usage(response) if response is not None else None
        if input_tokens is not None or output_tokens is not None:
            usage = {
                "input_tokens": int(input_tokens or 0),
                "output_tokens": int(output_tokens or 0),
                "cached_input_tokens": int(cached_input_tokens),
                "cache_write_tokens": int(cache_write_tokens),
            }
        self.model = model or extract_model(response) or self.model
        if usage is None:
            return self
        self.usage = add_usage(self.usage or {}, usage)
        pricing = self.tracer.pricing
        if pricing is not None:
            cost = pricing.cost(self.model, usage)
            if cost is not None:
                self.cost = round((self.cost or 0.0) + cost, 8)
        return self

    def record_error(self, exc: BaseException) -> "Span":
        self.status = "error"
        self.error = {
            "type": type(exc).__name__,
            "message": str(exc),
            "stack": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:],
        }
        return self

    # -- lifecycle -------------------------------------------------------
    @property
    def duration_ms(self) -> float | None:
        return None if self.end is None else round((self.end - self.start) * 1000, 3)

    def finish(self) -> None:
        if self.end is not None:
            return
        self.end = self.tracer.clock()
        self.tracer._on_end(self)

    def __enter__(self) -> "Span":
        self._token = _current.set(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None:
            self.record_error(exc)
        if self._token is not None:
            _current.reset(self._token)
            self._token = None
        self.finish()
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "kind": self.kind,
            "start": self.start,
            "end": self.end,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "error": self.error,
            "model": self.model,
            "usage": self.usage,
            "cost_usd": self.cost,
            "attributes": _jsonable(self.attributes),
            "events": _jsonable(self.events),
        }

    def __repr__(self) -> str:
        return f"Span({self.name!r}, kind={self.kind!r}, status={self.status!r})"


class Tracer:
    """Creates spans and sends finished ones to exporters.

    Args:
        exporters: objects with ``export(span_dict)`` (and optionally ``flush()``).
        pricing: a :class:`~agent_trace.usage.Pricing` used to cost LLM spans.
        sample_rate: share of traces to keep (decided once per trace, at the root).
        redact: function applied to every span dict before export (for PII).
        capture_io: default for the decorator; record arguments and return value.
        clock: time source in seconds (tests pass a fake one).
    """

    def __init__(self, exporters: Iterable[Any] = (), *, pricing: Pricing | None = None,
                 sample_rate: float = 1.0, redact: Callable[[dict], dict] | None = None,
                 capture_io: bool = False, max_io_chars: int = 2000,
                 clock: Callable[[], float] = time.time):
        if not 0.0 <= sample_rate <= 1.0:
            raise ValueError("sample_rate must be between 0 and 1")
        self.exporters = list(exporters)
        self.pricing = pricing
        self.sample_rate = sample_rate
        self.redact = redact
        self.capture_io = capture_io
        self.max_io_chars = max_io_chars
        self.clock = clock
        self._lock = threading.Lock()
        self.export_errors = 0

    # -- spans -----------------------------------------------------------
    def span(self, name: str, kind: str = "other", **attributes: Any) -> Span:
        """Start a span; use it as a context manager (or call ``finish()``)."""
        return Span(self, name, kind, _current.get(), attributes)

    @staticmethod
    def current_span() -> Span | None:
        return _current.get()

    def trace(self, name: str | None = None, kind: str = "other", *,
              capture_io: bool | None = None, **attributes: Any) -> Callable:
        """Decorator for sync and async functions.

        >>> t = Tracer()
        >>> @t.trace(kind="tool")
        ... def add(a, b):
        ...     return a + b
        >>> add(2, 3)
        5
        """
        capture = self.capture_io if capture_io is None else capture_io

        def decorate(fn: Callable) -> Callable:
            span_name = name or fn.__qualname__
            signature = inspect.signature(fn)

            def start(args: tuple, kwargs: dict) -> Span:
                span = self.span(span_name, kind, **attributes)
                if capture:
                    try:
                        bound = signature.bind_partial(*args, **kwargs)
                        span.set(input=self._clip(dict(bound.arguments)))
                    except TypeError:
                        span.set(input=self._clip({"args": args, "kwargs": kwargs}))
                return span

            if inspect.iscoroutinefunction(fn):
                @functools.wraps(fn)
                async def async_wrapper(*args, **kwargs):
                    with start(args, kwargs) as span:
                        result = await fn(*args, **kwargs)
                        if capture:
                            span.set(output=self._clip(result))
                        return result
                return async_wrapper

            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                with start(args, kwargs) as span:
                    result = fn(*args, **kwargs)
                    if capture:
                        span.set(output=self._clip(result))
                    return result
            return wrapper

        return decorate

    @staticmethod
    def wrap(fn: Callable) -> Callable:
        """Bind ``fn`` to the current context so spans opened in a thread nest correctly."""
        ctx = contextvars.copy_context()

        @functools.wraps(fn)
        def runner(*args, **kwargs):
            return ctx.run(fn, *args, **kwargs)
        return runner

    def _clip(self, value: Any) -> Any:
        value = _jsonable(value)
        if isinstance(value, str) and len(value) > self.max_io_chars:
            return value[: self.max_io_chars] + f"...[+{len(value) - self.max_io_chars} chars]"
        if isinstance(value, dict):
            return {k: self._clip(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._clip(v) for v in value]
        return value

    # -- export ----------------------------------------------------------
    def _on_end(self, span: Span) -> None:
        if not span.sampled:
            return
        data = span.to_dict()
        if self.redact is not None:
            data = self.redact(data)
        with self._lock:
            for exporter in self.exporters:
                try:
                    exporter.export(data)
                except Exception:  # an exporter must never break the agent
                    self.export_errors += 1

    def flush(self) -> None:
        for exporter in self.exporters:
            flush = getattr(exporter, "flush", None)
            if flush is not None:
                flush()
