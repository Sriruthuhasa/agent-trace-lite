"""Where finished spans go: memory, a JSONL file, or a console tree."""

from __future__ import annotations

import json
import os
import sys
import threading
from typing import Any, TextIO


class InMemoryExporter:
    """Keeps span dicts in a list (tests, notebooks, eval harnesses)."""

    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []

    def export(self, span: dict[str, Any]) -> None:
        self.spans.append(span)

    def clear(self) -> None:
        self.spans.clear()


class JsonlExporter:
    """Appends one JSON line per span. Safe to share between threads."""

    def __init__(self, path: str | os.PathLike, *, flush_every: int = 1):
        self.path = os.fspath(path)
        self.flush_every = max(1, flush_every)
        self._lock = threading.Lock()
        self._buffer: list[str] = []

    def export(self, span: dict[str, Any]) -> None:
        line = json.dumps(span, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self._buffer.append(line)
            if len(self._buffer) >= self.flush_every:
                self._write()

    def flush(self) -> None:
        with self._lock:
            self._write()

    def _write(self) -> None:
        if not self._buffer:
            return
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(self._buffer) + "\n")
        self._buffer.clear()


class ConsoleExporter:
    """Prints a whole trace as a tree when its root span ends."""

    def __init__(self, stream: TextIO | None = None):
        self.stream = stream
        self._pending: dict[str, list[dict[str, Any]]] = {}

    def export(self, span: dict[str, Any]) -> None:
        self._pending.setdefault(span["trace_id"], []).append(span)
        if span["parent_id"] is None:
            from .analysis import render_tree

            spans = self._pending.pop(span["trace_id"])
            print(render_tree(spans), file=self.stream or sys.stdout)
