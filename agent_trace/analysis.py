"""Read exported spans back and answer: where did the time, tokens and money go?

>>> spans = [
...   {"trace_id": "t", "span_id": "a", "parent_id": None, "name": "agent", "kind": "agent",
...    "start": 0.0, "end": 2.0, "duration_ms": 2000.0, "status": "ok", "usage": None, "cost_usd": None},
...   {"trace_id": "t", "span_id": "b", "parent_id": "a", "name": "llm", "kind": "llm",
...    "start": 0.1, "end": 1.6, "duration_ms": 1500.0, "status": "ok", "model": "m",
...    "usage": {"input_tokens": 100, "output_tokens": 20}, "cost_usd": 0.001},
... ]
>>> summarize_trace(spans)["llm_calls"], summarize_trace(spans)["total_tokens"]
(1, 120)
>>> print(render_tree(spans))
agent [agent] 2000ms tokens=120 $0.001000
└─ llm [llm] 1500ms m in=100 out=20 $0.001000
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from typing import Any, Iterable

from .usage import USAGE_KEYS, add_usage


def load_jsonl(path: str | os.PathLike) -> list[dict[str, Any]]:
    """Read spans; blank lines are skipped, bad lines raise with their line number."""
    spans = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                spans.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n}: not valid JSON ({exc.msg})") from None
    return spans


def group_traces(spans: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    traces: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for span in spans:
        traces[span["trace_id"]].append(span)
    return dict(traces)


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile, ``q`` in [0, 100].

    >>> percentile([1, 2, 3, 4], 50)
    2.5
    """
    if not values:
        return None
    data = sorted(values)
    pos = (len(data) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return data[lo] + (data[hi] - data[lo]) * (pos - lo)


def _roots(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ids = {s["span_id"] for s in spans}
    return [s for s in spans if s.get("parent_id") is None or s["parent_id"] not in ids]


def summarize_trace(spans: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals for one trace (all spans share a trace id)."""
    usage: dict[str, int] = {}
    cost = 0.0
    priced = False
    for span in spans:
        add_usage(usage, span.get("usage"))
        if span.get("cost_usd") is not None:
            cost += span["cost_usd"]
            priced = True
    roots = sorted(_roots(spans), key=lambda s: s["start"])
    starts = [s["start"] for s in spans]
    ends = [s["end"] for s in spans if s.get("end") is not None]
    errors = [s for s in spans if s.get("status") == "error"]
    return {
        "trace_id": spans[0]["trace_id"],
        "root": roots[0]["name"] if roots else None,
        "spans": len(spans),
        "duration_ms": round((max(ends) - min(starts)) * 1000, 3) if ends else None,
        "llm_calls": sum(s["kind"] == "llm" for s in spans),
        "tool_calls": sum(s["kind"] == "tool" for s in spans),
        "errors": len(errors),
        "error_spans": [s["name"] for s in errors],
        **{k: usage.get(k, 0) for k in USAGE_KEYS},
        "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
        "cost_usd": round(cost, 8) if priced else None,
    }


def summarize(spans: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Report over many traces: per trace, per kind latency, per model tokens and cost."""
    spans = list(spans)
    traces = [summarize_trace(group) for group in group_traces(spans).values()]

    by_kind: dict[str, list[float]] = defaultdict(list)
    kind_errors: dict[str, int] = defaultdict(int)
    for span in spans:
        if span.get("duration_ms") is not None:
            by_kind[span["kind"]].append(span["duration_ms"])
        if span.get("status") == "error":
            kind_errors[span["kind"]] += 1
    kinds = {
        kind: {
            "count": len(values),
            "errors": kind_errors.get(kind, 0),
            "p50_ms": round(percentile(values, 50), 3),
            "p95_ms": round(percentile(values, 95), 3),
            "max_ms": round(max(values), 3),
        }
        for kind, values in sorted(by_kind.items())
    }

    models: dict[str, dict[str, Any]] = {}
    for span in spans:
        if span.get("kind") != "llm":
            continue
        row = models.setdefault(span.get("model") or "unknown",
                                {"calls": 0, **{k: 0 for k in USAGE_KEYS}, "cost_usd": None})
        row["calls"] += 1
        add_usage(row, span.get("usage"))
        if span.get("cost_usd") is not None:
            row["cost_usd"] = round((row["cost_usd"] or 0.0) + span["cost_usd"], 8)

    durations = [t["duration_ms"] for t in traces if t["duration_ms"] is not None]
    costs = [t["cost_usd"] for t in traces if t["cost_usd"] is not None]
    return {
        "traces": len(traces),
        "spans": len(spans),
        "error_traces": sum(t["errors"] > 0 for t in traces),
        "trace_p50_ms": round(percentile(durations, 50), 3) if durations else None,
        "trace_p95_ms": round(percentile(durations, 95), 3) if durations else None,
        "total_cost_usd": round(sum(costs), 8) if costs else None,
        "avg_cost_per_trace_usd": round(sum(costs) / len(costs), 8) if costs else None,
        "total_tokens": sum(t["total_tokens"] for t in traces),
        "by_kind": kinds,
        "by_model": models,
        "per_trace": traces,
    }


def top_spans(spans: Iterable[dict[str, Any]], by: str = "duration", n: int = 5) -> list[dict[str, Any]]:
    """The ``n`` most expensive spans by ``duration``, ``cost`` or ``tokens``."""
    def key(span: dict[str, Any]) -> float:
        if by == "duration":
            return span.get("duration_ms") or 0.0
        if by == "cost":
            return span.get("cost_usd") or 0.0
        if by == "tokens":
            usage = span.get("usage") or {}
            return usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
        raise ValueError("by must be 'duration', 'cost' or 'tokens'")
    return sorted(spans, key=key, reverse=True)[:n]


def self_time_ms(spans: list[dict[str, Any]]) -> dict[str, float]:
    """Time each span spent outside its children (overlapping children merged).

    Shows the real bottleneck: an ``agent`` span of 10 s whose LLM calls take
    9.5 s has only 0.5 s of its own work.
    """
    children: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for span in spans:
        if span.get("parent_id") and span.get("end") is not None:
            children[span["parent_id"]].append((span["start"], span["end"]))
    result = {}
    for span in spans:
        if span.get("end") is None:
            continue
        covered = 0.0
        cur_start = cur_end = None
        for s, e in sorted(children.get(span["span_id"], [])):
            s, e = max(s, span["start"]), min(e, span["end"])
            if e <= s:
                continue
            if cur_end is None or s > cur_end:
                if cur_end is not None:
                    covered += cur_end - cur_start
                cur_start, cur_end = s, e
            else:
                cur_end = max(cur_end, e)
        if cur_end is not None:
            covered += cur_end - cur_start
        result[span["span_id"]] = round((span["end"] - span["start"] - covered) * 1000, 3)
    return result


def _label(span: dict[str, Any], rolled: dict[str, int] | None) -> str:
    parts = [f"{span['name']} [{span['kind']}]"]
    if span.get("duration_ms") is not None:
        parts.append(f"{span['duration_ms']:.0f}ms")
    if span.get("model"):
        parts.append(span["model"])
    usage = span.get("usage")
    if usage:
        parts.append(f"in={usage.get('input_tokens', 0)} out={usage.get('output_tokens', 0)}")
        if usage.get("cached_input_tokens"):
            parts.append(f"cached={usage['cached_input_tokens']}")
    elif rolled:
        parts.append(f"tokens={rolled['tokens']}")
    cost = span.get("cost_usd") if usage else (rolled or {}).get("cost")
    if cost:
        parts.append(f"${cost:.6f}")
    if span.get("status") == "error":
        err = span.get("error") or {}
        parts.append(f"ERROR {err.get('type', '')}: {err.get('message', '')}".rstrip(": "))
    return " ".join(parts)


def render_tree(spans: list[dict[str, Any]]) -> str:
    """Text tree of one or more traces, children in start order.

    Parent spans without their own usage show the tokens and cost of their subtree.
    """
    kids: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for span in spans:
        if span.get("parent_id"):
            kids[span["parent_id"]].append(span)
    for group in kids.values():
        group.sort(key=lambda s: s["start"])

    rolled: dict[str, dict[str, Any]] = {}

    def roll(span: dict[str, Any]) -> dict[str, Any]:
        usage = span.get("usage") or {}
        total = {"tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
                 "cost": span.get("cost_usd") or 0.0}
        for child in kids.get(span["span_id"], []):
            sub = roll(child)
            total["tokens"] += sub["tokens"]
            total["cost"] += sub["cost"]
        rolled[span["span_id"]] = total
        return total

    lines: list[str] = []

    def walk(span: dict[str, Any], prefix: str, last: bool, top: bool) -> None:
        r = rolled.get(span["span_id"])
        label = _label(span, r if r and r["tokens"] else None)
        lines.append(label if top else prefix + ("└─ " if last else "├─ ") + label)
        children = kids.get(span["span_id"], [])
        child_prefix = "" if top else prefix + ("   " if last else "│  ")
        for i, child in enumerate(children):
            walk(child, child_prefix, i == len(children) - 1, False)

    for root in sorted(_roots(spans), key=lambda s: s["start"]):
        roll(root)
        walk(root, "", True, True)
    return "\n".join(lines)


def to_mermaid_gantt(spans: list[dict[str, Any]], title: str = "agent trace") -> str:
    """Mermaid ``gantt`` chart of one trace (times in ms from the first span)."""
    if not spans:
        return f"gantt\n    title {title}\n"
    t0 = min(s["start"] for s in spans)
    lines = ["gantt", f"    title {title}", "    dateFormat x", "    axisFormat %S.%L s"]
    for kind in sorted({s["kind"] for s in spans}):
        lines.append(f"    section {kind}")
        for span in sorted((s for s in spans if s["kind"] == kind), key=lambda s: s["start"]):
            if span.get("end") is None:
                continue
            start = int(round((span["start"] - t0) * 1000))
            end = max(int(round((span["end"] - t0) * 1000)), start + 1)
            tag = "crit, " if span.get("status") == "error" else ""
            name = span["name"].replace(":", " ")
            lines.append(f"    {name} :{tag}s{span['span_id']}, {start}, {end}")
    return "\n".join(lines) + "\n"
