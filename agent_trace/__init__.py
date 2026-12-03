"""agent-trace-lite: dependency-free tracing, token and cost accounting for LLM agents."""

from .analysis import (group_traces, load_jsonl, percentile, render_tree, self_time_ms,
                       summarize, summarize_trace, to_mermaid_gantt, top_spans)
from .exporters import ConsoleExporter, InMemoryExporter, JsonlExporter
from .tracer import KINDS, Span, Tracer
from .usage import Pricing, extract_model, extract_usage

__all__ = [
    "KINDS", "Span", "Tracer", "Pricing", "extract_usage", "extract_model",
    "InMemoryExporter", "JsonlExporter", "ConsoleExporter",
    "load_jsonl", "group_traces", "summarize", "summarize_trace", "top_spans",
    "self_time_ms", "render_tree", "to_mermaid_gantt", "percentile",
]
__version__ = "0.1.0"
