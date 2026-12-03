# agent-trace-lite

**Tracing, token and cost accounting for LLM agents**, in plain Python (3.10+, no dependencies).

When an agent is slow or expensive, you need to know which step caused it: the planner call, a tool
that timed out, a retrieval step, or a retry loop. `agent-trace-lite` records every step as a span
(nested, timed, with token usage and USD cost), writes them to JSONL, and gives you a tree view,
latency percentiles, per-model cost and a Mermaid timeline.

```
support-agent [agent] 57ms tokens=444 $0.001352
├─ llm.generate [llm] 11ms demo-small in=20 out=60 $0.000080
├─ retrieve [retrieval] 0ms
├─ lookup_order [tool] 0ms
└─ llm.generate [llm] 30ms demo-large in=304 out=60 cached=200 $0.001272
```

## Features

- **Spans** as context managers or a decorator (`@tracer.trace(kind="tool")`) for sync and async
  functions. Kinds: `agent`, `chain`, `llm`, `tool`, `retrieval`, `embedding`, `guardrail`, `other`.
- **Correct nesting with asyncio**: parents are tracked with `contextvars`, so concurrent agent runs
  in `asyncio.gather` never mix. `tracer.wrap(fn)` carries the current span into worker threads.
- **Token usage from real responses**: `span.record_usage(response)` reads Anthropic Messages
  (adds cache read / cache write tokens), OpenAI Chat Completions, OpenAI Responses and Amazon Bedrock
  Converse, as SDK objects or dicts. Repeated calls add up (retry loops).
- **Cost**: `Pricing({"model-prefix": (input, output, cached_input, cache_write)})`, USD per million
  tokens, longest-prefix match. No prices are built in, because providers change them; keep your own table.
- **Errors**: exceptions are recorded (type, message, stack) and re-raised; the status bubbles up
  to every open parent span.
- **Optional input/output capture** with length clipping, a `redact` hook for PII, and per-trace
  **sampling** (decided once at the root, deterministic by trace id).
- **Exporters**: in-memory, thread-safe JSONL (with buffering), console tree. A failing exporter never
  breaks the agent; failures are counted in `tracer.export_errors`.
- **Analysis**: `summarize()` (per trace, p50/p95 latency per kind, tokens and cost per model, error
  traces), `top_spans()` by duration / cost / tokens, `self_time_ms()` (time a span spent outside its
  children, overlapping children merged), `render_tree()`, `to_mermaid_gantt()`.
- **CLI**: `python -m agent_trace summary | tree | top | gantt traces.jsonl`.
- 31 unit tests + doctests, CI on Python 3.10 / 3.12 / 3.13.

## Quick start

```python
from anthropic import Anthropic
from agent_trace import JsonlExporter, Pricing, Tracer

client = Anthropic()
pricing = Pricing({"claude-model-name": (3.0, 15.0)})   # your current prices, USD per 1M tokens
tracer = Tracer([JsonlExporter("traces.jsonl")], pricing=pricing)

@tracer.trace(kind="tool")
def search_docs(query: str) -> list[str]:
    ...

def ask(question: str) -> str:
    with tracer.span("rag-agent", kind="agent", question=question):
        docs = search_docs(question)
        with tracer.span("answer", kind="llm") as span:
            response = client.messages.create(
                model="claude-model-name", max_tokens=500,
                messages=[{"role": "user", "content": f"{docs}\n\n{question}"}],
            )
            span.record_usage(response)          # tokens, model and cost
        return response.content[0].text
```

The same `record_usage(response)` call works with an OpenAI or Bedrock Converse response.

Then look at the results:

```bash
python -m agent_trace summary traces.jsonl            # JSON report: latency, tokens, cost, errors
python -m agent_trace tree traces.jsonl --trace 3fa9   # one trace as a tree (id prefix is enough)
python -m agent_trace top traces.jsonl --by cost -n 5  # most expensive spans
python -m agent_trace gantt traces.jsonl > trace.mmd   # Mermaid timeline
```

## Offline demo

```bash
python examples/demo.py
```

Runs two concurrent support-agent requests with a fake LLM (no API key), one of them with a failing
tool call in a worker thread, prints both trees, then the per-model cost report.

## Span format (one JSON line each)

```json
{"trace_id": "...", "span_id": "...", "parent_id": "...", "name": "answer", "kind": "llm",
 "start": 1764720000.12, "end": 1764720001.47, "duration_ms": 1350.0, "status": "ok", "error": null,
 "model": "claude-model-name", "usage": {"input_tokens": 1200, "output_tokens": 180,
 "cached_input_tokens": 0, "cache_write_tokens": 0}, "cost_usd": 0.0063, "attributes": {}, "events": []}
```

`input_tokens` always means *all* prompt tokens (cached ones included), for every provider, so
numbers from different providers can be compared.

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT
