"""Offline demo: a tiny RAG agent with a fake LLM, traced end to end.

Run: python examples/demo.py   (no API key, no network)
"""

import asyncio
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_trace import (ConsoleExporter, JsonlExporter, Pricing, Tracer, load_jsonl,  # noqa: E402
                         summarize, top_spans)

# Example prices (USD per million tokens) - replace with your provider's current prices.
pricing = Pricing({"demo-large": (3.0, 15.0, 0.3), "demo-small": (0.25, 1.25)})
path = os.path.join(tempfile.mkdtemp(), "traces.jsonl")
tracer = Tracer(exporters=[JsonlExporter(path), ConsoleExporter()], pricing=pricing, capture_io=True)

DOCS = {"refund": "Refunds are issued within 5 business days.", "shipping": "Orders ship in 2 days."}


def fake_llm(model, prompt):
    """Stands in for client.messages.create(...); returns an Anthropic-shaped dict."""
    time.sleep(0.03 if model == "demo-large" else 0.01)
    return {"model": model, "content": f"Answer based on: {prompt[:40]}",
            "usage": {"input_tokens": len(prompt.split()) * 4, "output_tokens": 60,
                      "cache_read_input_tokens": 200 if model == "demo-large" else 0}}


@tracer.trace(kind="retrieval")
def retrieve(query):
    return [text for key, text in DOCS.items() if key in query.lower()]


@tracer.trace(kind="tool")
def lookup_order(order_id):
    if order_id == "bad":
        raise KeyError("order not found")
    return {"order_id": order_id, "status": "shipped"}


def llm(model, prompt):
    with tracer.span("llm.generate", kind="llm", prompt_chars=len(prompt)) as span:
        response = fake_llm(model, prompt)
        span.record_usage(response)
        return response["content"]


async def answer(question, order_id):
    with tracer.span("support-agent", kind="agent", question=question):
        route = llm("demo-small", f"Classify: {question}")
        docs = retrieve(question)
        try:
            # Tool runs in a worker thread; wrap() keeps it inside this trace.
            loop = asyncio.get_running_loop()
            with ThreadPoolExecutor() as pool:
                order = await loop.run_in_executor(pool, tracer.wrap(lookup_order), order_id)
        except KeyError:
            order = None
        context = " ".join(docs) + (f" Order: {order}" if order else "")
        return llm("demo-large", f"{route}\nContext: {context}\nQuestion: {question}")


async def main():
    await asyncio.gather(answer("Where is my refund?", "A17"), answer("Shipping time?", "bad"))
    tracer.flush()
    spans = load_jsonl(path)
    report = summarize(spans)
    print(f"\n{report['traces']} traces, {report['spans']} spans, "
          f"{report['error_traces']} with errors, total ${report['total_cost_usd']:.6f}")
    for model, row in report["by_model"].items():
        print(f"  {model}: {row['calls']} calls, in={row['input_tokens']} out={row['output_tokens']} "
              f"cached={row['cached_input_tokens']} ${row['cost_usd']:.6f}")
    slowest = top_spans(spans, by="cost", n=1)[0]
    print(f"most expensive span: {slowest['name']} ({slowest['model']}) ${slowest['cost_usd']:.6f}")
    print(f"spans saved to {path}  ->  python -m agent_trace summary {path}")


asyncio.run(main())
