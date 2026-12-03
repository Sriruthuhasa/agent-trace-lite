"""Command line: python -m agent_trace {summary,tree,top,gantt} traces.jsonl"""

from __future__ import annotations

import argparse
import json
import sys

from .analysis import group_traces, load_jsonl, render_tree, summarize, to_mermaid_gantt, top_spans


def _pick(spans, trace_id):
    traces = group_traces(spans)
    if trace_id is None:
        return spans
    matches = [t for t in traces if t.startswith(trace_id)]
    if len(matches) != 1:
        raise SystemExit(f"trace id {trace_id!r} matched {len(matches)} traces")
    return traces[matches[0]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent_trace", description="Analyse agent trace JSONL files.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("summary", help="latency, tokens, cost and errors")
    p.add_argument("file")
    p.add_argument("--per-trace", action="store_true", help="include one row per trace")

    p = sub.add_parser("tree", help="print traces as trees")
    p.add_argument("file")
    p.add_argument("--trace", help="trace id (or prefix)")

    p = sub.add_parser("top", help="most expensive spans")
    p.add_argument("file")
    p.add_argument("--by", choices=["duration", "cost", "tokens"], default="duration")
    p.add_argument("-n", type=int, default=5)

    p = sub.add_parser("gantt", help="Mermaid gantt chart of one trace")
    p.add_argument("file")
    p.add_argument("--trace", help="trace id (or prefix); default: the first trace")

    args = parser.parse_args(argv)
    try:
        spans = load_jsonl(args.file)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.cmd == "summary":
        report = summarize(spans)
        if not args.per_trace:
            report.pop("per_trace")
        print(json.dumps(report, indent=2))
    elif args.cmd == "tree":
        print(render_tree(_pick(spans, args.trace)))
    elif args.cmd == "top":
        for span in top_spans(spans, by=args.by, n=args.n):
            usage = span.get("usage") or {}
            print(f"{span.get('duration_ms') or 0:>10.1f}ms  "
                  f"{usage.get('input_tokens', 0) + usage.get('output_tokens', 0):>7} tok  "
                  f"${span.get('cost_usd') or 0:.6f}  {span['kind']:<9} {span['name']}  "
                  f"({span['trace_id'][:8]})")
    elif args.cmd == "gantt":
        traces = group_traces(spans)
        chosen = _pick(spans, args.trace) if args.trace else next(iter(traces.values()), [])
        print(to_mermaid_gantt(chosen), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
