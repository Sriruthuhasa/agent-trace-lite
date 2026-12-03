import contextlib
import io
import json
import os
import tempfile
import unittest

from agent_trace import (load_jsonl, render_tree, self_time_ms, summarize, to_mermaid_gantt,
                         top_spans)
from agent_trace.__main__ import main


def span(sid, parent, name, kind, start, end, trace="t1", status="ok", usage=None, cost=None, model=None):
    return {"trace_id": trace, "span_id": sid, "parent_id": parent, "name": name, "kind": kind,
            "start": start, "end": end, "duration_ms": round((end - start) * 1000, 3), "status": status,
            "error": {"type": "TimeoutError", "message": "slow"} if status == "error" else None,
            "model": model, "usage": usage, "cost_usd": cost, "attributes": {}, "events": []}


SPANS = [
    span("a", None, "agent", "agent", 0.0, 10.0),
    span("b", "a", "plan", "llm", 0.0, 3.0, usage={"input_tokens": 1000, "output_tokens": 200}, cost=0.006, model="big"),
    span("c", "a", "search", "tool", 3.0, 5.0),
    span("d", "a", "fetch", "tool", 4.0, 6.0, status="error"),
    span("e", "a", "answer", "llm", 6.0, 9.5, usage={"input_tokens": 3000, "output_tokens": 500,
                                                       "cached_input_tokens": 2000}, cost=0.0105, model="big"),
    span("f", None, "agent", "agent", 20.0, 21.0, trace="t2"),
    span("g", "f", "quick", "llm", 20.0, 20.8, trace="t2", usage={"input_tokens": 100, "output_tokens": 10},
         cost=0.0001, model="small"),
]


class AnalysisTests(unittest.TestCase):
    def test_summarize(self):
        report = summarize(SPANS)
        self.assertEqual(report["traces"], 2)
        self.assertEqual(report["error_traces"], 1)
        self.assertAlmostEqual(report["total_cost_usd"], 0.0166)
        self.assertEqual(report["total_tokens"], 4810)
        self.assertEqual(report["by_model"]["big"]["calls"], 2)
        self.assertEqual(report["by_model"]["big"]["cached_input_tokens"], 2000)
        self.assertEqual(report["by_kind"]["tool"]["errors"], 1)
        self.assertEqual(report["by_kind"]["llm"]["count"], 3)
        t1 = next(t for t in report["per_trace"] if t["trace_id"] == "t1")
        self.assertEqual(t1["duration_ms"], 10000.0)
        self.assertEqual((t1["llm_calls"], t1["tool_calls"], t1["error_spans"]), (2, 2, ["fetch"]))

    def test_summary_without_prices(self):
        report = summarize([span("x", None, "a", "agent", 0, 1)])
        self.assertIsNone(report["total_cost_usd"])
        self.assertIsNone(report["per_trace"][0]["cost_usd"])

    def test_self_time_merges_overlapping_children(self):
        st = self_time_ms(SPANS)
        # children cover 0-3, 3-6 (search+fetch overlap), 6-9.5 => 9.5 s covered of 10 s
        self.assertEqual(st["a"], 500.0)
        self.assertEqual(st["b"], 3000.0)

    def test_top_spans(self):
        self.assertEqual([s["name"] for s in top_spans(SPANS, "cost", 2)], ["answer", "plan"])
        self.assertEqual(top_spans(SPANS, "tokens", 1)[0]["name"], "answer")
        self.assertEqual(top_spans(SPANS, "duration", 1)[0]["name"], "agent")
        with self.assertRaises(ValueError):
            top_spans(SPANS, "vibes")

    def test_render_tree(self):
        text = render_tree([s for s in SPANS if s["trace_id"] == "t1"])
        lines = text.splitlines()
        self.assertTrue(lines[0].startswith("agent [agent] 10000ms tokens=4700 $0.016500"))
        self.assertEqual(lines[1], "├─ plan [llm] 3000ms big in=1000 out=200 $0.006000")
        self.assertIn("ERROR TimeoutError: slow", lines[3])
        self.assertIn("cached=2000", lines[4])
        self.assertTrue(lines[4].startswith("└─ answer"))

    def test_orphan_span_is_shown_as_root(self):
        text = render_tree([span("z", "missing", "lonely", "tool", 0, 1)])
        self.assertTrue(text.startswith("lonely [tool]"))

    def test_mermaid_gantt(self):
        chart = to_mermaid_gantt([s for s in SPANS if s["trace_id"] == "t1"])
        self.assertIn("section tool", chart)
        self.assertIn("fetch :crit, sd, 4000, 6000", chart)
        self.assertIn("plan :sb, 0, 3000", chart)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "t.jsonl")
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(json.dumps(s) for s in SPANS) + "\n\n")

    def run_cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(list(args))
        return code, out.getvalue()

    def test_summary_tree_top_gantt(self):
        code, out = self.run_cli("summary", self.path)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["traces"], 2)
        self.assertNotIn("per_trace", json.loads(out))
        _, out = self.run_cli("tree", self.path, "--trace", "t2")
        self.assertIn("quick [llm]", out)
        self.assertNotIn("plan", out)
        _, out = self.run_cli("top", self.path, "--by", "cost", "-n", "1")
        self.assertIn("answer", out)
        _, out = self.run_cli("gantt", self.path)
        self.assertTrue(out.startswith("gantt"))

    def test_bad_file(self):
        bad = os.path.join(tempfile.mkdtemp(), "bad.jsonl")
        with open(bad, "w") as fh:
            fh.write('{"ok": 1}\nnot json\n')
        with self.assertRaises(ValueError) as cm:
            load_jsonl(bad)
        self.assertIn(":2:", str(cm.exception))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main(["summary", bad]), 2)


if __name__ == "__main__":
    unittest.main()
