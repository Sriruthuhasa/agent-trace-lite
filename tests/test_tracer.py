import asyncio
import io
import json
import os
import tempfile
import threading
import unittest

from agent_trace import ConsoleExporter, InMemoryExporter, JsonlExporter, Pricing, Tracer


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def tick(self, seconds):
        self.t += seconds


class TracerTests(unittest.TestCase):
    def setUp(self):
        self.mem = InMemoryExporter()
        self.clock = FakeClock()
        self.tracer = Tracer([self.mem], clock=self.clock, pricing=Pricing({"m": (2.0, 10.0)}))

    def by_name(self):
        return {s["name"]: s for s in self.mem.spans}

    def test_nesting_and_timing(self):
        with self.tracer.span("agent", kind="agent"):
            self.clock.tick(0.5)
            with self.tracer.span("llm", kind="llm"):
                self.clock.tick(1.25)
        spans = self.by_name()
        self.assertEqual(spans["llm"]["parent_id"], spans["agent"]["span_id"])
        self.assertEqual(spans["llm"]["trace_id"], spans["agent"]["trace_id"])
        self.assertEqual(spans["llm"]["duration_ms"], 1250.0)
        self.assertEqual(spans["agent"]["duration_ms"], 1750.0)
        self.assertIsNone(self.tracer.current_span())

    def test_separate_roots_get_separate_traces(self):
        with self.tracer.span("a"):
            pass
        with self.tracer.span("b"):
            pass
        self.assertNotEqual(self.mem.spans[0]["trace_id"], self.mem.spans[1]["trace_id"])

    def test_error_is_recorded_and_reraised(self):
        with self.assertRaises(ValueError):
            with self.tracer.span("agent", kind="agent"):
                with self.tracer.span("tool", kind="tool"):
                    raise ValueError("boom")
        tool = self.by_name()["tool"]
        self.assertEqual(tool["status"], "error")
        self.assertEqual(tool["error"]["type"], "ValueError")
        self.assertEqual(tool["error"]["message"], "boom")
        self.assertIn("Traceback", tool["error"]["stack"])
        self.assertEqual(self.by_name()["agent"]["status"], "error")

    def test_record_usage_accumulates_and_costs(self):
        with self.tracer.span("llm", kind="llm") as span:
            span.record_usage({"model": "m", "usage": {"input_tokens": 1000, "output_tokens": 100}})
            span.record_usage({"model": "m", "usage": {"input_tokens": 500, "output_tokens": 50}})
        llm = self.by_name()["llm"]
        self.assertEqual(llm["usage"]["input_tokens"], 1500)
        self.assertEqual(llm["usage"]["output_tokens"], 150)
        self.assertEqual(llm["model"], "m")
        self.assertAlmostEqual(llm["cost_usd"], (1500 * 2 + 150 * 10) / 1e6)

    def test_record_usage_explicit_numbers_and_unpriced_model(self):
        with self.tracer.span("llm", kind="llm") as span:
            span.record_usage(model="other", input_tokens=10, output_tokens=2)
        llm = self.by_name()["llm"]
        self.assertEqual(llm["usage"]["input_tokens"], 10)
        self.assertIsNone(llm["cost_usd"])

    def test_attributes_events_and_bad_kind(self):
        with self.tracer.span("tool", kind="tool", name_arg="x") as span:
            span.set(rows=3).event("cache_miss", key="k")
        tool = self.by_name()["tool"]
        self.assertEqual(tool["attributes"], {"name_arg": "x", "rows": 3})
        self.assertEqual(tool["events"][0]["name"], "cache_miss")
        with self.assertRaises(ValueError):
            self.tracer.span("x", kind="nope")

    def test_non_json_attributes_become_repr(self):
        with self.tracer.span("x", obj=object(), nums=(1, 2)):
            pass
        attrs = self.mem.spans[0]["attributes"]
        self.assertTrue(attrs["obj"].startswith("<object"))
        self.assertEqual(attrs["nums"], [1, 2])
        json.dumps(self.mem.spans[0])

    def test_decorator_sync_with_io_capture_and_clipping(self):
        tracer = Tracer([self.mem], capture_io=True, max_io_chars=5)

        @tracer.trace(kind="tool")
        def echo(text, times=1):
            return text * times

        self.assertEqual(echo("ab", times=4), "abababab")
        span = self.mem.spans[0]
        self.assertEqual(span["name"], "TracerTests.test_decorator_sync_with_io_capture_and_clipping.<locals>.echo")
        self.assertEqual(span["attributes"]["input"], {"text": "ab", "times": 4})
        self.assertEqual(span["attributes"]["output"], "ababa...[+3 chars]")

    def test_decorator_async_and_task_isolation(self):
        @self.tracer.trace("step", kind="chain")
        async def step(i):
            await asyncio.sleep(0.01 * (3 - i))
            with self.tracer.span(f"inner{i}", kind="llm"):
                await asyncio.sleep(0)
            return i

        async def main():
            async def run(i):
                with self.tracer.span(f"root{i}", kind="agent"):
                    return await step(i)
            return await asyncio.gather(run(1), run(2))

        self.assertEqual(asyncio.run(main()), [1, 2])
        spans = self.by_name()
        for i in (1, 2):
            self.assertEqual(spans[f"inner{i}"]["trace_id"], spans[f"root{i}"]["trace_id"])
        self.assertNotEqual(spans["root1"]["trace_id"], spans["root2"]["trace_id"])

    def test_wrap_carries_context_into_threads(self):
        results = {}
        with self.tracer.span("root", kind="agent") as root:
            def work():
                with self.tracer.span("threaded", kind="tool"):
                    pass
            t1 = threading.Thread(target=self.tracer.wrap(work))
            t1.start()
            t1.join()
            results["root"] = root.span_id
        self.assertEqual(self.by_name()["threaded"]["parent_id"], results["root"])

    def test_sampling_is_per_trace(self):
        tracer = Tracer([self.mem], sample_rate=0.0)
        with tracer.span("root"):
            with tracer.span("child"):
                pass
        self.assertEqual(self.mem.spans, [])
        with self.assertRaises(ValueError):
            Tracer(sample_rate=1.5)

    def test_redact_and_failing_exporter(self):
        class Broken:
            def export(self, span):
                raise RuntimeError("disk full")

        def redact(span):
            span["attributes"].pop("api_key", None)
            return span

        tracer = Tracer([Broken(), self.mem], redact=redact)
        with tracer.span("x", api_key="secret", ok=1):
            pass
        self.assertEqual(self.mem.spans[0]["attributes"], {"ok": 1})
        self.assertEqual(tracer.export_errors, 1)

    def test_finish_is_idempotent(self):
        span = self.tracer.span("manual")
        span.finish()
        span.finish()
        self.assertEqual(len(self.mem.spans), 1)


class ExporterTests(unittest.TestCase):
    def test_jsonl_exporter_threads_and_buffering(self):
        path = os.path.join(tempfile.mkdtemp(), "t.jsonl")
        exporter = JsonlExporter(path, flush_every=10)
        tracer = Tracer([exporter])

        def work(i):
            with tracer.span(f"s{i}"):
                pass
        threads = [threading.Thread(target=work, args=(i,)) for i in range(25)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        tracer.flush()
        with open(path, encoding="utf-8") as fh:
            names = sorted(json.loads(line)["name"] for line in fh)
        self.assertEqual(names, sorted(f"s{i}" for i in range(25)))

    def test_console_exporter_prints_on_root_end(self):
        out = io.StringIO()
        tracer = Tracer([ConsoleExporter(out)])
        with tracer.span("agent", kind="agent"):
            with tracer.span("search", kind="tool"):
                pass
            self.assertEqual(out.getvalue(), "")
        text = out.getvalue()
        self.assertIn("agent [agent]", text)
        self.assertIn("└─ search [tool]", text)


if __name__ == "__main__":
    unittest.main()
