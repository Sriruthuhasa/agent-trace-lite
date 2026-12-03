import unittest
from types import SimpleNamespace as NS

from agent_trace import Pricing, extract_model, extract_usage


class UsageTests(unittest.TestCase):
    def test_anthropic_object_adds_cache_tokens_to_input(self):
        resp = NS(model="claude-x", usage=NS(input_tokens=50, output_tokens=10,
                                              cache_read_input_tokens=900, cache_creation_input_tokens=100))
        self.assertEqual(extract_usage(resp), {"input_tokens": 1050, "output_tokens": 10,
                                               "cached_input_tokens": 900, "cache_write_tokens": 100})
        self.assertEqual(extract_model(resp), "claude-x")

    def test_openai_chat_dict(self):
        resp = {"model": "gpt-x", "usage": {"prompt_tokens": 120, "completion_tokens": 30,
                                            "prompt_tokens_details": {"cached_tokens": 64}}}
        self.assertEqual(extract_usage(resp), {"input_tokens": 120, "output_tokens": 30,
                                               "cached_input_tokens": 64, "cache_write_tokens": 0})

    def test_openai_responses_api(self):
        resp = NS(model="gpt-y", usage=NS(input_tokens=80, output_tokens=5,
                                           input_tokens_details=NS(cached_tokens=40)))
        self.assertEqual(extract_usage(resp)["cached_input_tokens"], 40)
        self.assertEqual(extract_usage(resp)["input_tokens"], 80)

    def test_bedrock_converse(self):
        resp = {"usage": {"inputTokens": 30, "outputTokens": 7, "cacheReadInputTokens": 10}}
        self.assertEqual(extract_usage(resp), {"input_tokens": 40, "output_tokens": 7,
                                               "cached_input_tokens": 10, "cache_write_tokens": 0})

    def test_no_usage(self):
        self.assertIsNone(extract_usage({"content": "hi"}))
        self.assertIsNone(extract_usage(NS(content="hi")))
        self.assertIsNone(extract_model({}))

    def test_pricing_prefix_and_cache_prices(self):
        p = Pricing({"claude": (1.0, 2.0), "claude-big": (3.0, 15.0, 0.3, 3.75)})
        self.assertEqual(p.lookup("claude-big-2026")[0], 3.0)
        self.assertEqual(p.lookup("claude-small")[0], 1.0)
        self.assertIsNone(p.lookup("gpt"))
        usage = {"input_tokens": 1_000_000, "output_tokens": 0,
                 "cached_input_tokens": 500_000, "cache_write_tokens": 100_000}
        # 400k fresh * 3 + 500k * 0.3 + 100k * 3.75 = 1.2 + 0.15 + 0.375
        self.assertAlmostEqual(p.cost("claude-big-1", usage), 1.725)
        self.assertIsNone(p.cost("unknown", usage))

    def test_pricing_validates_rows(self):
        with self.assertRaises(ValueError):
            Pricing({"m": (1.0,)})


if __name__ == "__main__":
    unittest.main()
