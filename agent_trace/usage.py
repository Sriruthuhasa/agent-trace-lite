"""Read token usage from LLM responses and turn it into cost.

Works with Anthropic Messages, OpenAI Chat Completions, OpenAI Responses and
Amazon Bedrock Converse results, as SDK objects or plain dicts.

>>> extract_usage({"model": "m", "usage": {"input_tokens": 10, "output_tokens": 5}})
{'input_tokens': 10, 'output_tokens': 5, 'cached_input_tokens': 0, 'cache_write_tokens': 0}
>>> extract_usage({"usage": {"prompt_tokens": 7, "completion_tokens": 3,
...                          "prompt_tokens_details": {"cached_tokens": 4}}})["cached_input_tokens"]
4
>>> p = Pricing({"my-model": (3.0, 15.0)})
>>> p.cost("my-model-2026", {"input_tokens": 1_000_000, "output_tokens": 100_000})
4.5
"""

from __future__ import annotations

from typing import Any, Mapping

USAGE_KEYS = ("input_tokens", "output_tokens", "cached_input_tokens", "cache_write_tokens")


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def extract_usage(response: Any) -> dict[str, int] | None:
    """Return normalised token usage, or ``None`` if the response has none.

    Keys: ``input_tokens`` (all prompt tokens, cached ones included),
    ``output_tokens``, ``cached_input_tokens`` (read from cache) and
    ``cache_write_tokens`` (Anthropic cache creation).
    """
    usage = _get(response, "usage")
    if usage is None:
        usage = response if isinstance(response, Mapping) else None
    if usage is None:
        return None

    # Bedrock Converse: {"inputTokens", "outputTokens", "cacheReadInputTokens", ...}
    if _get(usage, "inputTokens") is not None or _get(usage, "outputTokens") is not None:
        cache_read = _int(_get(usage, "cacheReadInputTokens"))
        cache_write = _int(_get(usage, "cacheWriteInputTokens"))
        return {
            "input_tokens": _int(_get(usage, "inputTokens")) + cache_read + cache_write,
            "output_tokens": _int(_get(usage, "outputTokens")),
            "cached_input_tokens": cache_read,
            "cache_write_tokens": cache_write,
        }

    # OpenAI Chat Completions: prompt_tokens includes cached tokens.
    if _get(usage, "prompt_tokens") is not None or _get(usage, "completion_tokens") is not None:
        details = _get(usage, "prompt_tokens_details")
        return {
            "input_tokens": _int(_get(usage, "prompt_tokens")),
            "output_tokens": _int(_get(usage, "completion_tokens")),
            "cached_input_tokens": _int(_get(details, "cached_tokens")),
            "cache_write_tokens": 0,
        }

    if _get(usage, "input_tokens") is None and _get(usage, "output_tokens") is None:
        return None

    # OpenAI Responses API: input_tokens includes cached ones (input_tokens_details).
    details = _get(usage, "input_tokens_details")
    if details is not None:
        return {
            "input_tokens": _int(_get(usage, "input_tokens")),
            "output_tokens": _int(_get(usage, "output_tokens")),
            "cached_input_tokens": _int(_get(details, "cached_tokens")),
            "cache_write_tokens": 0,
        }

    # Anthropic Messages: input_tokens EXCLUDES cache reads / writes, so add them.
    cache_read = _int(_get(usage, "cache_read_input_tokens"))
    cache_write = _int(_get(usage, "cache_creation_input_tokens"))
    return {
        "input_tokens": _int(_get(usage, "input_tokens")) + cache_read + cache_write,
        "output_tokens": _int(_get(usage, "output_tokens")),
        "cached_input_tokens": cache_read,
        "cache_write_tokens": cache_write,
    }


def extract_model(response: Any) -> str | None:
    model = _get(response, "model")
    return str(model) if model else None


def add_usage(total: dict[str, int], usage: Mapping[str, int] | None) -> dict[str, int]:
    """Add ``usage`` into ``total`` in place and return it."""
    for key in USAGE_KEYS:
        total[key] = total.get(key, 0) + _int((usage or {}).get(key))
    return total


class Pricing:
    """USD prices per **million** tokens, supplied by you.

    ``prices`` maps a model name (or prefix) to ``(input, output)`` or
    ``(input, output, cached_input, cache_write)``. Lookups use the longest
    matching prefix, so ``"claude-x"`` also prices ``"claude-x-20260101"``.
    No prices are built in: providers change them, so keep your own table.
    """

    def __init__(self, prices: Mapping[str, tuple[float, ...]]):
        self.prices: dict[str, tuple[float, float, float, float]] = {}
        for model, row in prices.items():
            if len(row) not in (2, 3, 4):
                raise ValueError(f"price for {model!r} needs 2-4 numbers, got {len(row)}")
            inp, out = float(row[0]), float(row[1])
            cached = float(row[2]) if len(row) > 2 else inp
            write = float(row[3]) if len(row) > 3 else inp
            self.prices[model] = (inp, out, cached, write)

    def lookup(self, model: str | None) -> tuple[float, float, float, float] | None:
        if not model:
            return None
        if model in self.prices:
            return self.prices[model]
        best = max((m for m in self.prices if model.startswith(m)), key=len, default=None)
        return self.prices[best] if best else None

    def cost(self, model: str | None, usage: Mapping[str, int] | None) -> float | None:
        """USD cost of one call, or ``None`` when the model has no price."""
        row = self.lookup(model)
        if row is None or not usage:
            return None
        inp, out, cached, write = row
        cached_n = _int(usage.get("cached_input_tokens"))
        write_n = _int(usage.get("cache_write_tokens"))
        fresh = max(_int(usage.get("input_tokens")) - cached_n - write_n, 0)
        total = fresh * inp + cached_n * cached + write_n * write + _int(usage.get("output_tokens")) * out
        return round(total / 1_000_000, 8)
