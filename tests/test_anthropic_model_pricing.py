"""Prices of the Claude models, from https://platform.claude.com/docs/en/about-claude/pricing."""
import pytest

from gpt_researcher.utils.costs import calculate_llm_cost

MTOK = 1_000_000


def _cost(model, request_options=None, **usage):
    return calculate_llm_cost(
        llm_provider="anthropic",
        model=model,
        input_content="",
        output_content="",
        response_metadata={"usage": {"input_tokens": 0, "output_tokens": 0, **usage}},
        request_options=request_options,
    )


@pytest.mark.parametrize(
    ("model", "input_price", "cache_read_price", "output_price"),
    [
        ("claude-fable-5-2", 8, 0.20, 40),
        ("claude-mythos-5-2", 8, 0.20, 40),
        ("claude-fable-5-1", 10, 0.25, 50),
        ("claude-fable-5", 10, 1, 50),
        ("claude-opus-5-6", 4, 0.20, 20),
        ("claude-opus-5-5", 4, 0.20, 20),
        ("claude-opus-5", 5, 0.50, 25),
        ("claude-opus-4-8", 5, 0.50, 25),
        ("claude-opus-4-7", 5, 0.50, 25),
        ("claude-opus-4-1", 15, 1.50, 75),
        ("claude-sonnet-5-6", 2, 0.10, 10),
        ("claude-sonnet-5-5", 2, 0.10, 10),
        ("claude-sonnet-5", 2, 0.20, 10),
        ("claude-sonnet-4-6", 3, 0.30, 15),
        ("claude-haiku-4-5", 1, 0.10, 5),
    ],
)
def test_model_prices(model, input_price, cache_read_price, output_price):
    assert _cost(model, input_tokens=MTOK) == pytest.approx(input_price)
    assert _cost(model, cache_read_input_tokens=MTOK) == pytest.approx(cache_read_price)
    assert _cost(model, output_tokens=MTOK) == pytest.approx(output_price)


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        ({"input_tokens": 100_000, "output_tokens": 1_000}, 0.0105),
        ({"input_tokens": 100_001, "output_tokens": 1_000}, 0.0525005),
        # Cached tokens count towards the prompt length.
        ({"input_tokens": 1_000, "cache_read_input_tokens": 100_000}, 0.0055),
        ({"input_tokens": 1_000, "cache_creation_input_tokens": 100_000}, 0.063),
    ],
)
def test_haiku_5_5_costs_more_for_long_prompts(usage, expected):
    assert _cost("claude-haiku-5-5", **usage) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("model", "multiplier"),
    [
        ("claude-opus-5-6", 1.1),
        ("claude-sonnet-5-6", 1.1),
        ("claude-haiku-5-5", 1.1),
        ("claude-opus-4-8", 1.1),
        ("claude-haiku-4-5", 1.0),
    ],
)
def test_us_inference_multiplier(model, multiplier):
    usage = {"input_tokens": 1_000, "output_tokens": 1_000}
    us_cost = _cost(model, request_options={"inference_geo": "us"}, **usage)
    assert us_cost == pytest.approx(_cost(model, **usage) * multiplier)
