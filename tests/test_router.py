import asyncio
import json

import pytest

from app.config import MODELS
from app.router import Judge, LatencyTracker, Router, fallback_chain, heuristic_complexity

HAIKU, SONNET, OPUS = "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"


def req(text, **kw):
    return {"messages": [{"role": "user", "content": text}], "max_tokens": 256, **kw}


class FakeJudgeProvider:
    """Stands in for the Anthropic client's structured-output judge call."""

    def __init__(self, verdict="complex", fail=False, delay=0.0):
        self.verdict, self.fail, self.delay, self.calls = verdict, fail, delay, 0

    async def judge(self, system, prompt, schema, model, max_tokens=200):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("judge down")
        assert schema["properties"]["complexity"]["enum"] == ["simple", "moderate", "complex"]
        return json.dumps({"complexity": self.verdict, "confidence": 0.9, "reason": "fake"}), {
            "input_tokens": 300,
            "output_tokens": 20,
        }


def make_router(judge_provider=None, open_models=(), threshold=0.7, latency=None):
    judge = Judge(judge_provider, HAIKU, timeout_s=0.5) if judge_provider else None
    return Router(judge, latency or LatencyTracker(), lambda m: m in open_models, threshold)


# --- heuristics --------------------------------------------------------------
def test_heuristics_simple_question():
    h = heuristic_complexity(req("What is the capital of France?"))
    assert h.complexity == "simple" and h.confidence >= 0.7


def test_heuristics_complex_prompt():
    h = heuristic_complexity(
        req("Design a distributed rate limiter. Analyze the trade-offs and prove correctness step by step.")
    )
    assert h.complexity == "complex"
    assert h.features["complex_terms"]


def test_heuristics_code_and_length_raise_score():
    short = heuristic_complexity(req("Fix this")).score
    code = heuristic_complexity(req("Fix this\n```python\n" + "x = 1\n" * 400 + "```")).score
    assert code > short


# --- policies ----------------------------------------------------------------
async def test_auto_routes_by_complexity():
    r = make_router()
    assert (await r.route(req("hi"))).model == HAIKU
    d = await r.route(req("Design a system architecture, analyze trade-offs and prove it step by step."))
    assert d.model == OPUS and d.complexity == "complex"


async def test_cheapest_and_best_skip_classification():
    jp = FakeJudgeProvider()
    r = make_router(jp)
    d1 = await r.route(req("Design and prove a distributed consensus algorithm"), policy="cheapest")
    d2 = await r.route(req("hi"), policy="best")
    assert d1.model == HAIKU and d2.model == OPUS
    assert d1.complexity is None and jp.calls == 0


async def test_pinned_model_wins():
    d = await make_router().route(req("hi"), pinned_model=OPUS)
    assert d.model == OPUS and d.reason == "caller pinned model"


async def test_latency_policy_steps_down_until_slo_met():
    lat = LatencyTracker(min_samples=1)
    for _ in range(5):
        lat.observe(OPUS, 9000)
        lat.observe(SONNET, 2500)
        lat.observe(HAIKU, 400)
    r = make_router(latency=lat)
    complex_req = req("Design a system architecture, analyze trade-offs and prove it step by step.")
    assert (await r.route(complex_req, policy="latency", latency_slo_ms=3000)).model == SONNET
    assert (await r.route(complex_req, policy="latency", latency_slo_ms=1000)).model == HAIKU
    assert (await r.route(complex_req, policy="latency", latency_slo_ms=20000)).model == OPUS


async def test_budget_pressure_downgrades_one_tier():
    r = make_router()
    d = await r.route(req("Design a system architecture, analyze trade-offs and prove it step by step."), budget_pressure=0.9)
    assert d.model == SONNET and "budget pressure" in d.reason


async def test_unknown_policy_rejected():
    with pytest.raises(ValueError):
        await make_router().route(req("hi"), policy="yolo")


# --- judge -------------------------------------------------------------------
async def test_judge_called_only_when_heuristics_uncertain():
    jp = FakeJudgeProvider(verdict="complex")
    r = make_router(jp, threshold=0.7)
    confident = await r.route(req("hi"))
    assert jp.calls == 0 and not confident.judge_used
    # Middle-band prompt: medium length, no strong signals either way.
    uncertain = req("Please write a short cover letter for a junior data analyst role at a retail company, mentioning SQL and Excel.")
    h = heuristic_complexity(uncertain)
    assert h.confidence < 0.7
    d = await r.route(uncertain)
    assert jp.calls == 1 and d.judge_used and d.model == OPUS
    assert d.judge_cost_usd > 0
    # Second identical request is served from the judge's own cache.
    d2 = await r.route(uncertain)
    assert jp.calls == 1 and d2.judge_cost_usd == 0


async def test_judge_failure_falls_back_to_heuristics():
    for jp in (FakeJudgeProvider(fail=True), FakeJudgeProvider(delay=2.0)):
        r = make_router(jp, threshold=1.01)  # always consult the judge
        d = await r.route(req("hi"))
        assert d.model == HAIKU
        assert any("judge unavailable" in t for t in d.trace)


# --- chains & breakers ---------------------------------------------------------
def test_fallback_chain_goes_down_the_ladder():
    assert fallback_chain(OPUS) == [OPUS, SONNET, HAIKU]
    assert fallback_chain(SONNET) == [SONNET, HAIKU]
    assert fallback_chain(HAIKU) == [HAIKU, SONNET]


async def test_open_breaker_moves_model_to_back_of_chain():
    r = make_router(open_models={OPUS})
    d = await r.route(req("x"), policy="best")
    assert d.model == SONNET and d.chain[-1] == OPUS
    assert "breaker open" in d.reason


def test_catalog_has_three_tiers():
    assert sorted(m.tier for m in MODELS.values()) == [0, 1, 2]
