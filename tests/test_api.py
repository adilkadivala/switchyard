"""End-to-end tests through FastAPI with a mocked Anthropic client."""

import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from app.main import build_gateway, create_app
from app.provider import AnthropicProvider

from .conftest import FakeEmbedder

HAIKU, SONNET, OPUS = "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"
SIMPLE = "What is the capital of France?"
COMPLEX = "Design a distributed rate limiter, analyze the trade-offs and prove correctness step by step."


class Obj(SimpleNamespace):
    def model_dump(self, **_):
        return self._data


def obj(data):
    o = Obj()
    o._data = data
    return o


def overloaded():
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.APIStatusError("Overloaded", response=httpx2.Response(529, request=req), body=None)


class FakeMessages:
    def __init__(self, fail_models=(), bad_request=False):
        self.fail_models = set(fail_models)
        self.bad_request = bad_request
        self.calls = []

    async def create(self, **kw):
        self.calls.append(kw)
        model = kw["model"]
        if self.bad_request:
            req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
            raise anthropic.BadRequestError("bad", response=httpx2.Response(400, request=req), body=None)
        if model in self.fail_models:
            raise overloaded()
        text = f"answer from {model}"
        usage = {"input_tokens": 100, "output_tokens": 50, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        if kw.get("stream"):
            events = [
                {"type": "message_start", "message": {"id": "m1", "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None, "usage": {**usage, "output_tokens": 0}}},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "answer "}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": f"from {model}"}},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 50}},
                {"type": "message_stop"},
            ]

            async def gen():
                for e in events:
                    yield obj(e)

            return gen()
        return obj({"id": "m1", "type": "message", "role": "assistant", "model": model, "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "usage": usage})


def make_client(settings, fake=None, **overrides):
    for k, v in overrides.items():
        setattr(settings, k, v)
    settings.mock_llm = False
    settings.anthropic_api_key = "sk-test"
    settings.judge_enabled = False
    fake = fake or FakeMessages()
    provider = AnthropicProvider(settings, client=SimpleNamespace(messages=fake))
    gw = build_gateway(settings, provider=provider, embedder=FakeEmbedder())
    return TestClient(create_app(settings, gw)), fake, gw


def post(client, text=SIMPLE, key="demo-key", headers=None, **body):
    return client.post(
        "/v1/messages",
        headers={"x-api-key": key, **(headers or {})},
        json={"messages": [{"role": "user", "content": text}], **body},
    )


def test_auth_required(settings):
    c, _, _ = make_client(settings)
    assert post(c, key="wrong").status_code == 401
    assert c.get("/health").status_code == 200


def test_routes_simple_to_haiku_and_complex_to_opus(settings):
    c, fake, _ = make_client(settings)
    r1 = post(c, SIMPLE)
    r2 = post(c, COMPLEX)
    assert r1.status_code == 200 and r1.json()["gateway"]["served_model"] == HAIKU
    assert r2.json()["gateway"]["served_model"] == OPUS
    assert r1.headers["x-gateway-model"] == HAIKU
    # Gateway-only fields never reach Anthropic; demo max_tokens cap is enforced.
    sent = fake.calls[0]
    assert sent["model"] == HAIKU and sent["max_tokens"] <= 512
    assert "routing" not in sent and "routing" not in sent.get("extra_body", {})
    assert sent["output_config"]["effort"] == "low"
    # Opus gets refusal fallbacks via the beta header.
    assert fake.calls[1]["extra_body"]["fallbacks"] == "default"


def test_cost_and_savings_vs_opus(settings):
    c, _, _ = make_client(settings)
    g = post(c, SIMPLE).json()["gateway"]
    # 100 in / 50 out on Haiku vs Opus
    assert g["cost_usd"] == pytest.approx((100 * 0.10 + 50 * 0.50) / 1e6)
    assert g["baseline_cost_usd"] == pytest.approx((100 * 4 + 50 * 20) / 1e6)
    assert g["saved_usd"] > 0


def test_exact_then_semantic_cache(settings):
    c, fake, _ = make_client(settings)
    post(c, "what is the capital of australia")
    r2 = post(c, "what is the capital of australia")
    r3 = post(c, "what is the capital city of australia")
    assert r2.json()["gateway"]["cache"] == "exact" and r2.json()["gateway"]["cost_usd"] == 0
    assert r3.json()["gateway"]["cache"] == "semantic"
    assert len(fake.calls) == 1
    # Another tenant never sees these entries.
    assert post(c, "what is the capital of australia", key="team-secret").json()["gateway"]["cache"] == "none"


def test_pii_redacted_before_provider(settings):
    c, fake, _ = make_client(settings)
    r = post(c, "Email me at jane@example.com")
    assert r.json()["gateway"]["pii_redactions"] == {"EMAIL": 1}
    assert "jane@example.com" not in json.dumps(fake.calls[0])


def test_fallback_when_primary_fails(settings):
    c, fake, _ = make_client(settings, FakeMessages(fail_models={OPUS}))
    g = post(c, COMPLEX).json()["gateway"]
    assert g["routed_model"] == OPUS and g["served_model"] == SONNET and g["fallback_used"]
    # Overloaded = fail over immediately, no same-model retry.
    assert [a["outcome"] for a in g["attempts"]] == ["overloaded", "ok"]


def test_chaos_header_triggers_fallback(settings):
    c, fake, _ = make_client(settings)
    g = post(c, COMPLEX, headers={"x-chaos": "error=1;models=opus"}).json()["gateway"]
    assert g["served_model"] == SONNET and g["attempts"][0]["injected"]
    assert all(call["model"] != OPUS for call in fake.calls)  # chaos fired before the network


def test_breaker_opens_and_router_skips_model(settings):
    c, fake, gw = make_client(settings, FakeMessages(fail_models={OPUS}))
    for _ in range(4):
        post(c, COMPLEX)
    assert gw.breakers.get(OPUS).state.value == "open"
    n = len(fake.calls)
    g = post(c, COMPLEX + " again").json()["gateway"]
    assert g["served_model"] == SONNET and "breaker open" in g["route"]["reason"]
    assert all(call["model"] != OPUS for call in fake.calls[n:])
    health = c.get("/health").json()
    assert {b["model"]: b["state"] for b in health["breakers"]}[OPUS] == "open"


def test_degraded_mode_when_everything_fails(settings):
    c, _, _ = make_client(settings, FakeMessages(fail_models={HAIKU, SONNET, OPUS}))
    r = post(c, COMPLEX)
    assert r.status_code == 503
    body = r.json()
    assert body["error"]["type"] == "overloaded_error" and body["gateway"]["degraded"]


def test_bad_request_is_not_retried_or_failed_over(settings):
    c, fake, _ = make_client(settings, FakeMessages(bad_request=True))
    r = post(c, SIMPLE)
    assert r.status_code == 400 and len(fake.calls) == 1


def test_global_spend_cap_blocks_before_calling_provider(settings):
    c, fake, gw = make_client(settings, global_spend_cap_usd=0.0001)
    r = post(c, COMPLEX)
    assert r.status_code == 402 and r.json()["error"]["type"] == "budget_exceeded_error"
    assert fake.calls == []


def test_rate_limit_per_key(settings):
    c, _, _ = make_client(settings, demo_rpm=2)
    assert post(c, "a").status_code == 200
    assert post(c, "b").status_code == 200
    r = post(c, "c")
    assert r.status_code == 429 and "retry-after" in r.headers
    assert post(c, "d", key="team-secret").status_code == 200


def test_policy_and_pinned_model(settings):
    c, _, _ = make_client(settings)
    assert post(c, COMPLEX, routing={"policy": "cheapest"}).json()["gateway"]["served_model"] == HAIKU
    assert post(c, SIMPLE, routing={"policy": "best"}).json()["gateway"]["served_model"] == OPUS
    assert post(c, SIMPLE, model="sonnet").json()["gateway"]["served_model"] == SONNET
    assert post(c, SIMPLE, model="gpt-4").status_code == 400


def test_streaming_sse(settings):
    c, _, _ = make_client(settings)
    with c.stream("POST", "/v1/messages", headers={"x-api-key": "demo-key"}, json={"stream": True, "messages": [{"role": "user", "content": SIMPLE}]}) as r:
        assert r.status_code == 200 and r.headers["x-gateway-model"] == HAIKU
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    types = [e["type"] for e in events]
    assert types[0] == "message_start" and "message_stop" in types and types[-1] == "gateway"
    text = "".join(e["delta"]["text"] for e in events if e["type"] == "content_block_delta")
    assert text == f"answer from {HAIKU}"
    assert events[-1]["gateway"]["cost_usd"] > 0
    # The streamed answer was cached: a non-streaming repeat is an exact hit,
    # and a streaming repeat is replayed as SSE from cache.
    assert post(c, SIMPLE).json()["gateway"]["cache"] == "exact"
    with c.stream("POST", "/v1/messages", headers={"x-api-key": "demo-key"}, json={"stream": True, "messages": [{"role": "user", "content": SIMPLE}]}) as r:
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    assert events[-1]["gateway"]["cache"] == "exact"


def test_streaming_fails_over_before_first_byte(settings):
    c, _, _ = make_client(settings, FakeMessages(fail_models={OPUS}))
    with c.stream("POST", "/v1/messages", headers={"x-api-key": "demo-key"}, json={"stream": True, "messages": [{"role": "user", "content": COMPLEX}]}) as r:
        assert r.headers["x-gateway-model"] == SONNET
        assert r.headers["x-gateway-routed-model"] == OPUS


def test_stats_and_dashboard(settings):
    c, _, _ = make_client(settings)
    post(c, SIMPLE)
    post(c, SIMPLE)
    post(c, COMPLEX)
    s = c.get("/v1/stats").json()
    assert s["summary"]["requests"] == 3 and s["summary"]["exact_hits"] == 1
    assert s["summary"]["saved_usd"] > 0 and s["route_mix"][HAIKU] == 1
    assert c.get("/dashboard").status_code == 200 and "Chart" in c.get("/dashboard").text


def test_route_dry_run(settings):
    c, fake, _ = make_client(settings)
    r = c.post("/v1/route", headers={"x-api-key": "demo-key"}, json={"messages": [{"role": "user", "content": COMPLEX}]})
    assert r.json()["model"] == OPUS and fake.calls == []


def test_admin_chaos_requires_admin_key(settings):
    c, _, gw = make_client(settings)
    assert c.post("/admin/chaos", headers={"x-api-key": "demo-key"}, json={"error_rate": 1}).status_code == 401
    r = c.post("/admin/chaos", headers={"x-api-key": "admin-secret"}, json={"error_rate": 1, "models": ["opus"]})
    assert r.json()["error_rate"] == 1 and gw.global_chaos.active
    assert post(c, COMPLEX).json()["gateway"]["served_model"] == SONNET


def test_prompt_caching_passthrough_and_cache_token_pricing(settings):
    class CachingFake(FakeMessages):
        async def create(self, **kw):
            self.calls.append(kw)
            return obj({"id": "m", "type": "message", "role": "assistant", "model": kw["model"], "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                        "usage": {"input_tokens": 10, "output_tokens": 10, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 0}})

    c, fake, _ = make_client(settings, CachingFake())
    system = [{"type": "text", "text": "long stable policy document", "cache_control": {"type": "ephemeral"}}]
    g = post(c, SIMPLE, system=system, cache_control={"type": "ephemeral"}).json()["gateway"]
    sent = fake.calls[0]
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert sent["cache_control"] == {"type": "ephemeral"}
    # Haiku: 10 in @0.10, 10 out @0.50, 1000 cache-read @0.01 per MTok
    assert g["cost_usd"] == pytest.approx((10 * 0.10 + 10 * 0.50 + 1000 * 0.01) / 1e6)
