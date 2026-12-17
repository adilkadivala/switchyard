import pytest

from app.governance import ApiKey, BudgetExceeded, BudgetGuard, KeyStore, RateLimiter, TokenBucket, parse_api_keys
from app.pii import redact_request, redact_text


# --- token bucket / rate limiter -------------------------------------------------
def test_token_bucket_burst_then_refill(clock):
    b = TokenBucket(capacity=3, rate=1.0, clock=clock)
    assert all(b.try_consume()[0] for _ in range(3))
    ok, retry_after = b.try_consume()
    assert not ok and retry_after == pytest.approx(1.0)
    clock.advance(0.5)
    assert not b.try_consume()[0]
    clock.advance(0.6)
    assert b.try_consume()[0]
    clock.advance(100)
    assert b.tokens <= 3  # never above capacity


def test_rate_limiter_is_per_key(clock):
    rl = RateLimiter(clock=clock)
    a = ApiKey("a", "s1", rpm=2, daily_budget_usd=1, max_tokens=100)
    b = ApiKey("b", "s2", rpm=2, daily_budget_usd=1, max_tokens=100)
    assert rl.check(a)[0] and rl.check(a)[0]
    assert not rl.check(a)[0]
    assert rl.check(b)[0]  # b has its own bucket
    clock.advance(30)  # 2 rpm -> one token per 30s
    assert rl.check(a)[0]


# --- keys --------------------------------------------------------------------------
def test_parse_keys_and_authenticate(settings):
    keys = parse_api_keys(settings)
    names = {k.name for k in keys}
    assert names == {"team", "demo"}
    ks = KeyStore(keys)
    assert ks.authenticate("team-secret").name == "team"
    assert ks.authenticate("demo-key").is_demo
    assert ks.authenticate("nope") is None and ks.authenticate(None) is None


# --- budgets ------------------------------------------------------------------------
def test_budget_reserve_settle_and_global_cap():
    k = ApiKey("k", "s", 10, daily_budget_usd=1.0, max_tokens=100)
    g = BudgetGuard(global_cap_usd=0.5)
    r = g.reserve(k, 0.3)
    with pytest.raises(BudgetExceeded) as e:
        g.reserve(k, 0.3)  # reservations count: 0.3 + 0.3 > 0.5 cap
    assert e.value.scope == "global"
    g.settle(r, 0.1)  # actual cost lower than the worst case
    assert g.global_spent == pytest.approx(0.1)
    g.reserve(k, 0.3)  # fits now


def test_budget_per_key_daily_limit_and_pressure():
    k = ApiKey("k", "s", 10, daily_budget_usd=0.2, max_tokens=100)
    g = BudgetGuard(global_cap_usd=100)
    g.settle(g.reserve(k, 0.15), 0.15)
    assert g.key_pressure(k) == pytest.approx(0.75)
    with pytest.raises(BudgetExceeded) as e:
        g.reserve(k, 0.1)
    assert e.value.scope == "key"


def test_budget_restores_from_persisted_spend():
    g = BudgetGuard(global_cap_usd=1.0, global_spent=0.99)
    with pytest.raises(BudgetExceeded):
        g.reserve(ApiKey("k", "s", 10, 10, 100), 0.02)


# --- PII ------------------------------------------------------------------------------
def test_redact_text_common_pii():
    text = (
        "mail jane.doe@example.com, call 415-555-0134, ssn 123-45-6789, "
        "card 4111 1111 1111 1111, ip 10.0.0.12, key sk-ant-api03-abcdefghijklmnop"
    )
    out, counts = redact_text(text)
    for raw in ("jane.doe@example.com", "415-555-0134", "123-45-6789", "4111 1111 1111 1111", "10.0.0.12", "sk-ant-api03"):
        assert raw not in out
    assert counts == {"EMAIL": 1, "PHONE": 1, "SSN": 1, "CREDIT_CARD": 1, "IP_ADDRESS": 1, "API_KEY": 1}


def test_redact_leaves_non_luhn_numbers():
    out, counts = redact_text("order number 1234 5678 9012 3456 shipped")
    assert "1234 5678 9012 3456" in out and "CREDIT_CARD" not in counts


def test_redact_request_covers_system_and_blocks():
    body = {
        "system": "Operator: ops@corp.io",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "I am bob@x.org"}]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "phone 212-555-0100"}]},
        ],
    }
    out, counts = redact_request(body)
    assert "ops@corp.io" not in str(out) and "bob@x.org" not in str(out) and "212-555-0100" not in str(out)
    assert counts == {"EMAIL": 2, "PHONE": 1}
    assert body["messages"][0]["content"][0]["text"] == "I am bob@x.org"  # input not mutated
