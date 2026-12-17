import random

import anthropic
import httpx2
import pytest

from app.reliability import (
    BreakerState,
    ChaosConfig,
    CircuitBreaker,
    ProviderError,
    RetryPolicy,
    classify_exception,
    inject_chaos,
)


def make_breaker(clock, **kw):
    return CircuitBreaker(name="m", window_s=60, min_calls=4, failure_rate=0.5, open_s=20, half_open_max=2, clock=clock, **kw)


# --- circuit breaker -----------------------------------------------------------
def test_breaker_stays_closed_below_min_volume(clock):
    b = make_breaker(clock)
    for _ in range(3):
        assert b.allow()
        b.record(False)
    assert b.state is BreakerState.CLOSED  # 3 calls < min_calls floor


def test_breaker_opens_on_failure_rate_not_consecutive_failures(clock):
    b = make_breaker(clock)
    for ok in (True, False, True, False):  # interleaved, 50% failure rate
        b.allow()
        b.record(ok)
    assert b.state is BreakerState.OPEN
    assert not b.allow()


def test_breaker_half_open_then_closes_after_probes(clock):
    b = make_breaker(clock)
    for _ in range(4):
        b.allow()
        b.record(False)
    assert b.state is BreakerState.OPEN
    clock.advance(21)
    assert b.allow() and b.state is BreakerState.HALF_OPEN
    assert b.allow()
    assert not b.allow()  # only half_open_max probes in flight
    b.record(True)
    b.record(True)
    assert b.state is BreakerState.CLOSED


def test_breaker_half_open_failure_reopens(clock):
    b = make_breaker(clock)
    for _ in range(4):
        b.allow()
        b.record(False)
    clock.advance(21)
    assert b.allow()
    b.record(False)
    assert b.state is BreakerState.OPEN
    assert not b.allow()


def test_breaker_window_forgets_old_failures(clock):
    b = make_breaker(clock)
    for _ in range(3):
        b.allow()
        b.record(False)
    clock.advance(61)
    b.allow()
    b.record(False)
    assert b.state is BreakerState.CLOSED


def test_release_frees_half_open_slot(clock):
    b = make_breaker(clock)
    for _ in range(4):
        b.allow()
        b.record(False)
    clock.advance(21)
    assert b.allow() and b.allow() and not b.allow()
    b.release()
    assert b.allow()


# --- retry policy ----------------------------------------------------------------
def test_retry_policy_reads_the_error_kind():
    p = RetryPolicy(max_attempts=3)
    assert p.should_retry(ProviderError("server", "x"), 1)
    assert p.should_retry(ProviderError("timeout", "x"), 2)
    assert not p.should_retry(ProviderError("server", "x"), 3)
    assert not p.should_retry(ProviderError("rate_limit", "x"), 1)  # fail over now
    assert not p.should_retry(ProviderError("overloaded", "x"), 1)
    assert not p.should_retry(ProviderError("invalid_request", "x"), 1)


def test_retry_delay_is_jittered_and_bounded():
    random.seed(1)
    p = RetryPolicy(base_delay_s=0.25, max_delay_s=4.0)
    delays = {round(p.delay(2), 4) for _ in range(20)}
    assert len(delays) > 5 and all(0.25 <= d <= 4.0 for d in delays)
    assert p.delay(1, retry_after=2.0) == 2.0
    assert p.delay(1, retry_after=99) == 4.0


# --- error classification of real SDK exceptions (mocked HTTP responses) --------
def _status_error(cls, status, headers=None):
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    resp = httpx2.Response(status, request=req, headers=headers or {})
    return cls("boom", response=resp, body=None)


@pytest.mark.parametrize(
    "exc,kind",
    [
        (_status_error(anthropic.RateLimitError, 429, {"retry-after": "3"}), "rate_limit"),
        (_status_error(anthropic.InternalServerError, 500), "server"),
        (_status_error(anthropic.APIStatusError, 529), "overloaded"),
        (_status_error(anthropic.AuthenticationError, 401), "auth"),
        (_status_error(anthropic.BadRequestError, 400), "invalid_request"),
        (anthropic.APITimeoutError(request=httpx2.Request("POST", "https://x")), "timeout"),
        (anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x")), "connection"),
        (TimeoutError(), "timeout"),
        (ValueError("weird"), "unknown"),
    ],
)
def test_classify_exception(exc, kind):
    err = classify_exception(exc)
    assert err.kind == kind
    if kind == "rate_limit":
        assert err.retry_after == 3.0


# --- chaos -------------------------------------------------------------------------
def test_chaos_header_parsing():
    c = ChaosConfig.parse("error=0.5; latency=1500; kind=server; models=opus,sonnet")
    assert (c.error_rate, c.latency_ms, c.error_kind, c.models) == (0.5, 1500, "server", ("opus", "sonnet"))
    assert c.applies_to("claude-opus-5-5") and not c.applies_to("claude-haiku-5-5")
    assert ChaosConfig.parse(None) is None
    assert ChaosConfig.parse("error=7").error_rate == 1.0


async def test_inject_chaos_raises_injected_error():
    with pytest.raises(ProviderError) as e:
        await inject_chaos(ChaosConfig(error_rate=1.0), "claude-opus-5-5")
    assert e.value.injected and e.value.kind == "overloaded"
    assert await inject_chaos(ChaosConfig(error_rate=1.0, models=("opus",)), "claude-haiku-5-5") is False
