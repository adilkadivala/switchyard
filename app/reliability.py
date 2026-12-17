"""Reliability primitives: closed error vocabulary, retry with decorrelated
jitter, a rolling-window circuit breaker per model, and chaos injection."""

from __future__ import annotations

import asyncio
import random
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import anthropic

# ---------------------------------------------------------------------------
# Error vocabulary: every provider failure maps to exactly one kind, and each
# kind has exactly one response policy.
# ---------------------------------------------------------------------------
ERROR_KINDS = {
    "timeout": "retry same model with backoff; counts against breaker",
    "rate_limit": "do not retry same model; fail over now",
    "server": "retry with backoff, then fail over",
    "overloaded": "fail over now; retrying adds load to a failing system",
    "connection": "retry with backoff, then fail over",
    "invalid_request": "not retryable anywhere; the request itself is wrong",
    "auth": "not retryable; page someone",
    "unknown": "retry once, then fail over",
}
NON_RETRYABLE = {"invalid_request", "auth"}  # and no failover either
FAILOVER_NOW = {"rate_limit", "overloaded"}
COUNTS_AGAINST_BREAKER = {"timeout", "rate_limit", "server", "overloaded", "connection", "unknown"}


class ProviderError(Exception):
    def __init__(self, kind: str, message: str, status: int | None = None, retry_after: float | None = None, injected: bool = False):
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.retry_after = retry_after
        self.injected = injected

    @property
    def http_status(self) -> int:
        return {
            "rate_limit": 429,
            "overloaded": 529,
            "timeout": 504,
            "auth": 502,  # our upstream credential problem, not the caller's
            "invalid_request": self.status or 400,
        }.get(self.kind, 502)


def classify_exception(exc: BaseException) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, anthropic.APITimeoutError)):
        return ProviderError("timeout", "upstream timed out")
    if isinstance(exc, anthropic.APIConnectionError):
        return ProviderError("connection", f"connection error: {exc}")
    if isinstance(exc, anthropic.APIStatusError):
        status = exc.status_code
        retry_after = None
        try:
            ra = exc.response.headers.get("retry-after")
            retry_after = float(ra) if ra else None
        except Exception:  # noqa: BLE001
            pass
        msg = getattr(exc, "message", str(exc))
        if status == 429:
            kind = "rate_limit"
        elif status in (401, 403):
            kind = "auth"
        elif status in (529, 503) or "overloaded" in msg.lower():
            kind = "overloaded"
        elif status >= 500:
            kind = "server"
        elif status in (400, 404, 413, 422):
            kind = "invalid_request"
        else:
            kind = "unknown"
        return ProviderError(kind, msg, status=status, retry_after=retry_after)
    return ProviderError("unknown", f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Retry
# ---------------------------------------------------------------------------
@dataclass
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.25
    max_delay_s: float = 4.0

    def delay(self, attempt: int, retry_after: float | None = None) -> float:
        """Decorrelated ("full range") jitter; Retry-After wins when present."""
        if retry_after:
            return min(retry_after, self.max_delay_s)
        ceiling = min(self.max_delay_s, self.base_delay_s * (3**attempt))
        return random.uniform(self.base_delay_s, max(self.base_delay_s, ceiling))

    def should_retry(self, err: ProviderError, attempt: int) -> bool:
        if attempt >= self.max_attempts:
            return False
        if err.kind in NON_RETRYABLE or err.kind in FAILOVER_NOW:
            return False
        if err.kind == "unknown":
            return attempt < 2
        return True


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------
class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreaker:
    """Failure-*rate* breaker over a rolling window with a minimum-volume floor.

    Consecutive-failure breakers sleep through partial degradation (30% errors
    interleaved with successes never produce a run of 5); a rate over a window
    with a floor neither flaps on quiet routes nor misses a sick busy one.
    """

    name: str
    window_s: float = 60.0
    min_calls: int = 4
    failure_rate: float = 0.5
    open_s: float = 20.0
    half_open_max: int = 2
    clock: Callable[[], float] = time.monotonic
    state: BreakerState = BreakerState.CLOSED
    opened_at: float = 0.0
    _events: deque = field(default_factory=deque)
    _half_open_inflight: int = 0
    _half_open_successes: int = 0
    transitions: list = field(default_factory=list)

    def _prune(self, now: float) -> None:
        while self._events and now - self._events[0][0] > self.window_s:
            self._events.popleft()

    def _to(self, state: BreakerState) -> None:
        if state != self.state:
            self.transitions.append((self.clock(), self.state.value, state.value))
            self.transitions = self.transitions[-20:]
        self.state = state

    def allow(self) -> bool:
        now = self.clock()
        if self.state is BreakerState.OPEN:
            if now - self.opened_at >= self.open_s:
                self._to(BreakerState.HALF_OPEN)
                self._half_open_inflight = 0
                self._half_open_successes = 0
            else:
                return False
        if self.state is BreakerState.HALF_OPEN:
            if self._half_open_inflight >= self.half_open_max:
                return False
            self._half_open_inflight += 1
        return True

    def record(self, ok: bool) -> None:
        now = self.clock()
        if self.state is BreakerState.HALF_OPEN:
            self._half_open_inflight = max(0, self._half_open_inflight - 1)
            if ok:
                self._half_open_successes += 1
                if self._half_open_successes >= self.half_open_max:
                    self._to(BreakerState.CLOSED)
                    self._events.clear()
            else:
                self._trip(now)
            return
        self._events.append((now, ok))
        self._prune(now)
        n = len(self._events)
        if n >= self.min_calls:
            failures = sum(1 for _, good in self._events if not good)
            if failures / n >= self.failure_rate:
                self._trip(now)

    def release(self) -> None:
        """Give back a half-open probe slot without recording an outcome
        (the call ended for a reason that says nothing about model health)."""
        if self.state is BreakerState.HALF_OPEN:
            self._half_open_inflight = max(0, self._half_open_inflight - 1)

    def _trip(self, now: float) -> None:
        self._to(BreakerState.OPEN)
        self.opened_at = now
        self._events.clear()

    def reset(self) -> None:
        self._to(BreakerState.CLOSED)
        self._events.clear()

    def snapshot(self) -> dict:
        now = self.clock()
        self._prune(now)
        n = len(self._events)
        failures = sum(1 for _, good in self._events if not good)
        return {
            "model": self.name,
            "state": self.state.value,
            "window_calls": n,
            "window_failure_rate": round(failures / n, 3) if n else 0.0,
            "reopens_in_s": round(max(0.0, self.open_s - (now - self.opened_at)), 1)
            if self.state is BreakerState.OPEN
            else None,
        }


class BreakerRegistry:
    def __init__(self, factory: Callable[[str], CircuitBreaker]):
        self._factory = factory
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, model: str) -> CircuitBreaker:
        if model not in self._breakers:
            self._breakers[model] = self._factory(model)
        return self._breakers[model]

    def is_open(self, model: str) -> bool:
        b = self.get(model)
        if b.state is BreakerState.OPEN and b.clock() - b.opened_at >= b.open_s:
            return False  # would go half-open on next allow()
        return b.state is BreakerState.OPEN

    def snapshot(self, models: list[str]) -> list[dict]:
        return [self.get(m).snapshot() for m in models]

    def reset_all(self) -> None:
        for b in self._breakers.values():
            b.reset()


# ---------------------------------------------------------------------------
# Chaos
# ---------------------------------------------------------------------------
@dataclass
class ChaosConfig:
    error_rate: float = 0.0
    latency_ms: int = 0
    error_kind: str = "overloaded"
    models: tuple[str, ...] = ()  # substrings, e.g. ("opus",); empty = all

    @property
    def active(self) -> bool:
        return self.error_rate > 0 or self.latency_ms > 0

    def applies_to(self, model: str) -> bool:
        return not self.models or any(s in model for s in self.models)

    @classmethod
    def parse(cls, header: str | None) -> "ChaosConfig | None":
        """Parse `error=0.5;latency=1500;kind=server;models=opus,sonnet`."""
        if not header:
            return None
        cfg = cls()
        for part in header.replace(" ", "").split(";"):
            if "=" not in part:
                continue
            k, v = part.split("=", 1)
            if k in ("error", "error_rate"):
                cfg.error_rate = max(0.0, min(1.0, float(v)))
            elif k in ("latency", "latency_ms"):
                cfg.latency_ms = max(0, min(30_000, int(v)))
            elif k == "kind" and v in ERROR_KINDS:
                cfg.error_kind = v
            elif k == "models":
                cfg.models = tuple(filter(None, v.split(",")))
        return cfg

    def to_dict(self) -> dict:
        return {
            "error_rate": self.error_rate,
            "latency_ms": self.latency_ms,
            "error_kind": self.error_kind,
            "models": list(self.models),
        }


async def inject_chaos(cfg: ChaosConfig | None, model: str, rng: random.Random | None = None) -> bool:
    """Apply injected latency / errors before a provider call. Returns True if chaos touched it."""
    if not cfg or not cfg.active or not cfg.applies_to(model):
        return False
    rng = rng or random
    if cfg.latency_ms:
        await asyncio.sleep(cfg.latency_ms / 1000)
    if cfg.error_rate and rng.random() < cfg.error_rate:
        raise ProviderError(cfg.error_kind, f"[chaos] injected {cfg.error_kind} on {model}", status=529, injected=True)
    return True
