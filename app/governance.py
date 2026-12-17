"""API keys, token-bucket rate limits and spend budgets."""

from __future__ import annotations

import hmac
import time
from dataclasses import dataclass
from typing import Callable

from .config import Settings


@dataclass(frozen=True)
class ApiKey:
    name: str
    secret: str
    rpm: int
    daily_budget_usd: float
    max_tokens: int
    is_demo: bool = False


def parse_api_keys(settings: Settings) -> list[ApiKey]:
    keys: list[ApiKey] = []
    for raw in filter(None, (s.strip() for s in settings.gateway_api_keys.split(";"))):
        parts = raw.split(":")
        if len(parts) < 2:
            raise ValueError(f"bad GATEWAY_API_KEYS entry: {parts[0]!r}...")
        name, secret = parts[0], parts[1]
        rpm = int(parts[2]) if len(parts) > 2 and parts[2] else 60
        budget = float(parts[3]) if len(parts) > 3 and parts[3] else 5.0
        max_tokens = int(parts[4]) if len(parts) > 4 and parts[4] else 4096
        keys.append(ApiKey(name, secret, rpm, budget, max_tokens))
    if settings.demo_api_key:
        keys.append(
            ApiKey(
                "demo",
                settings.demo_api_key,
                settings.demo_rpm,
                settings.demo_daily_budget_usd,
                settings.demo_max_tokens,
                is_demo=True,
            )
        )
    return keys


class KeyStore:
    def __init__(self, keys: list[ApiKey]):
        self._keys = keys

    def authenticate(self, presented: str | None) -> ApiKey | None:
        if not presented:
            return None
        match = None
        for k in self._keys:  # constant-time compare against every key
            if hmac.compare_digest(k.secret.encode(), presented.encode()):
                match = k
        return match


class TokenBucket:
    """Classic token bucket: `capacity` burst, refilled at `rate` tokens/second."""

    def __init__(self, capacity: float, rate: float, clock: Callable[[], float] = time.monotonic):
        self.capacity = capacity
        self.rate = rate
        self.clock = clock
        self.tokens = capacity
        self.updated = clock()

    def _refill(self) -> None:
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now

    def try_consume(self, n: float = 1.0) -> tuple[bool, float]:
        """Returns (allowed, retry_after_seconds)."""
        self._refill()
        if self.tokens >= n:
            self.tokens -= n
            return True, 0.0
        deficit = n - self.tokens
        return False, deficit / self.rate if self.rate > 0 else float("inf")


class RateLimiter:
    """One bucket per API key; capacity = rpm (burst), refill = rpm/60 per second."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self._buckets: dict[str, TokenBucket] = {}

    def check(self, key: ApiKey) -> tuple[bool, float]:
        bucket = self._buckets.get(key.name)
        if bucket is None or bucket.capacity != key.rpm:
            bucket = TokenBucket(capacity=key.rpm, rate=key.rpm / 60.0, clock=self.clock)
            self._buckets[key.name] = bucket
        return bucket.try_consume(1)


class BudgetExceeded(Exception):
    def __init__(self, scope: str, message: str):
        super().__init__(message)
        self.scope = scope


@dataclass
class Reservation:
    key_name: str
    amount: float
    settled: bool = False


class BudgetGuard:
    """Strict spend control: reserve worst-case cost before the call, settle after.

    - global cap: total provider spend across every key, persisted (survives restarts)
    - per-key daily budget
    Reservations make concurrent requests unable to overshoot the cap together.
    """

    def __init__(self, global_cap_usd: float, global_spent: float = 0.0, daily_spent: dict | None = None):
        self.global_cap = global_cap_usd
        self.global_spent = global_spent
        self.daily_spent: dict[str, float] = dict(daily_spent or {})
        self._day = time.strftime("%Y-%m-%d", time.gmtime())
        self.global_reserved = 0.0
        self.key_reserved: dict[str, float] = {}

    def _roll_day(self) -> None:
        today = time.strftime("%Y-%m-%d", time.gmtime())
        if today != self._day:
            self._day = today
            self.daily_spent = {}

    def key_pressure(self, key: ApiKey) -> float:
        """Fraction of the key's daily budget already spent (0..1+)."""
        self._roll_day()
        if key.daily_budget_usd <= 0:
            return 1.0
        return self.daily_spent.get(key.name, 0.0) / key.daily_budget_usd

    def reserve(self, key: ApiKey, estimate_usd: float) -> Reservation:
        self._roll_day()
        if self.global_spent + self.global_reserved + estimate_usd > self.global_cap:
            raise BudgetExceeded(
                "global",
                f"Global spend cap reached (${self.global_cap:.2f}). The demo budget is exhausted.",
            )
        key_used = self.daily_spent.get(key.name, 0.0) + self.key_reserved.get(key.name, 0.0)
        if key_used + estimate_usd > key.daily_budget_usd:
            raise BudgetExceeded(
                "key",
                f"Daily budget for key '{key.name}' reached (${key.daily_budget_usd:.2f}/day).",
            )
        self.global_reserved += estimate_usd
        self.key_reserved[key.name] = self.key_reserved.get(key.name, 0.0) + estimate_usd
        return Reservation(key.name, estimate_usd)

    def settle(self, r: Reservation, actual_usd: float) -> None:
        if r.settled:
            return
        r.settled = True
        self.global_reserved = max(0.0, self.global_reserved - r.amount)
        self.key_reserved[r.key_name] = max(0.0, self.key_reserved.get(r.key_name, 0.0) - r.amount)
        self.charge(r.key_name, actual_usd)

    def charge(self, key_name: str, usd: float) -> None:
        """Record spend that did not go through a reservation (e.g. the router's judge)."""
        self._roll_day()
        self.global_spent += usd
        self.daily_spent[key_name] = self.daily_spent.get(key_name, 0.0) + usd

    def snapshot(self) -> dict:
        return {
            "global_cap_usd": self.global_cap,
            "global_spent_usd": round(self.global_spent, 6),
            "global_remaining_usd": round(max(0.0, self.global_cap - self.global_spent), 6),
        }
