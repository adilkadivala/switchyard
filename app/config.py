"""Settings and the model catalog.

Everything tunable comes from environment variables (see `.env.example`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Provider -----------------------------------------------------------
    anthropic_api_key: str | None = None
    # Force the deterministic mock provider (no network, no cost). Also used
    # automatically when no ANTHROPIC_API_KEY is configured.
    mock_llm: bool = False
    # Server-side refusal fallbacks on Opus/Sonnet ("default" or "" to disable).
    refusal_fallbacks: str = "default"

    # --- Auth / governance --------------------------------------------------
    # "name:secret:rpm:daily_budget_usd:max_tokens;name2:..."
    gateway_api_keys: str = ""
    # Public demo key, shown on the landing page. Strict limits.
    demo_api_key: str = "demo-public-key"
    demo_rpm: int = 6
    demo_daily_budget_usd: float = 0.50
    demo_max_tokens: int = 512
    admin_api_key: str | None = None
    # Hard cap on total provider spend across all keys, ever (persisted in SQLite).
    global_spend_cap_usd: float = 5.0
    max_input_chars: int = 20_000
    pii_redaction: bool = True

    # --- Storage ------------------------------------------------------------
    db_path: str = "data/gateway.db"
    redis_url: str | None = None

    # --- Caching ------------------------------------------------------------
    exact_cache_ttl_s: int = 3600
    exact_cache_max_entries: int = 2000
    semantic_cache_enabled: bool = True
    semantic_threshold: float = 0.92
    semantic_max_entries: int = 1000
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache_dir: str | None = None

    # --- Router -------------------------------------------------------------
    judge_enabled: bool = True
    judge_model: str = "claude-haiku-5-5"
    judge_timeout_s: float = 6.0
    heuristic_confidence_threshold: float = 0.7
    # Downgrade one tier once a key has spent this fraction of its daily budget.
    budget_pressure_fraction: float = 0.8

    # --- Reliability --------------------------------------------------------
    attempt_timeout_s: float = 60.0
    first_byte_timeout_s: float = 20.0
    request_deadline_s: float = 120.0
    max_attempts_per_model: int = 3
    retry_base_delay_s: float = 0.25
    retry_max_delay_s: float = 4.0
    breaker_window_s: float = 60.0
    breaker_min_calls: int = 4
    breaker_failure_rate: float = 0.5
    breaker_open_s: float = 20.0
    breaker_half_open_max: int = 2

    @property
    def use_mock(self) -> bool:
        return self.mock_llm or not self.anthropic_api_key


@lru_cache
def get_settings() -> Settings:
    return Settings()


# ---------------------------------------------------------------------------
# Model catalog
# ---------------------------------------------------------------------------

TIER_NAMES = {0: "small", 1: "medium", 2: "large"}


@dataclass(frozen=True)
class ModelSpec:
    id: str
    alias: str
    tier: int  # 0 = cheapest/fastest ... 2 = most capable
    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float
    cache_write_per_mtok: float
    # Prior latency used by the latency-SLO policy until real samples exist.
    prior_p95_ms: float
    # Default effort the gateway sets when the caller does not send one.
    default_effort: str
    # Server-side refusal fallbacks are supported on these models.
    supports_refusal_fallback: bool = False
    notes: str = field(default="")


# Anthropic first-party prices, USD per million tokens (cache writes = 1.25x
# input for the 5-minute TTL, cache reads = per published rate).
MODELS: dict[str, ModelSpec] = {
    m.id: m
    for m in [
        ModelSpec(
            id="claude-haiku-5-5",
            alias="haiku",
            tier=0,
            input_per_mtok=0.10,
            output_per_mtok=0.50,
            cache_read_per_mtok=0.01,
            cache_write_per_mtok=0.125,
            prior_p95_ms=2500,
            default_effort="low",
            notes="prices for prompts up to 100K tokens",
        ),
        ModelSpec(
            id="claude-sonnet-5-5",
            alias="sonnet",
            tier=1,
            input_per_mtok=2.00,
            output_per_mtok=10.00,
            cache_read_per_mtok=0.10,
            cache_write_per_mtok=2.50,
            prior_p95_ms=7000,
            default_effort="low",
            supports_refusal_fallback=True,
        ),
        ModelSpec(
            id="claude-opus-5-5",
            alias="opus",
            tier=2,
            input_per_mtok=4.00,
            output_per_mtok=20.00,
            cache_read_per_mtok=0.20,
            cache_write_per_mtok=5.00,
            prior_p95_ms=15000,
            default_effort="medium",
            supports_refusal_fallback=True,
        ),
    ]
}

BASELINE_MODEL = "claude-opus-5-5"  # "what if we always used the best model"
BY_TIER = {m.tier: m for m in MODELS.values()}
ALIASES = {m.alias: m.id for m in MODELS.values()}


def resolve_model(name: str | None) -> str | None:
    """Map an alias or id to a catalog id. None/'auto' means 'let the router pick'."""
    if not name or name == "auto":
        return None
    if name in MODELS:
        return name
    if name in ALIASES:
        return ALIASES[name]
    raise KeyError(name)


def cost_usd(model_id: str, usage: dict) -> float:
    m = MODELS[model_id]
    inp = usage.get("input_tokens", 0) or 0
    out = usage.get("output_tokens", 0) or 0
    cr = usage.get("cache_read_input_tokens", 0) or 0
    cw = usage.get("cache_creation_input_tokens", 0) or 0
    return (
        inp * m.input_per_mtok
        + out * m.output_per_mtok
        + cr * m.cache_read_per_mtok
        + cw * m.cache_write_per_mtok
    ) / 1_000_000
