"""The request pipeline. Order is load-bearing:

  auth -> rate limit -> validate + PII redaction -> route -> cache lookup
       -> budget reserve -> execute (retry / breaker / fallback) -> settle
       -> cache store -> observe

- PII redaction precedes routing and caching: the payload decides where it may go.
- Cache lookup follows routing: the cache key includes the chosen model.
- Budget reservation follows the cache: a hit spends no provider money, but the
  rate limit (request budget) is charged before it, so cache-warm callers are
  still throttled.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from .cache import SemanticCache, exact_key, semantic_partition, semantic_text
from .config import BASELINE_MODEL, MODELS, Settings, cost_usd, resolve_model
from .governance import ApiKey, BudgetExceeded, BudgetGuard, KeyStore, RateLimiter, Reservation, parse_api_keys
from .pii import redact_request
from .reliability import (
    COUNTS_AGAINST_BREAKER,
    NON_RETRYABLE,
    BreakerRegistry,
    ChaosConfig,
    CircuitBreaker,
    ProviderError,
    RetryPolicy,
    classify_exception,
    inject_chaos,
)
from .router import POLICIES, Judge, LatencyTracker, RouteDecision, Router
from .store import RequestStore

log = logging.getLogger(__name__)

_DROPPED_FIELDS = ("temperature", "top_p", "top_k")  # rejected by current models


class GatewayError(Exception):
    def __init__(self, status: int, err_type: str, message: str, meta: dict | None = None, headers: dict | None = None):
        super().__init__(message)
        self.status = status
        self.err_type = err_type
        self.message = message
        self.meta = meta or {}
        self.headers = headers or {}

    def body(self) -> dict:
        return {"type": "error", "error": {"type": self.err_type, "message": self.message}, "gateway": self.meta}


@dataclass
class Ctx:
    key: ApiKey
    request_id: str
    policy: str
    pinned: str | None
    slo_ms: int | None
    chaos: ChaosConfig | None
    stream: bool
    t0: float = field(default_factory=time.monotonic)
    pii: dict = field(default_factory=dict)
    decision: RouteDecision | None = None
    attempts: list = field(default_factory=list)
    reservation: Reservation | None = None


class Gateway:
    def __init__(
        self,
        settings: Settings,
        provider: Any,
        store: RequestStore,
        exact_cache: Any,
        semantic_cache: SemanticCache | None,
        rng: random.Random | None = None,
    ):
        self.settings = settings
        self.provider = provider
        self.store = store
        self.exact_cache = exact_cache
        self.semantic_cache = semantic_cache
        self.rng = rng or random.Random()
        self.keys = KeyStore(parse_api_keys(settings))
        self.ratelimiter = RateLimiter()
        self.budget = BudgetGuard(settings.global_spend_cap_usd, store.total_spend(), store.daily_spend_by_key())
        self.breakers = BreakerRegistry(
            lambda m: CircuitBreaker(
                name=m,
                window_s=settings.breaker_window_s,
                min_calls=settings.breaker_min_calls,
                failure_rate=settings.breaker_failure_rate,
                open_s=settings.breaker_open_s,
                half_open_max=settings.breaker_half_open_max,
            )
        )
        self.retry = RetryPolicy(settings.max_attempts_per_model, settings.retry_base_delay_s, settings.retry_max_delay_s)
        self.latency = LatencyTracker()
        judge = None
        if settings.judge_enabled and not settings.use_mock:
            judge = Judge(provider, settings.judge_model, settings.judge_timeout_s)
        self.router = Router(
            judge,
            self.latency,
            self.breakers.is_open,
            settings.heuristic_confidence_threshold,
            settings.budget_pressure_fraction,
        )
        self.global_chaos = ChaosConfig()

    # ------------------------------------------------------------------ prep
    def authenticate(self, presented: str | None) -> ApiKey:
        key = self.keys.authenticate(presented)
        if key is None:
            raise GatewayError(401, "authentication_error", "Missing or invalid gateway API key (x-api-key).")
        return key

    def prepare(self, body: dict, key: ApiKey, headers: dict) -> tuple[dict, Ctx]:
        rid = "gw_" + uuid.uuid4().hex[:16]
        body = dict(body)
        routing = body.pop("routing", None) or {}
        policy = (routing.get("policy") or headers.get("x-gateway-policy") or "auto").lower()
        slo = routing.get("latency_slo_ms") or headers.get("x-gateway-latency-slo-ms")
        chaos = ChaosConfig.parse(headers.get("x-chaos")) or (self.global_chaos if self.global_chaos.active else None)
        ctx = Ctx(key=key, request_id=rid, policy=policy, pinned=None, slo_ms=int(slo) if slo else None, chaos=chaos, stream=bool(body.pop("stream", False)))

        ok, retry_after = self.ratelimiter.check(key)
        if not ok:
            self._record_error(ctx, 429, "rate_limited")
            raise GatewayError(
                429,
                "rate_limit_error",
                f"Rate limit for key '{key.name}' ({key.rpm} req/min) exceeded. Retry in {retry_after:.1f}s.",
                {"request_id": rid},
                {"retry-after": str(max(1, round(retry_after)))},
            )
        if policy not in POLICIES:
            raise GatewayError(400, "invalid_request_error", f"routing.policy must be one of {POLICIES}")
        try:
            ctx.pinned = resolve_model(body.pop("model", None))
        except KeyError as e:
            raise GatewayError(400, "invalid_request_error", f"Unknown model {e.args[0]!r}. Use 'auto', an alias (haiku|sonnet|opus) or one of {list(MODELS)}.") from None
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise GatewayError(400, "invalid_request_error", "messages: a non-empty list is required")
        size = len(json.dumps(body.get("messages"))) + len(json.dumps(body.get("system", "")))
        if size > self.settings.max_input_chars:
            raise GatewayError(413, "request_too_large", f"Input is {size} chars; this gateway allows {self.settings.max_input_chars}.")
        for f in _DROPPED_FIELDS:
            body.pop(f, None)
        mt = body.get("max_tokens") or min(1024, key.max_tokens)
        body["max_tokens"] = max(1, min(int(mt), key.max_tokens))
        if self.settings.pii_redaction:
            body, ctx.pii = redact_request(body)
        return body, ctx

    async def route(self, params: dict, ctx: Ctx) -> RouteDecision:
        decision = await self.router.route(
            params,
            policy=ctx.policy,
            pinned_model=ctx.pinned,
            latency_slo_ms=ctx.slo_ms,
            budget_pressure=self.budget.key_pressure(ctx.key),
        )
        if decision.judge_cost_usd:
            self.budget.charge(ctx.key.name, decision.judge_cost_usd)
        ctx.decision = decision
        return decision

    # ------------------------------------------------------------- helpers
    @staticmethod
    def model_params(params: dict, model: str) -> dict:
        """Adapt the request to the model actually being called (prompt
        portability: a fallback must not 400 on a setting only the primary accepts)."""
        p = copy.deepcopy(params)
        p["model"] = model
        th = p.get("thinking")
        if isinstance(th, dict):
            t = th.get("type")
            if t == "enabled" or (t == "disabled" and MODELS[model].tier > 0):
                p.pop("thinking")
        oc = dict(p.get("output_config") or {})
        oc.setdefault("effort", MODELS[model].default_effort)
        p["output_config"] = oc
        return p

    def estimate_cost(self, params: dict, chain: list[str]) -> float:
        """Worst case across the fallback chain: every input char a token / 3.5
        plus the full max_tokens of output."""
        chars = len(json.dumps(params.get("messages"))) + len(json.dumps(params.get("system", ""))) + len(json.dumps(params.get("tools", [])))
        est_in = int(chars / 3.5) + 50
        return max(cost_usd(m, {"input_tokens": est_in, "output_tokens": params["max_tokens"]}) for m in chain)

    async def cache_lookup(self, params: dict, ctx: Ctx) -> tuple[dict, str, float | None] | None:
        model = ctx.decision.model
        hit = await self.exact_cache.get(exact_key(ctx.key.name, model, params))
        if hit:
            return hit, "exact", None
        if self.semantic_cache is not None and self.semantic_cache.ready:
            text = semantic_text(params)
            if text:
                try:
                    found = await self.semantic_cache.lookup(semantic_partition(ctx.key.name, model, params), text)
                except Exception as e:  # noqa: BLE001
                    log.warning("semantic lookup failed: %s", e)
                    found = None
                if found:
                    resp, sim, _ = found
                    return resp, "semantic", sim
        return None

    async def cache_store(self, params: dict, ctx: Ctx, resp: dict, served: str) -> None:
        if resp.get("stop_reason") != "end_turn":
            return
        if served != ctx.decision.model:
            # A fallback answer must not be served for the routed model's key
            # for the rest of the TTL: that is a silent quality substitution.
            return
        if any(b.get("type") not in ("text", "thinking") for b in resp.get("content", [])):
            return
        model = ctx.decision.model
        await self.exact_cache.set(exact_key(ctx.key.name, model, params), resp)
        if self.semantic_cache is not None and self.semantic_cache.ready:
            text = semantic_text(params)
            if text:
                try:
                    await self.semantic_cache.add(semantic_partition(ctx.key.name, model, params), text, resp)
                except Exception as e:  # noqa: BLE001
                    log.warning("semantic add failed: %s", e)

    def _reserve(self, params: dict, ctx: Ctx) -> None:
        est = self.estimate_cost(params, ctx.decision.chain)
        try:
            ctx.reservation = self.budget.reserve(ctx.key, est)
        except BudgetExceeded as e:
            self._record_error(ctx, 402 if e.scope == "global" else 429, f"budget_{e.scope}")
            raise GatewayError(
                402 if e.scope == "global" else 429,
                "budget_exceeded_error" if e.scope == "global" else "rate_limit_error",
                str(e),
                self._meta(ctx),
            ) from None

    def _remaining(self, ctx: Ctx) -> float:
        return ctx.t0 + self.settings.request_deadline_s - time.monotonic()

    def _handle_failure(self, ctx: Ctx, model: str, exc: BaseException, attempt: int, t_start: float) -> ProviderError:
        err = classify_exception(exc)
        br = self.breakers.get(model)
        if err.kind in COUNTS_AGAINST_BREAKER:
            br.record(False)
        else:
            br.release()
        ctx.attempts.append(
            {
                "model": model,
                "attempt": attempt,
                "outcome": err.kind,
                "injected": err.injected,
                "ms": round((time.monotonic() - t_start) * 1000),
                "error": str(err)[:200],
            }
        )
        return err

    def _degraded(self, ctx: Ctx, last: ProviderError | None) -> GatewayError:
        if last is not None and last.kind in NON_RETRYABLE:
            status = last.http_status if last.kind == "invalid_request" else 502
            etype = "invalid_request_error" if last.kind == "invalid_request" else "api_error"
            self._record_error(ctx, status, last.kind)
            return GatewayError(status, etype, str(last), self._meta(ctx))
        self._record_error(ctx, 503, last.kind if last else "all_breakers_open")
        return GatewayError(
            503,
            "overloaded_error",
            "Safe degraded mode: every model in the fallback chain failed or has an open circuit breaker. "
            "No answer was generated; retry shortly.",
            {**self._meta(ctx), "degraded": True},
        )

    # -------------------------------------------------------------- execute
    async def _execute(self, params: dict, ctx: Ctx) -> tuple[dict, str]:
        last: ProviderError | None = None
        for model in ctx.decision.chain:
            br = self.breakers.get(model)
            mp = self.model_params(params, model)
            attempt = 0
            while True:
                if not br.allow():
                    ctx.attempts.append({"model": model, "attempt": attempt + 1, "outcome": "breaker_open"})
                    break
                remaining = self._remaining(ctx)
                if remaining <= 0:
                    br.release()
                    last = ProviderError("timeout", "request deadline exceeded")
                    raise self._degraded(ctx, last)
                attempt += 1
                t = time.monotonic()

                async def call() -> dict:
                    await inject_chaos(ctx.chaos, model, self.rng)
                    return await self.provider.create(mp)

                try:
                    resp = await asyncio.wait_for(call(), timeout=min(self.settings.attempt_timeout_s, remaining))
                except asyncio.CancelledError:
                    br.release()
                    raise
                except Exception as exc:  # noqa: BLE001
                    last = self._handle_failure(ctx, model, exc, attempt, t)
                    if last.kind in NON_RETRYABLE:
                        raise self._degraded(ctx, last) from None
                    if self.retry.should_retry(last, attempt):
                        await asyncio.sleep(min(self.retry.delay(attempt, last.retry_after), max(0.0, self._remaining(ctx))))
                        continue
                    break  # fail over to the next model
                ms = (time.monotonic() - t) * 1000
                br.record(True)
                self.latency.observe(model, ms)
                ctx.attempts.append({"model": model, "attempt": attempt, "outcome": "ok", "ms": round(ms)})
                return resp, model
        raise self._degraded(ctx, last)

    async def complete(self, body: dict, key: ApiKey, headers: dict) -> tuple[dict, dict]:
        params, ctx = self.prepare(body, key, headers)
        await self.route(params, ctx)
        hit = await self.cache_lookup(params, ctx)
        if hit:
            resp, kind, sim = hit
            meta = self._finish(ctx, resp, ctx.decision.model, kind, sim, ttft_ms=None)
            return {**resp, "gateway": meta}, self._headers(meta)
        self._reserve(params, ctx)
        try:
            resp, served = await self._execute(params, ctx)
        except BaseException:
            self.budget.settle(ctx.reservation, 0.0)
            raise
        await self.cache_store(params, ctx, resp, served)
        meta = self._finish(ctx, resp, served, "none", None, ttft_ms=None)
        return {**resp, "gateway": meta}, self._headers(meta)

    # --------------------------------------------------------------- stream
    async def start_stream(self, body: dict, key: ApiKey, headers: dict) -> tuple[dict, AsyncIterator[bytes]]:
        """Route, check caches and open the upstream stream up to its first
        event. Fallback is only possible before the first byte reaches the
        client, so everything that can fail over happens here."""
        params, ctx = self.prepare(body, key, headers)
        await self.route(params, ctx)
        hit = await self.cache_lookup(params, ctx)
        if hit:
            resp, kind, sim = hit
            meta = self._finish(ctx, resp, ctx.decision.model, kind, sim, ttft_ms=0.0)
            return self._headers(meta), self._replay_stream(resp, meta)
        self._reserve(params, ctx)
        last: ProviderError | None = None
        try:
            for model in ctx.decision.chain:
                br = self.breakers.get(model)
                mp = self.model_params(params, model)
                attempt = 0
                while True:
                    if not br.allow():
                        ctx.attempts.append({"model": model, "attempt": attempt + 1, "outcome": "breaker_open"})
                        break
                    remaining = self._remaining(ctx)
                    if remaining <= 0:
                        br.release()
                        raise self._degraded(ctx, ProviderError("timeout", "request deadline exceeded"))
                    attempt += 1
                    t = time.monotonic()
                    agen = self.provider.stream(mp)

                    async def first(agen=agen, model=model) -> dict:
                        await inject_chaos(ctx.chaos, model, self.rng)
                        return await agen.__anext__()

                    try:
                        first_event = await asyncio.wait_for(first(), timeout=min(self.settings.first_byte_timeout_s, remaining))
                    except asyncio.CancelledError:
                        br.release()
                        raise
                    except Exception as exc:  # noqa: BLE001
                        await _aclose(agen)
                        last = self._handle_failure(ctx, model, exc, attempt, t)
                        if last.kind in NON_RETRYABLE:
                            raise self._degraded(ctx, last) from None
                        if self.retry.should_retry(last, attempt):
                            await asyncio.sleep(min(self.retry.delay(attempt, last.retry_after), max(0.0, self._remaining(ctx))))
                            continue
                        break
                    ttft = (time.monotonic() - ctx.t0) * 1000
                    ctx.attempts.append({"model": model, "attempt": attempt, "outcome": "ok", "ms": round((time.monotonic() - t) * 1000)})
                    hdrs = self._headers({"request_id": ctx.request_id, "served_model": model, "routed_model": ctx.decision.model, "cache": "none", "policy": ctx.policy, "complexity": ctx.decision.complexity})
                    return hdrs, self._relay_stream(params, ctx, model, first_event, agen, ttft, t)
            raise self._degraded(ctx, last)
        except BaseException:
            self.budget.settle(ctx.reservation, 0.0)
            raise

    async def _relay_stream(self, params: dict, ctx: Ctx, model: str, first_event: dict, agen: AsyncIterator[dict], ttft: float, t_attempt: float) -> AsyncIterator[bytes]:
        br = self.breakers.get(model)
        acc = _StreamAccumulator()
        acc.add(first_event)
        outcome = "aborted"
        try:
            yield _sse(first_event)
            async for ev in agen:
                acc.add(ev)
                yield _sse(ev)
            outcome = "ok"
        except (asyncio.CancelledError, GeneratorExit):
            outcome = "client_disconnect"
            raise
        except Exception as exc:  # noqa: BLE001 - mid-stream: cannot fail over any more
            err = classify_exception(exc)
            outcome = err.kind
            yield _sse({"type": "error", "error": {"type": "api_error", "message": f"upstream failed mid-stream: {err}"}})
        finally:
            if outcome == "ok":
                br.record(True)
                self.latency.observe(model, (time.monotonic() - t_attempt) * 1000)
            elif outcome == "client_disconnect":
                br.release()
            else:
                br.record(False)
            resp = acc.message()
            if outcome == "ok":
                await self.cache_store(params, ctx, resp, model)
            meta = self._finish(ctx, resp, model, "none", None, ttft_ms=ttft, status=200 if outcome == "ok" else 502, error_kind=None if outcome == "ok" else outcome)
        if outcome == "ok":
            yield _sse({"type": "gateway", "gateway": meta})

    async def _replay_stream(self, resp: dict, meta: dict) -> AsyncIterator[bytes]:
        """Serve a cached message as a standard Messages API event stream."""
        start = {**resp, "content": [], "stop_reason": None, "usage": {**resp.get("usage", {}), "output_tokens": 0}}
        yield _sse({"type": "message_start", "message": start})
        idx = 0
        for block in resp.get("content", []):
            if block.get("type") != "text":
                continue
            yield _sse({"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}})
            yield _sse({"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": block.get("text", "")}})
            yield _sse({"type": "content_block_stop", "index": idx})
            idx += 1
        yield _sse({"type": "message_delta", "delta": {"stop_reason": resp.get("stop_reason"), "stop_sequence": None}, "usage": {"output_tokens": resp.get("usage", {}).get("output_tokens", 0)}})
        yield _sse({"type": "message_stop"})
        yield _sse({"type": "gateway", "gateway": meta})

    # -------------------------------------------------------------- observe
    def _meta(self, ctx: Ctx) -> dict:
        d = ctx.decision
        return {
            "request_id": ctx.request_id,
            "api_key": ctx.key.name,
            "policy": ctx.policy,
            "routed_model": d.model if d else None,
            "complexity": d.complexity if d else None,
            "route": d.to_dict() if d else None,
            "attempts": ctx.attempts,
            "pii_redactions": ctx.pii,
            "chaos": ctx.chaos.to_dict() if ctx.chaos else None,
        }

    def _finish(self, ctx: Ctx, resp: dict, served: str, cache: str, sim: float | None, ttft_ms: float | None, status: int = 200, error_kind: str | None = None) -> dict:
        usage = resp.get("usage") or {}
        latency = (time.monotonic() - ctx.t0) * 1000
        router_cost = ctx.decision.judge_cost_usd if ctx.decision else 0.0
        if cache == "none":
            cost = cost_usd(served, usage) if served in MODELS else 0.0
            if ctx.reservation:
                self.budget.settle(ctx.reservation, cost)
        else:
            cost = 0.0
        baseline = cost_usd(BASELINE_MODEL, usage)
        fallback_used = cache == "none" and ctx.decision is not None and served != ctx.decision.model
        rec = {
            "ts": time.time(),
            "request_id": ctx.request_id,
            "api_key": ctx.key.name,
            "policy": ctx.policy,
            "complexity": ctx.decision.complexity if ctx.decision else None,
            "judge_used": int(bool(ctx.decision and ctx.decision.judge_used)),
            "requested_model": ctx.pinned or "auto",
            "routed_model": ctx.decision.model if ctx.decision else None,
            "served_model": served,
            "attempts": len([a for a in ctx.attempts if a.get("outcome") != "breaker_open"]),
            "fallback_used": int(fallback_used),
            "cache": cache,
            "input_tokens": 0 if cache != "none" else usage.get("input_tokens", 0),
            "output_tokens": 0 if cache != "none" else usage.get("output_tokens", 0),
            "cache_read_tokens": 0 if cache != "none" else usage.get("cache_read_input_tokens", 0),
            "cache_write_tokens": 0 if cache != "none" else usage.get("cache_creation_input_tokens", 0),
            "cost_usd": cost,
            "baseline_cost_usd": baseline,
            "router_cost_usd": router_cost,
            "latency_ms": latency,
            "ttft_ms": ttft_ms,
            "status": status,
            "error_kind": error_kind,
            "stream": int(ctx.stream),
            "chaos": int(bool(ctx.chaos)),
            "pii_redactions": sum(ctx.pii.values()),
            "reason": ctx.decision.reason if ctx.decision else None,
        }
        try:
            self.store.insert(rec)
        except Exception as e:  # noqa: BLE001 - observability must not fail requests
            log.warning("store insert failed: %s", e)
        return {
            **self._meta(ctx),
            "served_model": served,
            "fallback_used": fallback_used,
            "cache": cache,
            "similarity": round(sim, 4) if sim is not None else None,
            "cost_usd": round(cost + router_cost, 8),
            "baseline_cost_usd": round(baseline, 8),
            "saved_usd": round(baseline - cost - router_cost, 8),
            "latency_ms": round(latency, 1),
            "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        }

    def _record_error(self, ctx: Ctx, status: int, kind: str) -> None:
        try:
            self.store.insert(
                {
                    "ts": time.time(),
                    "request_id": ctx.request_id,
                    "api_key": ctx.key.name,
                    "policy": ctx.policy,
                    "complexity": ctx.decision.complexity if ctx.decision else None,
                    "routed_model": ctx.decision.model if ctx.decision else None,
                    "requested_model": ctx.pinned or "auto",
                    "attempts": len(ctx.attempts),
                    "cache": "none",
                    "cost_usd": 0.0,
                    "baseline_cost_usd": 0.0,
                    "router_cost_usd": ctx.decision.judge_cost_usd if ctx.decision else 0.0,
                    "latency_ms": (time.monotonic() - ctx.t0) * 1000,
                    "status": status,
                    "error_kind": kind,
                    "stream": int(ctx.stream),
                    "chaos": int(bool(ctx.chaos)),
                    "pii_redactions": sum(ctx.pii.values()),
                    "reason": ctx.decision.reason if ctx.decision else None,
                }
            )
        except Exception as e:  # noqa: BLE001
            log.warning("store insert failed: %s", e)

    @staticmethod
    def _headers(meta: dict) -> dict:
        h = {
            "x-gateway-request-id": meta.get("request_id") or "",
            "x-gateway-model": meta.get("served_model") or "",
            "x-gateway-routed-model": meta.get("routed_model") or "",
            "x-gateway-cache": meta.get("cache") or "none",
            "x-gateway-policy": meta.get("policy") or "",
            "x-gateway-complexity": meta.get("complexity") or "",
        }
        if meta.get("cost_usd") is not None:
            h["x-gateway-cost-usd"] = f"{meta['cost_usd']:.8f}"
        return h


async def _aclose(agen: Any) -> None:
    close = getattr(agen, "aclose", None)
    if close:
        try:
            await close()
        except Exception:  # noqa: BLE001
            pass


def _sse(event: dict) -> bytes:
    return f"event: {event.get('type', 'message')}\ndata: {json.dumps(event, separators=(',', ':'))}\n\n".encode()


class _StreamAccumulator:
    """Rebuild the final Message from stream events (for usage, cost and caching)."""

    def __init__(self) -> None:
        self.msg: dict = {}
        self.blocks: dict[int, dict] = {}
        self.usage: dict = {}

    def add(self, ev: dict) -> None:
        t = ev.get("type")
        if t == "message_start":
            self.msg = dict(ev.get("message", {}))
            self.usage.update(self.msg.get("usage") or {})
        elif t == "content_block_start":
            self.blocks[ev["index"]] = dict(ev.get("content_block", {}))
        elif t == "content_block_delta":
            b = self.blocks.setdefault(ev["index"], {"type": "text", "text": ""})
            d = ev.get("delta", {})
            if d.get("type") == "text_delta":
                b["text"] = b.get("text", "") + d.get("text", "")
            elif d.get("type") == "thinking_delta":
                b["thinking"] = b.get("thinking", "") + d.get("thinking", "")
        elif t == "message_delta":
            d = ev.get("delta", {})
            if "stop_reason" in d:
                self.msg["stop_reason"] = d["stop_reason"]
            for k, v in (ev.get("usage") or {}).items():
                if v is not None:
                    self.usage[k] = v

    def message(self) -> dict:
        return {**self.msg, "content": [self.blocks[i] for i in sorted(self.blocks)], "usage": self.usage}
