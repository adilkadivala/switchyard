"""Provider adapters: the real Anthropic client and a deterministic mock.

Both expose the same two calls:
  - `create(params) -> dict`               a full Messages API response
  - `stream(params) -> AsyncIterator[dict]` raw Messages API stream events
"""

from __future__ import annotations

import asyncio
import hashlib
from typing import Any, AsyncIterator

import anthropic

from .config import MODELS, Settings

# Fields the SDK's messages.create() accepts as named parameters. Anything
# else the caller sends is forwarded untouched through `extra_body`.
_SDK_FIELDS = {
    "max_tokens",
    "messages",
    "model",
    "cache_control",
    "container",
    "inference_geo",
    "metadata",
    "output_config",
    "service_tier",
    "speed",
    "stop_sequences",
    "system",
    "thinking",
    "tool_choice",
    "tools",
}


def _split_params(params: dict) -> tuple[dict, dict]:
    known = {k: v for k, v in params.items() if k in _SDK_FIELDS}
    extra = {k: v for k, v in params.items() if k not in _SDK_FIELDS and k != "stream"}
    return known, extra


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, settings: Settings, client: Any | None = None):
        self.settings = settings
        # SDK retries off: the gateway owns retry/failover so it can read errors.
        self.client = client or anthropic.AsyncAnthropic(
            api_key=settings.anthropic_api_key, max_retries=0, timeout=settings.attempt_timeout_s
        )

    def _kwargs(self, params: dict) -> dict:
        known, extra = _split_params(params)
        kwargs: dict[str, Any] = dict(known)
        spec = MODELS.get(params["model"])
        fallbacks = self.settings.refusal_fallbacks
        if fallbacks and spec and spec.supports_refusal_fallback and "fallbacks" not in extra:
            # Server-side refusal fallback: on a policy decline the API re-runs
            # the request on a fallback model inside the same call.
            extra["fallbacks"] = fallbacks
            kwargs["extra_headers"] = {"anthropic-beta": "server-side-fallback-2026-07-01"}
        if extra:
            kwargs["extra_body"] = extra
        return kwargs

    async def create(self, params: dict) -> dict:
        msg = await self.client.messages.create(**self._kwargs(params))
        return msg.model_dump(mode="json", exclude_none=True)

    async def stream(self, params: dict) -> AsyncIterator[dict]:
        stream = await self.client.messages.create(**self._kwargs(params), stream=True)
        async for event in stream:
            yield event.model_dump(mode="json", exclude_none=True)

    async def judge(self, system: str, prompt: str, schema: dict, model: str, max_tokens: int = 200) -> tuple[str, dict]:
        """Small structured-output call used by the router's LLM judge."""
        msg = await self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            thinking={"type": "disabled"},
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": prompt}],
        )
        text = next((b.text for b in msg.content if b.type == "text"), "{}")
        return text, msg.usage.model_dump(exclude_none=True)


def _text_of(params: dict) -> str:
    parts = []
    for m in params.get("messages", []):
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts.extend(b.get("text", "") for b in c if isinstance(b, dict))
    return "\n".join(parts)


class MockProvider:
    """Deterministic stand-in: no network, no cost. Latency scales with tier so
    the dashboard and latency-SLO policy still have something real to show."""

    name = "mock"
    LATENCY_S = {0: 0.15, 1: 0.4, 2: 0.8}

    def __init__(self, settings: Settings | None = None, latency_scale: float = 1.0):
        self.latency_scale = latency_scale

    def _reply(self, params: dict) -> tuple[str, dict]:
        prompt = _text_of(params)
        digest = hashlib.sha1(prompt.encode()).hexdigest()[:8]
        model = params["model"]
        text = (
            f"[mock {MODELS[model].alias}] Deterministic mock answer ({digest}). "
            f"Set ANTHROPIC_API_KEY to get real completions. You asked: {prompt[:160]}"
        )
        usage = {
            "input_tokens": max(1, len(prompt) // 4),
            "output_tokens": min(params.get("max_tokens", 256), max(1, len(text) // 4)),
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        }
        return text, usage

    async def _sleep(self, model: str) -> None:
        await asyncio.sleep(self.LATENCY_S[MODELS[model].tier] * self.latency_scale)

    async def create(self, params: dict) -> dict:
        await self._sleep(params["model"])
        text, usage = self._reply(params)
        return {
            "id": "msg_mock_" + hashlib.sha1(text.encode()).hexdigest()[:12],
            "type": "message",
            "role": "assistant",
            "model": params["model"],
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": usage,
        }

    async def stream(self, params: dict) -> AsyncIterator[dict]:
        await self._sleep(params["model"])
        text, usage = self._reply(params)
        msg = {
            "id": "msg_mock_stream",
            "type": "message",
            "role": "assistant",
            "model": params["model"],
            "content": [],
            "stop_reason": None,
            "usage": {**usage, "output_tokens": 0},
        }
        yield {"type": "message_start", "message": msg}
        yield {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
        words = text.split(" ")
        for i in range(0, len(words), 4):
            await asyncio.sleep(0.01 * self.latency_scale)
            chunk = " ".join(words[i : i + 4]) + (" " if i + 4 < len(words) else "")
            yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": chunk}}
        yield {"type": "content_block_stop", "index": 0}
        yield {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": usage["output_tokens"]},
        }
        yield {"type": "message_stop"}

    async def judge(self, system: str, prompt: str, schema: dict, model: str, max_tokens: int = 200) -> tuple[str, dict]:
        raise RuntimeError("mock provider has no judge; router falls back to heuristics")
