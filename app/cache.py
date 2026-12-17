"""Response caches: exact-match (memory or Redis) and semantic (local embeddings).

Both are looked up *after* routing, because the key includes the model: the
same prompt answered by Haiku and by Opus are different artefacts, and
serving one when the policy selected the other is a silent quality swap.
Keys are also partitioned by tenant (API key): a cross-tenant hit leaks the
existence of another tenant's query.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict
from typing import Any, Callable, Protocol

import numpy as np

log = logging.getLogger(__name__)

# Request fields that change the output. Anything else (metadata, stream flag,
# gateway routing hints) must not split the cache.
_KEY_FIELDS = (
    "system",
    "messages",
    "max_tokens",
    "tools",
    "tool_choice",
    "stop_sequences",
    "thinking",
    "output_config",
)
CACHE_SCHEMA_VERSION = "v1"


def exact_key(tenant: str, model: str, params: dict) -> str:
    material = {k: params.get(k) for k in _KEY_FIELDS if k in params}
    blob = json.dumps(
        {"v": CACHE_SCHEMA_VERSION, "tenant": tenant, "model": model, "req": material},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return "gw:exact:" + hashlib.blake2b(blob.encode(), digest_size=16).hexdigest()


class MemoryTTLCache:
    def __init__(self, max_entries: int = 2000, ttl_s: float = 3600, clock: Callable[[], float] = time.monotonic):
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.clock = clock
        self._data: OrderedDict[str, tuple[float, dict]] = OrderedDict()

    async def get(self, key: str) -> dict | None:
        item = self._data.get(key)
        if item is None:
            return None
        expires, value = item
        if self.clock() >= expires:
            self._data.pop(key, None)
            return None
        self._data.move_to_end(key)
        return value

    async def set(self, key: str, value: dict) -> None:
        self._data[key] = (self.clock() + self.ttl_s, value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


class RedisCache:
    def __init__(self, url: str, ttl_s: int = 3600):
        import redis.asyncio as redis

        self.ttl_s = ttl_s
        self.r = redis.from_url(url)

    async def get(self, key: str) -> dict | None:
        try:
            raw = await self.r.get(key)
        except Exception as e:  # noqa: BLE001 - cache must never fail a request
            log.warning("redis get failed: %s", e)
            return None
        return json.loads(raw) if raw else None

    async def set(self, key: str, value: dict) -> None:
        try:
            await self.r.set(key, json.dumps(value), ex=self.ttl_s)
        except Exception as e:  # noqa: BLE001
            log.warning("redis set failed: %s", e)

    def __len__(self) -> int:
        return -1


# ---------------------------------------------------------------------------
# Semantic cache
# ---------------------------------------------------------------------------
class Embedder(Protocol):
    ready: bool

    async def embed(self, text: str) -> np.ndarray: ...


class FastEmbedEmbedder:
    """Local ONNX embeddings via fastembed (no API calls). Loaded lazily in a
    worker thread so startup and the event loop never block on it."""

    def __init__(self, model_name: str, cache_dir: str | None = None):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model: Any = None
        self.ready = False
        self.error: str | None = None
        self._lock = asyncio.Lock()

    def _load(self) -> Any:
        from fastembed import TextEmbedding

        return TextEmbedding(model_name=self.model_name, cache_dir=self.cache_dir)

    async def warm(self) -> None:
        async with self._lock:
            if self._model is not None or self.error:
                return
            try:
                self._model = await asyncio.to_thread(self._load)
                self.ready = True
                log.info("embedder ready: %s", self.model_name)
            except Exception as e:  # noqa: BLE001
                self.error = str(e)
                log.warning("semantic cache disabled, embedder failed to load: %s", e)

    async def embed(self, text: str) -> np.ndarray:
        if not self.ready:
            raise RuntimeError("embedder not ready")
        vec = await asyncio.to_thread(lambda: next(iter(self._model.embed([text]))))
        v = np.asarray(vec, dtype=np.float32)
        return v / (np.linalg.norm(v) or 1.0)


def semantic_text(params: dict) -> str | None:
    """Only single-turn, text-only, tool-free requests are semantically cacheable.

    Multi-turn and tool traffic is where "similar" stops meaning "same answer".
    """
    if params.get("tools") or len(params.get("messages", [])) != 1:
        return None
    msg = params["messages"][0]
    if msg.get("role") != "user":
        return None
    c = msg.get("content")
    if isinstance(c, str):
        text = c
    elif isinstance(c, list) and all(isinstance(b, dict) and b.get("type") == "text" for b in c):
        text = "\n".join(b["text"] for b in c)
    else:
        return None
    text = text.strip()
    return text if 0 < len(text) <= 4000 else None


def semantic_partition(tenant: str, model: str, params: dict) -> str:
    """Everything except the user text that changes the answer."""
    material = {k: params.get(k) for k in ("system", "max_tokens", "output_config", "thinking") if k in params}
    blob = json.dumps({"tenant": tenant, "model": model, "p": material}, sort_keys=True, default=str)
    return hashlib.blake2b(blob.encode(), digest_size=12).hexdigest()


class SemanticCache:
    def __init__(self, embedder: Embedder, threshold: float = 0.92, max_entries: int = 1000, ttl_s: float = 3600, clock: Callable[[], float] = time.monotonic):
        self.embedder = embedder
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.clock = clock
        # partition -> list of (expires, vector, text, response)
        self._parts: dict[str, list[tuple[float, np.ndarray, str, dict]]] = {}

    @property
    def ready(self) -> bool:
        return bool(getattr(self.embedder, "ready", False))

    async def lookup(self, partition: str, text: str) -> tuple[dict, float, str] | None:
        entries = self._parts.get(partition)
        if not entries or not self.ready:
            return None
        now = self.clock()
        entries[:] = [e for e in entries if e[0] > now]
        if not entries:
            return None
        q = await self.embedder.embed(text)
        mat = np.stack([e[1] for e in entries])
        sims = mat @ q
        i = int(np.argmax(sims))
        sim = float(sims[i])
        if sim >= self.threshold:
            return entries[i][3], sim, entries[i][2]
        return None

    async def add(self, partition: str, text: str, response: dict) -> None:
        if not self.ready:
            return
        vec = await self.embedder.embed(text)
        entries = self._parts.setdefault(partition, [])
        entries.append((self.clock() + self.ttl_s, vec, text, response))
        total = sum(len(v) for v in self._parts.values())
        if total > self.max_entries:
            entries.pop(0)

    def __len__(self) -> int:
        return sum(len(v) for v in self._parts.values())
