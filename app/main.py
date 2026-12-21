"""FastAPI app: Anthropic-compatible `/v1/messages` plus dashboard and admin.

Run with: uvicorn app.main:create_app --factory
"""

from __future__ import annotations

import asyncio
import json
import hmac
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .cache import FastEmbedEmbedder, MemoryTTLCache, RedisCache, SemanticCache
from .config import MODELS, Settings, get_settings
from .gateway import Gateway, GatewayError
from .provider import AnthropicProvider, MockProvider
from .reliability import ChaosConfig
from .store import RequestStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("gateway")
STATIC = Path(__file__).parent / "static"


def build_gateway(settings: Settings, provider=None, embedder=None) -> Gateway:
    provider = provider or (MockProvider(settings) if settings.use_mock else AnthropicProvider(settings))
    store = RequestStore(settings.db_path)
    exact = (
        RedisCache(settings.redis_url, settings.exact_cache_ttl_s)
        if settings.redis_url
        else MemoryTTLCache(settings.exact_cache_max_entries, settings.exact_cache_ttl_s)
    )
    semantic = None
    if settings.semantic_cache_enabled:
        embedder = embedder or FastEmbedEmbedder(settings.embedding_model, settings.embedding_cache_dir)
        semantic = SemanticCache(embedder, settings.semantic_threshold, settings.semantic_max_entries, settings.exact_cache_ttl_s)
    return Gateway(settings, provider, store, exact, semantic)


def create_app(settings: Settings | None = None, gateway: Gateway | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        gw = app.state.gateway
        warm = getattr(getattr(gw.semantic_cache, "embedder", None), "warm", None)
        task = asyncio.create_task(warm()) if warm else None
        log.info("gateway up: provider=%s keys=%d cap=$%.2f", gw.provider.name, len(gw.keys._keys), settings.global_spend_cap_usd)
        yield
        if task and not task.done():
            task.cancel()

    app = FastAPI(title="Switchyard - LLM gateway", version="0.1.0", lifespan=lifespan)
    app.state.gateway = gateway or build_gateway(settings)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.state.settings = settings

    def gw() -> Gateway:
        return app.state.gateway

    def presented_key(request: Request) -> str | None:
        k = request.headers.get("x-api-key")
        if not k:
            auth = request.headers.get("authorization", "")
            if auth.lower().startswith("bearer "):
                k = auth[7:].strip()
        return k

    def require_admin(request: Request) -> None:
        k = presented_key(request) or ""
        if not settings.admin_api_key or not hmac.compare_digest(k.encode(), settings.admin_api_key.encode()):
            raise GatewayError(401, "authentication_error", "admin key required")

    @app.exception_handler(GatewayError)
    async def _gw_error(_: Request, e: GatewayError):
        return JSONResponse(e.body(), status_code=e.status, headers=e.headers)

    async def read_json(request: Request) -> dict:
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            raise GatewayError(400, "invalid_request_error", "body must be JSON") from None
        if not isinstance(body, dict):
            raise GatewayError(400, "invalid_request_error", "body must be a JSON object")
        return body

    @app.post("/v1/messages")
    async def messages(request: Request):
        key = gw().authenticate(presented_key(request))
        body = await read_json(request)
        headers = {k.lower(): v for k, v in request.headers.items()}
        if body.get("stream"):
            hdrs, stream = await gw().start_stream(body, key, headers)
            return StreamingResponse(
                stream,
                media_type="text/event-stream",
                headers={**hdrs, "cache-control": "no-cache", "x-accel-buffering": "no"},
            )
        resp, hdrs = await gw().complete(body, key, headers)
        return JSONResponse(resp, headers=hdrs)

    @app.post("/v1/route")
    async def route_only(request: Request):
        """Dry run: show the routing decision without calling a model."""
        key = gw().authenticate(presented_key(request))
        body = await read_json(request)
        headers = {k.lower(): v for k, v in request.headers.items()}
        params, ctx = gw().prepare(body, key, headers)
        decision = await gw().route(params, ctx)
        return {"request_id": ctx.request_id, "pii_redactions": ctx.pii, **decision.to_dict()}

    @app.get("/v1/models")
    async def models():
        return {
            "data": [
                {
                    "id": m.id,
                    "alias": m.alias,
                    "tier": m.tier,
                    "price_per_mtok": {"input": m.input_per_mtok, "output": m.output_per_mtok, "cache_read": m.cache_read_per_mtok, "cache_write": m.cache_write_per_mtok},
                    "default_effort": m.default_effort,
                    "observed_p95_ms": round(gw().latency.p95(m.id)),
                }
                for m in MODELS.values()
            ]
        }

    @app.get("/health")
    async def health():
        g = gw()
        sem = g.semantic_cache
        return {
            "status": "ok",
            "provider": g.provider.name,
            "judge": g.router.judge.model if g.router.judge else None,
            "breakers": g.breakers.snapshot(list(MODELS)),
            "budget": g.budget.snapshot(),
            "cache": {
                "exact_backend": type(g.exact_cache).__name__,
                "exact_entries": len(g.exact_cache),
                "semantic_ready": bool(sem and sem.ready),
                "semantic_entries": len(sem) if sem else 0,
            },
            "chaos": g.global_chaos.to_dict() if g.global_chaos.active else None,
        }

    @app.get("/v1/stats")
    async def stats():
        g = gw()
        data = await asyncio.to_thread(g.store.stats)
        data["breakers"] = g.breakers.snapshot(list(MODELS))
        data["budget"] = g.budget.snapshot()
        data["provider"] = g.provider.name
        return data

    @app.get("/admin/chaos")
    async def get_chaos(request: Request):
        require_admin(request)
        return gw().global_chaos.to_dict()

    @app.post("/admin/chaos")
    async def set_chaos(request: Request):
        """Body: {"error_rate":0.5,"latency_ms":1000,"error_kind":"overloaded","models":["opus"]} or {} to clear."""
        require_admin(request)
        b = await read_json(request)
        spec = ";".join(
            f"{k}={','.join(v) if isinstance(v, list) else v}"
            for k, v in {"error": b.get("error_rate", 0), "latency": b.get("latency_ms", 0), "kind": b.get("error_kind", "overloaded"), "models": b.get("models", [])}.items()
        )
        gw().global_chaos = ChaosConfig.parse(spec) or ChaosConfig()
        return gw().global_chaos.to_dict()

    @app.post("/admin/breakers/reset")
    async def reset_breakers(request: Request):
        require_admin(request)
        gw().breakers.reset_all()
        return {"ok": True}

    @app.get("/dashboard", include_in_schema=False)
    async def dashboard():
        return FileResponse(STATIC / "dashboard.html")

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/config.js", include_in_schema=False)
    async def config_js():
        # The demo key is meant to be public; its limits and the global cap are what protect spend.
        js = "window.GATEWAY=" + json.dumps({"demoKey": settings.demo_api_key, "demoMaxTokens": settings.demo_max_tokens, "demoRpm": settings.demo_rpm}) + ";"
        return Response(js, media_type="application/javascript")

    return app

