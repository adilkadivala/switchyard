# Switchyard: LLM gateway with model routing for cost, quality and latency

An AI gateway that sits in front of Claude and decides, per request, whether **Claude Haiku 5.5**, **Claude Sonnet 5.5** or **Claude Opus 5.5** should answer. Around that decision it adds the things a production gateway needs: retries, circuit breakers, fallbacks, exact and semantic caching, prompt-caching passthrough, per-key rate limits and budgets, PII redaction, and per-request cost accounting with a live dashboard.

- **Live demo:** _URL added after deployment_
- **Dashboard:** `/dashboard` · **Playground:** `/` · **OpenAPI:** `/docs` · **Health:** `/health`

The endpoint speaks the Anthropic Messages API, so the official SDK works against it unchanged:

```python
import anthropic

client = anthropic.Anthropic(base_url="https://<gateway-host>", api_key="<gateway key>")
msg = client.messages.create(
    model="auto",                                   # or haiku | sonnet | opus | a full model id
    max_tokens=400,
    messages=[{"role": "user", "content": "Summarise the CAP theorem in two sentences."}],
    extra_body={"routing": {"policy": "auto"}},     # auto | cheapest | best | latency (+ latency_slo_ms)
)
print(msg.content[0].text)
print(msg.model_extra["gateway"])                   # routing decision, attempts, cost, cache hit
```

## Architecture

```mermaid
flowchart LR
    C[Client<br/>Anthropic SDK / curl / playground] -->|POST /v1/messages| A

    subgraph GW[FastAPI gateway]
        direction LR
        A[Auth<br/>API key] --> RL[Rate limit<br/>token bucket per key]
        RL --> PII[PII redaction<br/>email, phone, SSN, card, IP, keys]
        PII --> R

        subgraph R[Router - LangGraph]
            direction TB
            P[policy node<br/>pinned / cheapest / best] -->|auto, latency| H[heuristics node<br/>features + confidence]
            H -->|confidence < 0.7| J[judge node<br/>claude-haiku-5-5<br/>structured output]
            H -->|confident| S[select node<br/>tier, latency SLO,<br/>budget pressure, breakers]
            J --> S
            P -->|decisive| S
        end

        R --> CA{Cache<br/>exact → semantic<br/>key includes model}
        CA -->|hit| OBS
        CA -->|miss| B[Budget reserve<br/>global cap + per-key daily]
        B --> EX

        subgraph EX[Executor]
            direction TB
            CH[chaos injector] --> BR[circuit breaker<br/>per model] --> T[timeout + retry<br/>decorrelated jitter] --> FB[fallback chain<br/>opus → sonnet → haiku]
        end

        EX --> ST[settle cost<br/>store in cache]
        ST --> OBS[(SQLite<br/>per-request record)]
    end

    EX -->|Messages API<br/>prompt caching passthrough| AN[Anthropic API]
    OBS --> D[/dashboard<br/>cost vs always-Opus,<br/>p50/p95, route mix/]
```

The pipeline order is deliberate (see [design decisions](#design-decisions--interview-talking-points)):

| Step | Module | What happens |
|---|---|---|
| 1. Auth | `app/governance.py` | `x-api-key` or `Authorization: Bearer`, constant-time compare |
| 2. Rate limit | `app/governance.py` | token bucket per key (`rpm` burst, `rpm/60` refill) |
| 3. PII redaction | `app/pii.py` | redacts system, messages, text blocks and tool results before anything else sees them |
| 4. Route | `app/router.py` | LangGraph: policy → heuristics → (Haiku judge if unsure) → select |
| 5. Cache | `app/cache.py` | exact match (in-memory LRU or Redis), then semantic (fastembed `bge-small`, cosine ≥ 0.92) |
| 6. Budget | `app/governance.py` | reserve worst-case cost against the global cap and the key's daily budget |
| 7. Execute | `app/gateway.py`, `app/reliability.py` | chaos → breaker → per-attempt timeout → retry → fall over to the next model |
| 8. Observe | `app/store.py` | cost, tokens, latency, TTFT, chosen and served model, cache hit, attempts → SQLite |

## Features

**Routing**
- Heuristic features: complexity keywords, simple-question patterns, prompt length, code blocks, enumerated requirements, tool use, conversation depth. Output: a class (`simple`/`moderate`/`complex`) and a confidence.
- When the confidence is below `HEURISTIC_CONFIDENCE_THRESHOLD`, a `claude-haiku-5-5` judge classifies the request with structured output (`output_config.format` JSON schema). Judge verdicts are cached, and its cost is charged to the request.
- Policies: `auto` (complexity → tier), `cheapest`, `best`, `latency` (most capable model whose observed p95 fits `latency_slo_ms`, stepping down otherwise). A model can also be pinned with `model`.
- Budget pressure: once a key has spent 80% of its daily budget, `auto` routes one tier lower instead of failing later.
- Breaker-aware: a model with an open breaker moves to the back of the chain before the call is made.

**Reliability**
- Closed error vocabulary (`timeout`, `rate_limit`, `server`, `overloaded`, `connection`, `invalid_request`, `auth`, `unknown`), and each kind has one policy: retry, fail over now, or stop.
- Retry with decorrelated jitter; `Retry-After` takes precedence. The SDK's own retries are off, so the gateway reads every error.
- Circuit breaker per model, based on the failure **rate** over a rolling window with a minimum-volume floor, plus half-open probes.
- Fallback chain goes down the ladder (Opus → Sonnet → Haiku; Haiku's only escape is up to Sonnet). Fallback answers are never cached under the routed model's key.
- Per-attempt timeouts, a first-byte timeout for streams, and an overall request deadline.
- Streaming fails over only before the first byte reaches the client. A failure after that is reported as an in-stream `error` event.
- Safe degraded mode: when every model fails, the gateway returns an honest `503 overloaded_error` with `degraded: true` and the attempt log.
- Server-side refusal fallbacks (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`) on Opus and Sonnet. Set `REFUSAL_FALLBACKS=` to turn them off.
- **Chaos mode**: the `x-chaos: error=0.5;latency=1500;kind=overloaded;models=opus` header affects one request. `POST /admin/chaos` sets a global fault. Injected faults go through the same breaker and fallback code as real faults.

**Caching**
- Exact match: the key is the tenant, the model and every field that changes the output (`system`, `messages`, `max_tokens`, `tools`, `thinking`, `output_config`, …), plus a schema version.
- Semantic: local ONNX embeddings (fastembed, `BAAI/bge-small-en-v1.5`, baked into the image), partitioned by tenant, model and system prompt. It covers only single-turn, text-only, tool-free requests.
- Anthropic prompt caching passthrough: `cache_control` on blocks or at the top level is forwarded unchanged, and `cache_read_input_tokens` / `cache_creation_input_tokens` are priced at their own rates.

**Governance**
- API keys come from `GATEWAY_API_KEYS` (`name:secret:rpm:daily_usd:max_tokens`), plus one public demo key with strict limits.
- The global spend cap (`GLOBAL_SPEND_CAP_USD`) is persisted in SQLite on a volume, so a restart does not reset it. Reservations stop concurrent requests from overshooting it together.
- Requests above a key's `max_tokens` are clamped. `temperature`/`top_p`/`top_k` are dropped (current models reject them). Thinking settings that the routed model would reject are adapted, so a fallback never fails with a 400 on a setting only the primary accepts.

**Observability**
- One SQLite row per request: policy, complexity, judge use, routed and served model, attempts, fallback, cache kind, all four token counts, cost, always-Opus baseline cost, router cost, latency, TTFT, status, error kind, chaos, PII count.
- `/dashboard` shows cumulative cost against always-Opus, route mix, p50/p95 latency by model, breaker states, budget, errors, and recent requests with the routing reason.
- Every response carries a `gateway` object and `x-gateway-*` headers. Streams end with a `gateway` event.

## API

| Method | Path | Auth | Purpose |
|---|---|---|---|
| POST | `/v1/messages` | key | Anthropic-compatible messages, `stream: true` for SSE |
| POST | `/v1/route` | key | Dry run: the routing decision and trace, no model call |
| GET | `/v1/models` | – | Catalog, prices, observed p95 |
| GET | `/v1/stats` | – | Aggregates for the dashboard (no prompt text) |
| GET | `/health` | – | Provider, breakers, budget, cache status |
| GET/POST | `/admin/chaos` | admin | Read or set global chaos |
| POST | `/admin/breakers/reset` | admin | Close all breakers |

Gateway extensions in the request body: `routing: {policy, latency_slo_ms}`. Headers: `x-gateway-policy`, `x-gateway-latency-slo-ms`, `x-chaos`.

```bash
curl -s $URL/v1/messages -H "x-api-key: demo-public-key" -H "content-type: application/json" \
  -H "x-chaos: error=1;models=opus" \
  -d '{"messages":[{"role":"user","content":"Design a distributed rate limiter and prove it correct"}]}' | jq .gateway
```

## Run locally

```bash
uv sync
cp .env.example .env               # leave ANTHROPIC_API_KEY empty to use the mock provider
uv run uvicorn app.main:create_app --factory --port 8080
```

Open http://localhost:8080 (playground) and http://localhost:8080/dashboard.

Without `ANTHROPIC_API_KEY`, the gateway runs a deterministic mock provider with tier-scaled latency. Routing, caching, chaos, breakers and the dashboard all work in mock mode. Only the Haiku judge is disabled.

```bash
uv run pytest -q                   # 67 tests, Anthropic calls mocked
docker build -t switchyard . && docker run -p 8080:8080 --env-file .env switchyard
```

## Deployment

_See the Deployment notes section, filled in after deploying._

## Design decisions & interview talking points

1. **Routing vs selection.** Model *selection* is a design-time choice. *Routing* is a per-request decision with a fallback chain. The router returns a decision object (model, chain, policy, complexity, confidence, reason, trace), so every routing choice can be explained afterwards. The dashboard's "why" column shows that trace.

2. **Cost-ordered cascade of estimators.** Heuristics cost microseconds and handle the confident ends of the distribution. The Haiku judge costs about $0.00004 and only sees the uncertain middle band. "No signal" is treated as low confidence, not as "simple". The judge can fail or time out without failing the request, because the router falls back to the heuristic verdict: the router must never become a single point of failure.

3. **Policies are constraints, not choices.** `cheapest`, `best` and `latency` narrow the candidate set instead of naming a model. A policy that names a model breaks when that model is deprecated. The latency policy reads observed p95 per model (priors until 5 samples exist) and steps down tiers until the SLO fits.

4. **Pipeline order is load-bearing.** PII redaction comes before routing and caching: the payload decides where it may go, and a redacted prompt must never share a cache entry with its raw twin. The cache comes after routing because the key includes the model: serving a cached Haiku answer to a request routed to Opus is a silent quality downgrade. Rate limiting comes before the cache, so cache-warm callers are still throttled. Budget reservation comes after the cache, because a hit spends nothing.

5. **Error vocabulary over attempt counting.** Retrying on a 429 or an overloaded error adds load to a provider that is already failing, so those fail over now. A 400 can't be fixed by any model, so it neither retries nor fails over. Timeouts and 5xx errors retry with decorrelated jitter, which avoids synchronized retry storms when a provider recovers, and honor `Retry-After`.

6. **Rate-based breaker with a volume floor.** A breaker keyed on consecutive failures sleeps through partial degradation (30% errors interleaved with successes never produce five failures in a row). A failure rate over a 60 s window with `min_calls` neither flaps on quiet routes nor misses a sick busy one. Half-open allows a bounded number of probes.

7. **Fallback direction and economics.** With one provider, failover cannot go "sideways", so it goes down the ladder: cheaper and faster, never an emergency tier that costs more than the primary. Worst-case latency is the sum of each tier's deadline, which is why attempts share one request deadline. Fallback answers are labelled (`fallback_used`, `served_model`) and never cached as if the routed model had produced them.

8. **Streaming can only fail over before the first byte.** The gateway opens the upstream stream and waits for its first event under a first-byte timeout before it sends any headers. After that point, failover would make the client see two answers spliced together, so a later failure becomes an in-stream error event.

9. **Semantic caching is narrow on purpose.** It applies only to single-turn, text-only, tool-free requests, partitioned by tenant, model and system prompt, with a high threshold (0.92). Multi-turn and tool traffic is where "similar" stops meaning "same answer". Cross-tenant hits are a data leak even when the answer is identical. The embedder runs locally (no per-lookup API cost) and is baked into the image, so it is ready seconds after boot.

10. **Budgets degrade before they fail.** A key past 80% of its daily budget gets routed one tier lower. At 100% it gets a 429. The global cap is a hard stop (402) that reserves worst-case cost (`input/3.5 + max_tokens` at the most expensive model in the chain) before the call, persisted in SQLite so a restart cannot reset it. This is what makes a public demo key safe to publish.

11. **Chaos goes through the real code path.** Injected faults raise the same `ProviderError` types as real ones, so they exercise the retry policy, the breaker and the fallback chain exactly as an outage would. The playground's chaos presets let you watch a breaker open, the router skip Opus, and degraded mode respond honestly.

12. **Cost accounting uses an honest baseline.** Savings are measured against "the same tokens on Opus 5.5". That is an approximation: a different model would produce a different number of tokens. A production version would measure it with shadow traffic. Router (judge) cost is charged to the request, so the savings figure is net of routing overhead.

13. **What I'd add next:** a second provider for true sideways failover, a retry budget (cap retries at ~10% of traffic), shadow evaluation of routing quality (send 1% of traffic to the other tiers and grade the answers), a kNN complexity estimator over logged traffic, and Postgres/Redis for multi-instance state (breakers and buckets are per-process today).

## Project layout

```
app/
  main.py          FastAPI app factory, routes, auth
  gateway.py       pipeline, executor, streaming relay, observation
  router.py        LangGraph router: heuristics, Haiku judge, policies, latency tracker
  reliability.py   error vocabulary, retry policy, circuit breaker, chaos
  cache.py         exact (memory/Redis) and semantic (fastembed) caches
  governance.py    API keys, token buckets, budget guard
  pii.py           PII redaction
  provider.py      Anthropic adapter and mock provider
  store.py         SQLite records and dashboard aggregates
  config.py        settings and model catalog with prices
  static/          playground and dashboard
tests/             pytest: router, breaker/retry/chaos, caches, governance/PII, end-to-end API
```
