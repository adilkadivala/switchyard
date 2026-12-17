r"""The router: a LangGraph state machine that turns a request into a model
choice plus an ordered fallback chain.

    START -> policy --(pinned / cheapest / best)--------------------> select -> END
                    \-> heuristics --(confident)--------------------> select
                                   \-> judge (claude-haiku-5-5) -----> select

Cheap stages run first and stop the chain when they are confident; the LLM
judge only sees the uncertain middle band. Policies are constraints, not
choices: they narrow the candidate set and the selector picks within it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import BY_TIER, MODELS, cost_usd

log = logging.getLogger(__name__)

Complexity = Literal["simple", "moderate", "complex"]
Policy = Literal["auto", "cheapest", "best", "latency"]
POLICIES = ("auto", "cheapest", "best", "latency")
COMPLEXITY_TIER = {"simple": 0, "moderate": 1, "complex": 2}

# ---------------------------------------------------------------------------
# Heuristic features
# ---------------------------------------------------------------------------
_COMPLEX_TERMS = [
    "prove", "proof", "derive", "theorem", "architect", "system design", "design a", "trade-off",
    "tradeoff", "trade off", "optimiz", "optimis", "refactor", "debug", "race condition", "concurren",
    "distributed", "algorithm", "time complexity", "step by step", "step-by-step", "analyze", "analyse",
    "compare and contrast", "evaluate", "critique", "security", "threat model", "migrate", "migration",
    "implement", "write a program", "write code", "edge case", "rigorous", "formal", "strategy",
    "multi-step", "root cause", "reason about", "pros and cons", "in depth", "in-depth",
]
_SIMPLE_PATTERNS = [
    r"^\s*(hi|hello|hey|thanks|thank you|ok|okay)\b",
    r"\bwhat is the capital\b", r"\btranslate\b", r"\bspell\b", r"\bdefine\b", r"\bdefinition of\b",
    r"\bwhat does \w+ mean\b", r"\bconvert\b", r"\bsynonym\b", r"\bfix (the )?(grammar|typo|spelling)\b",
    r"\byes or no\b", r"\bone word\b", r"\bin one sentence\b", r"\btl;?dr\b", r"\bwhat time\b",
    r"\bhow many\b", r"\bwho (is|was)\b", r"\bwhen (is|was|did)\b", r"\bclassify\b", r"\bextract\b",
]


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b.get("text", "") if isinstance(b.get("text"), str) else ""
            for b in content
            if isinstance(b, dict)
        )
    return ""


def last_user_text(params: dict) -> str:
    for m in reversed(params.get("messages", [])):
        if m.get("role") == "user":
            t = _content_text(m.get("content"))
            if t.strip():
                return t
    return ""


@dataclass
class HeuristicResult:
    complexity: Complexity
    confidence: float
    score: float
    features: dict
    reason: str


def heuristic_complexity(params: dict) -> HeuristicResult:
    text = last_user_text(params)
    low = text.lower()
    all_text = _content_text(params.get("system", "")) + "".join(
        _content_text(m.get("content")) for m in params.get("messages", [])
    )
    est_tokens = len(all_text) // 4
    complex_hits = [t for t in _COMPLEX_TERMS if t in low]
    simple_hits = [p for p in _SIMPLE_PATTERNS if re.search(p, low)]
    code_blocks = low.count("```") // 2
    numbered = len(re.findall(r"(?m)^\s*(?:\d+[.)]|[-*])\s+\S", text))
    questions = text.count("?")
    turns = len(params.get("messages", []))
    has_tools = bool(params.get("tools"))

    s = 0.25
    reasons = []
    if complex_hits:
        s += min(0.45, 0.17 * len(complex_hits))
        reasons.append(f"complex terms {complex_hits[:3]}")
    if est_tokens > 3000:
        s += 0.25
        reasons.append(f"long context ~{est_tokens} tok")
    elif est_tokens > 600:
        s += 0.12
        reasons.append(f"medium context ~{est_tokens} tok")
    if code_blocks:
        s += 0.15
        reasons.append(f"{code_blocks} code block(s)")
    if numbered >= 3:
        s += 0.1
        reasons.append(f"{numbered} enumerated requirements")
    if questions >= 3:
        s += 0.05
    if has_tools:
        s += 0.1
        reasons.append("tools present")
    if turns > 6:
        s += 0.05
    if simple_hits and not complex_hits and est_tokens < 300:
        s -= 0.15 * min(2, len(simple_hits))
        reasons.append("simple pattern")
    if len(text) < 80 and not complex_hits and not code_blocks:
        s -= 0.1
        reasons.append("short prompt")
    s = max(0.0, min(1.0, s))

    if s < 0.35:
        cx: Complexity = "simple"
    elif s < 0.65:
        cx = "moderate"
    else:
        cx = "complex"
    # Confidence = distance to the nearest band boundary, squashed into [0.5, 1].
    dist = min(abs(s - 0.35), abs(s - 0.65))
    confidence = round(min(1.0, 0.5 + dist * 3.0), 3)
    if not reasons:
        # No signal either way: the score is a default, not evidence. Let the judge look.
        confidence = min(confidence, 0.55)
    features = {
        "score": round(s, 3),
        "est_tokens": est_tokens,
        "complex_terms": complex_hits[:5],
        "simple_patterns": len(simple_hits),
        "code_blocks": code_blocks,
        "enumerated": numbered,
        "turns": turns,
        "tools": has_tools,
    }
    return HeuristicResult(cx, confidence, s, features, "; ".join(reasons) or "baseline")


# ---------------------------------------------------------------------------
# LLM judge
# ---------------------------------------------------------------------------
JUDGE_SYSTEM = """You are the routing classifier inside an LLM gateway. Classify how much model capability the user's request needs.

- simple: lookup, chit-chat, short rewrite/translation, extraction, single-fact questions. A small fast model answers it as well as a large one.
- moderate: multi-paragraph writing, ordinary coding tasks, summarising long text, explanations that need some reasoning.
- complex: multi-step reasoning, non-trivial algorithms or debugging, system design, proofs, careful analysis where a weaker model would visibly fail.

Judge the request, not the topic's prestige. Do not answer the request itself."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "complexity": {"type": "string", "enum": ["simple", "moderate", "complex"]},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["complexity", "confidence", "reason"],
    "additionalProperties": False,
}


class Judge:
    """claude-haiku-5-5 structured-output classifier with a small result cache.

    The router must never be a single point of failure: any judge error or
    timeout falls back to the heuristic verdict.
    """

    def __init__(self, provider: Any, model: str, timeout_s: float = 6.0, max_cache: int = 1000):
        self.provider = provider
        self.model = model
        self.timeout_s = timeout_s
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self.max_cache = max_cache

    async def classify(self, text: str, hint: dict) -> dict:
        snippet = text[:4000]
        key = hashlib.blake2b(snippet.encode(), digest_size=12).hexdigest()
        if key in self._cache:
            return {**self._cache[key], "cost_usd": 0.0, "cached": True}
        prompt = (
            f"<request>\n{snippet}\n</request>\n"
            f"<signals>{json.dumps(hint)}</signals>\n"
            "Return the complexity class."
        )
        raw, usage = await asyncio.wait_for(
            self.provider.judge(JUDGE_SYSTEM, prompt, JUDGE_SCHEMA, self.model), timeout=self.timeout_s
        )
        data = json.loads(raw)
        if data.get("complexity") not in COMPLEXITY_TIER:
            raise ValueError(f"judge returned {data!r}")
        result = {
            "complexity": data["complexity"],
            "confidence": float(data.get("confidence", 0.7)),
            "reason": str(data.get("reason", ""))[:300],
            "cost_usd": cost_usd(self.model, usage) if self.model in MODELS else 0.0,
        }
        self._cache[key] = {k: v for k, v in result.items() if k != "cost_usd"}
        if len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)
        return result


# ---------------------------------------------------------------------------
# Latency tracking for the latency-SLO policy
# ---------------------------------------------------------------------------
class LatencyTracker:
    def __init__(self, window: int = 200, min_samples: int = 5):
        self.window = window
        self.min_samples = min_samples
        self._samples: dict[str, deque] = {}

    def observe(self, model: str, latency_ms: float) -> None:
        self._samples.setdefault(model, deque(maxlen=self.window)).append(latency_ms)

    def p95(self, model: str) -> float:
        s = self._samples.get(model)
        if not s or len(s) < self.min_samples:
            return MODELS[model].prior_p95_ms
        ordered = sorted(s)
        return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
class RouteState(TypedDict, total=False):
    params: dict
    policy: str
    pinned_model: str | None
    latency_slo_ms: int | None
    budget_pressure: float
    complexity: str | None
    confidence: float | None
    heuristic: dict
    judge: dict | None
    judge_cost_usd: float
    trace: list[str]
    model: str
    chain: list[str]
    reason: str


@dataclass
class RouteDecision:
    model: str
    chain: list[str]
    policy: str
    complexity: str | None
    confidence: float | None
    reason: str
    judge_used: bool
    judge_cost_usd: float
    trace: list[str] = field(default_factory=list)
    heuristic: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "fallback_chain": self.chain[1:],
            "policy": self.policy,
            "complexity": self.complexity,
            "confidence": self.confidence,
            "reason": self.reason,
            "judge_used": self.judge_used,
            "judge_cost_usd": round(self.judge_cost_usd, 8),
            "trace": self.trace,
            "heuristic": self.heuristic,
        }


def fallback_chain(primary: str) -> list[str]:
    """Fail over *down* the ladder (cheaper, faster); the cheapest model's
    only escape is one step up."""
    tier = MODELS[primary].tier
    down = [BY_TIER[t].id for t in range(tier - 1, -1, -1)]
    if not down:
        down = [BY_TIER[tier + 1].id] if tier + 1 in BY_TIER else []
    return [primary] + down


class Router:
    def __init__(
        self,
        judge: Judge | None,
        latency: LatencyTracker,
        is_open: Callable[[str], bool],
        confidence_threshold: float = 0.7,
        budget_pressure_fraction: float = 0.8,
    ):
        self.judge = judge
        self.latency = latency
        self.is_open = is_open
        self.threshold = confidence_threshold
        self.pressure_fraction = budget_pressure_fraction
        self.graph = self._build()

    # -- nodes ---------------------------------------------------------------
    async def _policy(self, st: RouteState) -> RouteState:
        trace = list(st.get("trace", []))
        if st.get("pinned_model"):
            trace.append(f"policy: caller pinned {st['pinned_model']}")
        else:
            trace.append(f"policy: {st['policy']}")
        return {"trace": trace}

    def _after_policy(self, st: RouteState) -> str:
        if st.get("pinned_model") or st["policy"] in ("cheapest", "best"):
            return "select"
        return "heuristics"

    async def _heuristics(self, st: RouteState) -> RouteState:
        h = heuristic_complexity(st["params"])
        trace = list(st.get("trace", []))
        trace.append(f"heuristics: {h.complexity} (score {h.score:.2f}, conf {h.confidence:.2f}) - {h.reason}")
        return {
            "complexity": h.complexity,
            "confidence": h.confidence,
            "heuristic": {**h.features, "reason": h.reason},
            "trace": trace,
        }

    def _after_heuristics(self, st: RouteState) -> str:
        if self.judge is not None and (st.get("confidence") or 0) < self.threshold:
            return "judge"
        return "select"

    async def _judge(self, st: RouteState) -> RouteState:
        trace = list(st.get("trace", []))
        try:
            text = last_user_text(st["params"])
            v = await self.judge.classify(text, {k: st["heuristic"].get(k) for k in ("est_tokens", "code_blocks", "tools", "turns")})
            trace.append(
                f"judge({self.judge.model}): {v['complexity']} (conf {v['confidence']:.2f})"
                + (" [cached]" if v.get("cached") else "")
                + f" - {v['reason']}"
            )
            return {
                "complexity": v["complexity"],
                "confidence": v["confidence"],
                "judge": v,
                "judge_cost_usd": v.get("cost_usd", 0.0),
                "trace": trace,
            }
        except Exception as e:  # noqa: BLE001 - router must not fail the request
            trace.append(f"judge unavailable ({type(e).__name__}); keeping heuristic verdict")
            return {"judge": None, "trace": trace}

    async def _select(self, st: RouteState) -> RouteState:
        trace = list(st.get("trace", []))
        policy = st["policy"]
        pinned = st.get("pinned_model")
        if pinned:
            model, reason = pinned, "caller pinned model"
        elif policy == "cheapest":
            model, reason = BY_TIER[0].id, "policy=cheapest"
        elif policy == "best":
            model, reason = BY_TIER[max(BY_TIER)].id, "policy=best"
        else:
            tier = COMPLEXITY_TIER[st.get("complexity") or "moderate"]
            reason = f"complexity={st.get('complexity')}"
            if st.get("budget_pressure", 0.0) >= self.pressure_fraction and tier > 0:
                tier -= 1
                reason += f"; budget pressure {st['budget_pressure']:.0%} -> down one tier"
            if policy == "latency":
                slo = st.get("latency_slo_ms") or 3000
                t = tier
                while t > 0 and self.latency.p95(BY_TIER[t].id) > slo:
                    t -= 1
                if t != tier:
                    reason += f"; p95 of {BY_TIER[tier].alias} > SLO {slo}ms -> {BY_TIER[t].alias}"
                else:
                    reason += f"; {BY_TIER[t].alias} p95 {self.latency.p95(BY_TIER[t].id):.0f}ms within SLO {slo}ms"
                tier = t
            model = BY_TIER[tier].id
        chain = fallback_chain(model)
        # Breaker-aware: an open breaker moves the model to the back of the chain.
        healthy = [m for m in chain if not self.is_open(m)]
        if healthy and healthy[0] != model:
            trace.append(f"select: breaker open for {model}, leading with {healthy[0]}")
            reason += f"; breaker open on {MODELS[model].alias}"
        ordered = healthy + [m for m in chain if m not in healthy]
        trace.append(f"select: {ordered[0]} (chain {' -> '.join(MODELS[m].alias for m in ordered)})")
        return {"model": ordered[0], "chain": ordered, "reason": reason, "trace": trace}

    def _build(self):
        g = StateGraph(RouteState)
        g.add_node("policy", self._policy)
        g.add_node("heuristics", self._heuristics)
        g.add_node("judge", self._judge)
        g.add_node("select", self._select)
        g.add_edge(START, "policy")
        g.add_conditional_edges("policy", self._after_policy, {"select": "select", "heuristics": "heuristics"})
        g.add_conditional_edges("heuristics", self._after_heuristics, {"judge": "judge", "select": "select"})
        g.add_edge("judge", "select")
        g.add_edge("select", END)
        return g.compile()

    async def route(
        self,
        params: dict,
        policy: str = "auto",
        pinned_model: str | None = None,
        latency_slo_ms: int | None = None,
        budget_pressure: float = 0.0,
    ) -> RouteDecision:
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r}; use one of {POLICIES}")
        st: RouteState = await self.graph.ainvoke(
            {
                "params": params,
                "policy": policy,
                "pinned_model": pinned_model,
                "latency_slo_ms": latency_slo_ms,
                "budget_pressure": budget_pressure,
                "trace": [],
                "judge_cost_usd": 0.0,
                "heuristic": {},
            }
        )
        return RouteDecision(
            model=st["model"],
            chain=st["chain"],
            policy=policy,
            complexity=st.get("complexity"),
            confidence=st.get("confidence"),
            reason=st["reason"],
            judge_used=bool(st.get("judge")),
            judge_cost_usd=st.get("judge_cost_usd", 0.0),
            trace=st.get("trace", []),
            heuristic=st.get("heuristic", {}),
        )
