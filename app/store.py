"""Per-request observability records in SQLite, plus dashboard aggregates."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

COLUMNS = [
    ("ts", "REAL"),
    ("request_id", "TEXT"),
    ("api_key", "TEXT"),
    ("policy", "TEXT"),
    ("complexity", "TEXT"),
    ("judge_used", "INTEGER"),
    ("requested_model", "TEXT"),
    ("routed_model", "TEXT"),
    ("served_model", "TEXT"),
    ("attempts", "INTEGER"),
    ("fallback_used", "INTEGER"),
    ("cache", "TEXT"),  # none | exact | semantic
    ("input_tokens", "INTEGER"),
    ("output_tokens", "INTEGER"),
    ("cache_read_tokens", "INTEGER"),
    ("cache_write_tokens", "INTEGER"),
    ("cost_usd", "REAL"),
    ("baseline_cost_usd", "REAL"),  # same tokens on always-Opus
    ("router_cost_usd", "REAL"),
    ("latency_ms", "REAL"),
    ("ttft_ms", "REAL"),
    ("status", "INTEGER"),
    ("error_kind", "TEXT"),
    ("stream", "INTEGER"),
    ("chaos", "INTEGER"),
    ("pii_redactions", "INTEGER"),
    ("reason", "TEXT"),
]


def _pct(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    return round(sorted_vals[min(len(sorted_vals) - 1, int(p * len(sorted_vals)))], 1)


class RequestStore:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        cols = ", ".join(f"{n} {t}" for n, t in COLUMNS)
        with self._lock:
            if path != ":memory:":
                self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute(f"CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY AUTOINCREMENT, {cols})")
            self.db.execute("CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts)")
            self.db.commit()

    def insert(self, rec: dict) -> None:
        names = [n for n, _ in COLUMNS]
        vals = [rec.get(n) for n in names]
        with self._lock:
            self.db.execute(
                f"INSERT INTO requests ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})", vals
            )
            self.db.commit()

    def total_spend(self) -> float:
        with self._lock:
            row = self.db.execute("SELECT COALESCE(SUM(cost_usd),0) + COALESCE(SUM(router_cost_usd),0) FROM requests").fetchone()
        return float(row[0])

    def daily_spend_by_key(self) -> dict[str, float]:
        start = time.mktime(time.strptime(time.strftime("%Y-%m-%d", time.gmtime()), "%Y-%m-%d")) - time.timezone
        with self._lock:
            rows = self.db.execute(
                "SELECT api_key, SUM(cost_usd) + SUM(router_cost_usd) FROM requests WHERE ts >= ? GROUP BY api_key",
                (start,),
            ).fetchall()
        return {r[0]: float(r[1] or 0) for r in rows}

    def stats(self, limit: int = 5000) -> dict:
        with self._lock:
            rows = [
                dict(r)
                for r in self.db.execute("SELECT * FROM requests ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            ]
        rows.reverse()
        ok = [r for r in rows if r["status"] == 200]
        cost = sum((r["cost_usd"] or 0) + (r["router_cost_usd"] or 0) for r in ok)
        baseline = sum(r["baseline_cost_usd"] or 0 for r in ok)
        exact = sum(1 for r in ok if r["cache"] == "exact")
        semantic = sum(1 for r in ok if r["cache"] == "semantic")
        fallback = sum(1 for r in ok if r["fallback_used"])

        def lat(subset):
            v = sorted(r["latency_ms"] for r in subset if r["latency_ms"] is not None)
            return {"p50": _pct(v, 0.5), "p95": _pct(v, 0.95), "n": len(v)}

        by_model: dict[str, list] = {}
        for r in ok:
            key = "cache" if r["cache"] != "none" else (r["served_model"] or "?")
            by_model.setdefault(key, []).append(r)

        route_mix: dict[str, int] = {}
        for r in ok:
            k = f"cache:{r['cache']}" if r["cache"] != "none" else (r["served_model"] or "?")
            route_mix[k] = route_mix.get(k, 0) + 1
        complexity_mix: dict[str, int] = {}
        for r in ok:
            k = r["complexity"] or ("pinned/policy")
            complexity_mix[k] = complexity_mix.get(k, 0) + 1
        errors: dict[str, int] = {}
        for r in rows:
            if r["status"] != 200:
                k = r["error_kind"] or str(r["status"])
                errors[k] = errors.get(k, 0) + 1

        series = []
        c_cum = b_cum = 0.0
        for i, r in enumerate(ok[-1000:]):
            c_cum += (r["cost_usd"] or 0) + (r["router_cost_usd"] or 0)
            b_cum += r["baseline_cost_usd"] or 0
            series.append({"i": i + 1, "ts": r["ts"], "cost": round(c_cum, 6), "baseline": round(b_cum, 6)})

        recent = [
            {
                k: r[k]
                for k in (
                    "ts", "api_key", "policy", "complexity", "served_model", "cache", "attempts",
                    "fallback_used", "input_tokens", "output_tokens", "cost_usd", "baseline_cost_usd",
                    "latency_ms", "status", "error_kind", "stream", "chaos", "pii_redactions", "reason",
                )
            }
            for r in rows[-25:]
        ][::-1]

        return {
            "summary": {
                "requests": len(rows),
                "ok": len(ok),
                "errors": len(rows) - len(ok),
                "cost_usd": round(cost, 6),
                "baseline_cost_usd": round(baseline, 6),
                "saved_usd": round(baseline - cost, 6),
                "saved_pct": round(100 * (baseline - cost) / baseline, 1) if baseline else 0.0,
                "cache_hit_rate": round((exact + semantic) / len(ok), 3) if ok else 0.0,
                "exact_hits": exact,
                "semantic_hits": semantic,
                "fallback_rate": round(fallback / len(ok), 3) if ok else 0.0,
            },
            "latency": {"overall": lat(ok), "by_model": {k: lat(v) for k, v in sorted(by_model.items())}},
            "route_mix": route_mix,
            "complexity_mix": complexity_mix,
            "errors": errors,
            "series": series,
            "recent": recent,
        }
