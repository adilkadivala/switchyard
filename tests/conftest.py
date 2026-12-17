import hashlib
import re

import numpy as np
import pytest

from app.config import Settings


class FakeEmbedder:
    """Bag-of-words hashing embedder: deterministic, no model download."""

    ready = True

    async def embed(self, text: str) -> np.ndarray:
        v = np.zeros(256, dtype=np.float32)
        for w in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1.0
        return v / (np.linalg.norm(v) or 1.0)


class FakeClock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        anthropic_api_key=None,
        mock_llm=True,
        db_path=str(tmp_path / "gw.db"),
        gateway_api_keys="team:team-secret:1000:10:2048",
        demo_api_key="demo-key",
        demo_rpm=1000,
        demo_daily_budget_usd=1.0,
        demo_max_tokens=512,
        admin_api_key="admin-secret",
        global_spend_cap_usd=5.0,
        semantic_cache_enabled=True,
        semantic_threshold=0.9,
        retry_base_delay_s=0.0,
        retry_max_delay_s=0.0,
        attempt_timeout_s=2.0,
        first_byte_timeout_s=2.0,
        request_deadline_s=10.0,
    )
