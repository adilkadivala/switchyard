"""PII redaction applied to the request body before routing, caching or the provider.

Data classification has to precede routing (the payload decides what may
leave the building), and it has to precede caching (a redacted prompt must
never share a cache entry with its unredacted twin).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "API_KEY",
        re.compile(
            r"\b(?:sk-ant-[A-Za-z0-9_\-]{10,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,})\b"
        ),
    ),
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ \-]?){12,18}\d\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    (
        "PHONE",
        re.compile(r"(?<![\w+])(?:\+\d{1,3}[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]?\d{3}[\s.\-]?\d{4}(?!\w)"),
    ),
    ("IP_ADDRESS", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
]


def _luhn_ok(candidate: str) -> bool:
    digits = [int(c) for c in candidate if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def redact_text(text: str, counts: Counter | None = None) -> tuple[str, Counter]:
    counts = counts if counts is not None else Counter()
    for label, pattern in _PATTERNS:

        def _sub(m: re.Match[str], label: str = label) -> str:
            if label == "CREDIT_CARD" and not _luhn_ok(m.group(0)):
                return m.group(0)
            counts[label] += 1
            return f"[REDACTED_{label}]"

        text = pattern.sub(_sub, text)
    return text, counts


def _redact_content(content: Any, counts: Counter) -> Any:
    if isinstance(content, str):
        return redact_text(content, counts)[0]
    if isinstance(content, list):
        out = []
        for block in content:
            if isinstance(block, dict):
                block = dict(block)
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    block["text"] = redact_text(block["text"], counts)[0]
                elif block.get("type") == "tool_result" and "content" in block:
                    block["content"] = _redact_content(block["content"], counts)
            out.append(block)
        return out
    return content


def redact_request(body: dict) -> tuple[dict, dict[str, int]]:
    """Return a redacted copy of an Anthropic Messages request and per-type counts."""
    counts: Counter = Counter()
    body = dict(body)
    if "system" in body:
        body["system"] = _redact_content(body["system"], counts)
    body["messages"] = [
        {**m, "content": _redact_content(m.get("content"), counts)} for m in body.get("messages", [])
    ]
    return body, dict(counts)
