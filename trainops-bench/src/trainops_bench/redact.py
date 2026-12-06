# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
"""Keys out of everything that is kept.

A run is given a key to the model it benchmarks. The key is held in memory while the run lasts and is never
written anywhere; and whatever the run does write (transcripts, errors, logs) passes through :func:`redact`
first, in case a model's endpoint or a tool's output echoed one."""

from __future__ import annotations

import re

_PATTERNS = (
    (re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_\-]{16,}"), "[key]"),  # OpenAI-style, Anthropic's, and many like them
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}"), "[key]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"), "[key]"),
    (re.compile(r"\bpypi-[A-Za-z0-9_\-]{20,}"), "[key]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[key]"),
    (re.compile(r"(?i)\b(bearer|authorization:?)\s+[A-Za-z0-9_\-\.=]{16,}"), r"\1 [key]"),
    (re.compile(r"(?i)\b(api[_-]?key|token|secret|password)(\"?\s*[:=]\s*\"?)[A-Za-z0-9_\-\.]{12,}"), r"\1\2[key]"),
)


def redact(text: str, also: tuple = ()) -> str:
    """``text`` with everything that looks like a key blanked, and every string of ``also`` (the run's own keys)
    wherever it stands."""
    for secret in also:
        if secret and len(secret) >= 6:
            text = text.replace(secret, "[key]")
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


__all__ = ["redact"]
