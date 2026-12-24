"""Mask secrets before anything is written to the trace."""

from __future__ import annotations

import os
import re
from typing import Any

MASK = "[REDACTED]"

_TOKENS = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"
    r"|\bsk-[A-Za-z0-9_-]{16,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]+",
    re.DOTALL,
)
_BEARER = re.compile(r"(?i)\b(bearer\s+)[\w.~+/=-]{8,}")
_ASSIGNMENT = re.compile(
    r"(?i)([\w-]*(?:api[_-]?key|password|passwd|secret|token)[\"']?\s*[:=]\s*[\"']?)([^\s\"',;]{6,})"
)
_SECRET_NAME = re.compile(r"(?i)(?:key|token|secret|password)$")


class Redactor:
    def __init__(self) -> None:
        values = {value for name, value in os.environ.items() if _SECRET_NAME.search(name)}
        self._values = sorted((value for value in values if len(value) >= 8), key=len, reverse=True)

    def text(self, text: str) -> str:
        for value in self._values:
            text = text.replace(value, MASK)
        text = _TOKENS.sub(MASK, text)
        text = _BEARER.sub(lambda match: match[1] + MASK, text)
        return _ASSIGNMENT.sub(lambda match: match[1] + MASK, text)

    def scrub(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {
                key: MASK if isinstance(item, str) and _SECRET_NAME.search(key) else self.scrub(item)
                for key, item in value.items()
            }
        if isinstance(value, list | tuple):
            return [self.scrub(item) for item in value]
        return value
