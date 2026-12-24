"""JSONL trace with nested spans, and the reader behind `lta trace`."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from .redact import Redactor

PREVIEW = 300
# asyncio copies the context into each task, so concurrent sub-agents nest under the right parent.
_current: ContextVar[str | None] = ContextVar("span", default=None)


class Tracer:
    """Each span is a start line and an end line; a start without an end marks where a process died."""

    def __init__(self, path: Path) -> None:
        self._redactor = Redactor()
        torn = path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n")
        self._file = os.fdopen(
            os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a", encoding="utf-8"
        )
        if torn:
            self._file.write("\n")

    def close(self) -> None:
        self._file.close()

    def preview(self, text: str) -> str:
        text = self._redactor.text(text)  # before cutting, so half a secret cannot slip through
        return text if len(text) <= PREVIEW else f"{text[:PREVIEW]}... ({len(text)} chars)"

    @contextmanager
    def span(self, kind: str, name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
        """Yields a dict; whatever is put in it is written with the end line."""
        span = uuid.uuid4().hex[:12]
        self._write("start", span, parent=_current.get(), kind=kind, name=name, **attributes)
        token = _current.set(span)
        started = time.monotonic()
        end: dict[str, Any] = {}
        try:
            yield end
        except BaseException as error:
            end.setdefault("error", f"{type(error).__name__}: {error}")
            raise
        finally:
            _current.reset(token)
            self._write("end", span, seconds=round(time.monotonic() - started, 4), **end)

    def _write(self, event: str, span: str, **fields: Any) -> None:
        line = {"ts": round(time.time(), 3), "event": event, "span": span, **self._redactor.scrub(fields)}
        self._file.write(json.dumps(line) + "\n")
        self._file.flush()


def read_spans(path: Path) -> list[dict[str, Any]]:
    """Merge start and end lines into spans, in start order. Lines torn by a crash are skipped."""
    spans: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        spans.setdefault(event["span"], {"finished": False}).update(event)
        if event["event"] == "end":
            spans[event["span"]]["finished"] = True
    return list(spans.values())


def render(spans: list[dict[str, Any]]) -> str:
    children: dict[str | None, list[dict[str, Any]]] = {}
    for span in spans:
        children.setdefault(span["parent"], []).append(span)

    lines: list[str] = []

    def walk(parent: str | None, depth: int) -> None:
        for span in children.get(parent, []):
            lines.append("  " * depth + _line(span))
            walk(span["span"], depth + 1)

    walk(None, 0)
    return "\n".join([*lines, "", *_summary(spans)])


def _line(span: dict[str, Any]) -> str:
    parts = [f"{span['kind']} {span['name']}"]
    if "input" in span:
        parts.append(_cut(span["input"]))
    if "prompt_tokens" in span:
        parts.append(f"in={span['prompt_tokens']} (cached {span['cache_read']}) out={span['output_tokens']}")
        parts.append(f"${span['cost_usd']:.4f}")
    if span.get("stop"):
        parts.append(f"-> {span['stop']}")
    if span.get("error"):
        parts.append(f"ERROR {_cut(span['error'])}")
    parts.append(f"[{span['seconds']:.2f}s]" if span["finished"] else "[unfinished]")
    return printable("  ".join(parts))


def _cut(text: str) -> str:
    return text if len(text) <= 100 else f"{text[:100]}..."


def _summary(spans: list[dict[str, Any]]) -> list[str]:
    calls = [span for span in spans if span["kind"] == "model_call"]
    tools = [span for span in spans if span["kind"] == "tool"]
    runs = [span for span in spans if span["kind"] == "run"]
    counts = Counter(span["name"] for span in tools)
    prompt = sum(span.get("prompt_tokens", 0) for span in calls)
    cached = sum(span.get("cache_read", 0) for span in calls)
    return [
        f"stop reason   {(runs[-1].get('stop') if runs else None) or 'none (still running or crashed)'}",
        f"processes     {len(runs)}",
        f"model calls   {len(calls)} ({sum('error' in span for span in calls)} failed)",
        f"tool calls    {len(tools)} ({sum('error' in span for span in tools)} failed)"
        + "".join(f"  {name}={count}" for name, count in counts.most_common()),
        f"sub-agents    {sum(span['kind'] == 'subagent' for span in spans)}",
        f"tokens        in={prompt} (cached {cached}) out={sum(s.get('output_tokens', 0) for s in calls)}",
        f"cost          ${sum(span.get('cost_usd', 0) for span in calls):.4f}",
        f"active time   {sum(span.get('seconds', 0) for span in runs):.2f}s",
    ]


def printable(text: str) -> str:
    """Escape control characters, so model or file text cannot drive the terminal."""
    return "".join(char if char.isprintable() else char.encode("unicode_escape").decode() for char in text)
