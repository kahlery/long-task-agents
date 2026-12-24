"""A scripted model: deterministic replies, no network. It tests the harness and says nothing about a real
model's quality. Token counts are made up."""

from __future__ import annotations

import copy
import itertools
from collections.abc import Callable, Sequence
from typing import Any

from .budget import Usage
from .models import Reply, Request

USAGE = Usage(input=1000, output=100)
_ids = itertools.count(1)

Scripted = Reply | BaseException | Callable[[Request], Reply]


def say(text: str, *, usage: Usage = USAGE, stop_reason: str = "end_turn") -> Reply:
    return Reply([{"type": "text", "text": text}], stop_reason, usage)


def use(*calls: tuple[str, dict[str, Any]], usage: Usage = USAGE) -> Reply:
    """One assistant turn with a thinking block and one or more tool calls."""
    thinking = {"type": "thinking", "thinking": "", "signature": f"fake-signature-{next(_ids)}"}
    blocks = [
        {"type": "tool_use", "id": f"toolu_fake_{next(_ids)}", "name": name, "input": arguments}
        for name, arguments in calls
    ]
    return Reply([thinking, *blocks], "tool_use", usage)


class ScriptedModel:
    """`scripts` maps a text to the replies for the agent whose first message contains it. Entries are
    matched in order, so put "" last to catch the main agent."""

    def __init__(self, scripts: dict[str, Sequence[Scripted]] | Sequence[Scripted]) -> None:
        if not isinstance(scripts, dict):
            scripts = {"": scripts}
        self._scripts = {key: iter(replies) for key, replies in scripts.items()}
        self.requests: list[Request] = []

    async def complete(self, request: Request) -> Reply:
        self.requests.append(copy.deepcopy(request))
        first = request.messages[0]["content"]
        script = next(replies for key, replies in self._scripts.items() if key in first)
        reply = next(script, None)
        if reply is None:
            raise AssertionError(f"the script has no reply left for: {first[:80]!r}")
        if isinstance(reply, BaseException):
            raise reply
        return reply(request) if callable(reply) else reply
