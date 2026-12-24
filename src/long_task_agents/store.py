"""On-disk checkpoints. One directory per run, one state file per agent."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .budget import Spend


@dataclass
class State:
    task: str
    # Saved with the conversation and never rebuilt: the API rejects replayed thinking blocks when the
    # system prompt, the tools or an earlier message changed.
    system: str
    tools: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    max_output_tokens: int

    status: str = "running"  # running, done, stopped
    stop_reason: str = ""
    detail: str = ""
    result: str = ""
    verified: bool = False

    phase: str = "model"  # what to do next: model, tools or check
    conversation: int = 1
    steps: int = 0
    context_size: int = 0
    spend: Spend = field(default_factory=Spend)  # this agent's own calls, without its sub-agents
    elapsed: float = 0.0

    in_flight: str | None = None  # tool call whose handler has started and has no saved result
    results: dict[str, dict[str, Any]] = field(default_factory=dict)  # finished calls of this turn

    seen: list[str] = field(default_factory=list)  # fingerprints of earlier turns
    stale_turns: int = 0
    failed_checks: int = 0
    pauses: int = 0
    schema_failures: int = 0


class Store:
    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    def child(self, name: str) -> Store:
        return Store(self.dir / "children" / name)

    def children(self) -> set[str]:
        path = self.dir / "children"
        return {entry.name for entry in path.iterdir()} if path.exists() else set()

    def write_json(self, name: str, data: Any) -> None:
        """Replace a file atomically: after a crash it holds the old or the new content, never a mix."""
        temporary = self.dir / f"{name}.tmp"
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(data, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, self.dir / name)
        directory = os.open(self.dir, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def read_json(self, name: str) -> Any:
        return json.loads((self.dir / name).read_text(encoding="utf-8"))

    def save(self, state: State) -> None:
        self.write_json("state.json", asdict(state))

    def load(self) -> State | None:
        if not (self.dir / "state.json").exists():
            return None
        data = self.read_json("state.json")
        data["spend"] = Spend(**data["spend"])
        return State(**data)

    def tree_spend(self) -> Spend:
        """What this agent and all its sub-agents have spent, from their own checkpoints."""
        total = Spend()
        for path in self.dir.rglob("state.json"):
            total += Spend(**json.loads(path.read_text(encoding="utf-8"))["spend"])
        return total

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Keep two processes from continuing the same run. The OS drops the lock if we die."""
        with open(self.dir / "lock", "w") as file:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"run {self.dir.name} is already active in another process") from None
            yield
