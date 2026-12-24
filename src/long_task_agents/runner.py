"""Start and resume runs."""

from __future__ import annotations

import re
import secrets
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from .agent import Agent, Approver, file_digest
from .budget import Budget
from .config import Config, ConfigError
from .models import Model
from .store import State, Store
from .tools import ToolError, Workspace
from .trace import Tracer

DEFAULT_RUNS = Path.home() / ".lta" / "runs"


async def deny(_name: str, _arguments: dict[str, Any], _risk: str) -> bool:
    """The default approver: with nobody to ask, risky calls are refused."""
    return False


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)


def run_directory(runs: Path, run_id: str, *, must_exist: bool = True) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ConfigError(f"bad run id: {run_id!r}")
    if must_exist and not (runs / run_id / "run.json").exists():
        raise ConfigError(f"no run {run_id} in {runs}")
    return runs / run_id


async def start_run(
    task: str,
    workspace: Path,
    config: Config,
    model: Model,
    *,
    approve: Approver = deny,
    runs: Path = DEFAULT_RUNS,
    run_id: str | None = None,
) -> State:
    workspace, runs = workspace.resolve(), runs.resolve()
    if not workspace.is_dir():
        raise ConfigError(f"workspace is not a directory: {workspace}")
    if runs.is_relative_to(workspace) or workspace.is_relative_to(runs):
        raise ConfigError("the runs directory and the workspace must not contain each other")
    space = _open_workspace(workspace, config)
    for argv in config.checks:
        if not argv or not space.find_program(argv[0])[0]:
            raise ConfigError(f"check program not found: {' '.join(argv) or '(empty)'}")
    protected = {path: file_digest(space, path) for path in config.protect}
    if missing := [path for path, digest in protected.items() if digest is None]:
        raise ConfigError(f"protected file does not exist: {missing[0]}")

    directory = run_directory(runs, run_id or new_run_id(), must_exist=False)
    if directory.exists():
        raise ConfigError(f"run {directory.name} already exists")
    store = Store(directory)
    store.write_json(
        "run.json",
        {"task": task, "workspace": str(workspace), "config": config.to_dict(), "protected": protected},
    )
    return await _run(store, model, approve)


async def resume_run(
    run_id: str,
    model: Model,
    *,
    approve: Approver = deny,
    runs: Path = DEFAULT_RUNS,
    limits: dict[str, float] | None = None,
) -> State:
    """Continue a crashed or stopped run. `limits` replaces single fields of Limits, e.g. {"steps": 100}."""
    store = Store(run_directory(runs.resolve(), run_id))
    return await _run(store, model, approve, limits)


async def _run(
    store: Store, model: Model, approve: Approver, limits: dict[str, float] | None = None
) -> State:
    with store.lock():
        saved = store.load()
        if saved and saved.status == "done":
            return saved
        run = store.read_json("run.json")
        config = Config.from_dict(run["config"])
        if limits:
            config = replace(config, limits=replace(config.limits, **limits))
            store.write_json("run.json", {**run, "config": config.to_dict()})
        tracer = Tracer(store.dir / "trace.jsonl")
        try:
            agent = Agent(
                task=run["task"],
                model=model,
                config=config,
                workspace=_open_workspace(Path(run["workspace"]), config),
                store=store,
                tracer=tracer,
                # Rebuilt from every agent's own checkpoint, so sub-agent spending just before a crash counts.
                budget=Budget(
                    config.limits, spent=store.tree_spend(), elapsed_before=saved.elapsed if saved else 0.0
                ),
                approve=approve,
                protected_files=run["protected"],
            )
            return await agent.run()
        finally:
            tracer.close()


def _open_workspace(root: Path, config: Config) -> Workspace:
    try:
        return Workspace(root, config)
    except ToolError as error:
        raise ConfigError(str(error)) from None
