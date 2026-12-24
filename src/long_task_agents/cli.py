"""The `lta` command."""

from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import sys
from pathlib import Path
from typing import Any

from .budget import Limits
from .config import DEFAULT_MODEL, READ_ONLY_COMMANDS, Config, ConfigError
from .evals import TASKS, run_task
from .models import AnthropicModel
from .runner import DEFAULT_RUNS, deny, new_run_id, resume_run, run_directory, start_run
from .store import State, Store
from .trace import printable, read_spans, render

LIMIT_FLAGS = {"max_steps": "steps", "max_tokens": "tokens", "max_cost": "cost_usd", "max_seconds": "seconds"}


async def _allow(_name: str, _arguments: dict[str, Any], _risk: str) -> bool:
    return True


class TerminalApprover:
    """Asks on the terminal, one question at a time even when sub-agents run in parallel."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()

    async def __call__(self, name: str, arguments: dict[str, Any], risk: str) -> bool:
        async with self._lock:
            loop = asyncio.get_running_loop()
            answer: asyncio.Future[str] = loop.create_future()
            question = f"{printable(f'{name} {json.dumps(arguments)}')}\n{printable(risk)}. Allow? [y/N] "
            print(question, end="", file=sys.stderr, flush=True)
            # A reader instead of a thread, so a time limit or Ctrl-C can interrupt the wait.
            loop.add_reader(sys.stdin, lambda: answer.done() or answer.set_result(sys.stdin.readline()))
            try:
                return (await answer).strip().lower() in ("y", "yes")
            finally:
                loop.remove_reader(sys.stdin)


def _approver(args: argparse.Namespace) -> Any:
    if args.yes:
        return _allow
    return TerminalApprover() if sys.stdin.isatty() else deny


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lta", description="Run long tasks with an LLM agent.")
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS, help="default: %(default)s")

    models = argparse.ArgumentParser(add_help=False)
    models.add_argument("--model", default=DEFAULT_MODEL)
    models.add_argument("--subagent-model", help="default: same as --model")
    models.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])

    execution = argparse.ArgumentParser(add_help=False)
    execution.add_argument("--max-steps", type=int, help="model calls of the main agent")
    execution.add_argument("--max-tokens", type=int, help="tokens processed, including sub-agents")
    execution.add_argument("--max-cost", type=float, help="US dollars, including sub-agents")
    execution.add_argument("--max-seconds", type=float, help="active time")
    execution.add_argument("--yes", action="store_true", help="approve every risky call without asking")

    run = commands.add_parser("run", parents=[common, models, execution], help="start a task")
    run.add_argument("task")
    run.add_argument("--workspace", type=Path, required=True)
    run.add_argument(
        "--check",
        action="append",
        default=[],
        metavar="COMMAND",
        help="must exit 0 before the task counts as done; repeatable",
    )
    run.add_argument(
        "--protect",
        action="append",
        default=[],
        metavar="FILE",
        help="file the agent must not change; repeatable",
    )
    run.add_argument(
        "--allow",
        action="append",
        default=[],
        metavar="PROGRAM",
        help=f"also allow this program, besides {', '.join(READ_ONLY_COMMANDS)}",
    )
    run.add_argument(
        "--ask", action="append", default=[], metavar="PROGRAM", help="allow this program after approval"
    )

    resume = commands.add_parser(
        "resume", parents=[common, execution], help="continue a crashed or stopped run"
    )
    resume.add_argument("run_id")

    trace = commands.add_parser("trace", parents=[common], help="show what a run did")
    trace.add_argument("run_id")

    evals = commands.add_parser("eval", parents=[common, models], help="run the eval suite")
    evals.add_argument(
        "--live", action="store_true", help="call the real model (billed); default: scripted fake, no network"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handler = {"run": _run, "resume": _resume, "trace": _trace, "eval": _eval}[args.command]
    try:
        return handler(args)
    except (ConfigError, RuntimeError) as error:
        print(f"lta: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nlta: interrupted; the last checkpoint is kept, continue with `lta resume`", file=sys.stderr)
        return 130


def _limits(args: argparse.Namespace) -> dict[str, float]:
    return {
        name: getattr(args, flag) for flag, name in LIMIT_FLAGS.items() if getattr(args, flag) is not None
    }


def _run(args: argparse.Namespace) -> int:
    config = Config(
        model=args.model,
        subagent_model=args.subagent_model,
        effort=args.effort,
        limits=Limits(**_limits(args)),
        checks=tuple(tuple(shlex.split(check)) for check in args.check),
        protect=tuple(args.protect),
        allow_commands=(*READ_ONLY_COMMANDS, *args.allow),
        ask_commands=tuple(args.ask),
    )
    run_id = new_run_id()
    print(f"run {run_id}", file=sys.stderr)
    state = asyncio.run(
        start_run(
            args.task,
            args.workspace,
            config,
            AnthropicModel(),
            approve=_approver(args),
            runs=args.runs_dir,
            run_id=run_id,
        )
    )
    return _report(state, run_id, args.runs_dir)


def _resume(args: argparse.Namespace) -> int:
    state = asyncio.run(
        resume_run(
            args.run_id, AnthropicModel(), approve=_approver(args), runs=args.runs_dir, limits=_limits(args)
        )
    )
    return _report(state, args.run_id, args.runs_dir)


def _report(state: State, run_id: str, runs: Path) -> int:
    print(state.result)
    verdict = f"stopped: {state.stop_reason} {state.detail}"
    if state.status == "done":
        verdict = "done, checks passed" if state.verified else "done, not verified (no --check given)"
    cost = Store(run_directory(runs, run_id)).tree_spend().cost_usd
    print(f"run {run_id}  {printable(verdict)}  steps={state.steps}  ${cost:.4f}", file=sys.stderr)
    return 0 if state.status == "done" else 1


def _trace(args: argparse.Namespace) -> int:
    path = run_directory(args.runs_dir, args.run_id) / "trace.jsonl"
    print(render(read_spans(path)) if path.exists() else "no trace yet")
    return 0


def _eval(args: argparse.Namespace) -> int:
    if args.live:
        config = Config(model=args.model, subagent_model=args.subagent_model, effort=args.effort)
        model = AnthropicModel()
        print(f"LIVE: {config.model}")
    else:
        config, model = Config(model="scripted-fake"), None
        print("SCRIPTED FAKE: this tests the harness, not model quality. Token counts are made up.")

    async def run_all() -> int:
        failures = 0
        for task in TASKS:
            result = await run_task(task, args.runs_dir, config, model)
            failures += not result.passed
            cost = Store(run_directory(args.runs_dir, result.run_id)).tree_spend().cost_usd
            state, verdict = result.state, "PASS" if result.passed else "FAIL"
            print(
                f"{verdict}  {task.name:<17} stop={state.stop_reason:<20}"
                f" steps={state.steps:<3} ${cost:.4f}  {result.run_id}"
            )
        return failures

    failures = asyncio.run(run_all())
    print(f"{len(TASKS) - failures}/{len(TASKS)} passed")
    return 1 if failures else 0
