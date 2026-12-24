import json
import os
import signal
import subprocess
import sys
import textwrap

import pytest
from conftest import limits, results

from long_task_agents.fake import say, use
from long_task_agents.runner import ConfigError, resume_run
from long_task_agents.store import Store

pytestmark = pytest.mark.anyio

APPEND = "open('log.txt', 'a').write('ran\\n')\n"
RUN = ("run_command", {"argv": ["python3", "append.py"]})


class Crash(BaseException):
    """Not an Exception, so no handler in the harness can swallow it, like a real process death."""


class ByPosition:
    """Answers from the length of the conversation, so a new process continues the same script."""

    def __init__(self, replies):
        self.replies = replies

    async def complete(self, request):
        return self.replies[sum(message["role"] == "assistant" for message in request.messages)]


def crash_at_save(monkeypatch, number, *, before):
    saves = 0
    original = Store.save

    def save(self, state):
        nonlocal saves
        saves += 1
        if saves == number and before:
            raise Crash
        original(self, state)
        if saves == number:
            raise Crash

    monkeypatch.setattr(Store, "save", save)
    return lambda: monkeypatch.setattr(Store, "save", original)


@pytest.mark.parametrize("before", [True, False], ids=["before save", "after save"])
async def test_a_crash_at_any_checkpoint_never_repeats_a_command(tmp_path, monkeypatch, before):
    """Crash at every save of the run in turn, then resume."""
    from conftest import Harness

    crashes = 0
    unknown = 0
    for number in range(1, 100):
        root = tmp_path / str(number)
        root.mkdir()
        harness = Harness(root)
        harness.write("append.py", APPEND)
        replies = [
            use(("write_file", {"path": "a.txt", "content": "a"}), RUN),
            use(("edit_file", {"path": "a.txt", "old": "a", "new": "ab"})),
            say("ok"),
        ]
        restore = crash_at_save(monkeypatch, number, before=before)
        try:
            await harness.start(ByPosition(replies), allow_commands=("python3",))
        except Crash:
            crashes += 1
        else:
            restore()
            break  # the run has fewer saves than this
        restore()

        state = await harness.resume(ByPosition(replies))
        assert state.status == "done"
        log = harness.workspace / "log.txt"
        runs = log.read_text().count("ran") if log.exists() else 0
        command = results(state, 0)[1]
        if "may or may not have taken effect" in command["content"]:
            unknown += 1
            assert command["is_error"] and runs <= 1
        else:
            assert runs == 1
        edit = results(state, 1)[0]
        assert harness.read("a.txt") == "ab" or "may or may not" in edit["content"]
    assert crashes >= 8
    assert unknown >= 1


def run_and_die(harness, model_source):
    """Start a run in a real child process that is expected to die."""
    script = f"""
        import asyncio, os
        from pathlib import Path
        from long_task_agents import Config, start_run
        from long_task_agents.fake import ScriptedModel, say, use

        model = ScriptedModel({model_source})
        config = Config(model="claude-opus-5-6", allow_commands=("python3",))
        asyncio.run(start_run("task", Path({str(harness.workspace)!r}), config, model,
                              runs=Path({str(harness.runs)!r}), run_id="test"))
    """
    return subprocess.run([sys.executable, "-c", textwrap.dedent(script)], capture_output=True, text=True)


async def test_process_killed_between_steps(harness):
    harness.write("append.py", APPEND)
    died = run_and_die(
        harness,
        '[use(("run_command", {"argv": ["python3", "append.py"]})), lambda request: os._exit(9)]',
    )
    assert died.returncode == 9, died.stderr
    state = await harness.resume([say("ok")])
    assert (state.status, state.steps) == ("done", 2)
    assert harness.read("log.txt") == "ran\n"
    assert results(state)[0]["content"] == "(no output)"


async def test_process_killed_while_a_command_runs(harness):
    harness.write("append.py", APPEND + f"import os; os.kill(os.getppid(), {int(signal.SIGKILL)})\n")
    died = run_and_die(harness, '[use(("run_command", {"argv": ["python3", "append.py"]}))]')
    assert died.returncode == -signal.SIGKILL, died.stderr
    state = await harness.resume([say("ok")])
    assert harness.read("log.txt") == "ran\n"  # not run a second time
    (result,) = results(state)
    assert result["is_error"] and "may or may not have taken effect" in result["content"]


async def test_wall_clock_stop_in_a_command_is_resumed_as_unknown(harness):
    script = [use(("run_command", {"argv": ["sleep", "30"]}))]
    await harness.start(script, allow_commands=("sleep",), limits=limits(seconds=0.3))
    state = await harness.resume([say("ok")], limits={"seconds": 60})
    assert state.status == "done"
    assert "may or may not" in results(state)[0]["content"]


async def test_resume_with_a_higher_limit_continues_the_count(harness):
    replies = [use(("write_file", {"path": "n", "content": str(number)})) for number in range(9)]
    await harness.start(replies[:3], limits=limits(steps=3))
    state = await harness.resume([], limits=None)
    assert (state.stop_reason, state.steps) == ("max_steps", 3)
    state = await harness.resume([*replies[3:5], say("ok")], limits={"steps": 10})
    assert (state.status, state.steps) == ("done", 6)


async def test_resume_keeps_the_saved_system_prompt_and_tools(harness, monkeypatch):
    await harness.start([use(("list_files", {"path": "."}))], limits=limits(steps=1))
    before = harness.model.requests[0]
    monkeypatch.setattr("long_task_agents.agent.SYSTEM", "a newer version of the harness")
    await harness.resume([say("ok")], limits={"steps": 5})
    after = harness.model.requests[0]
    assert (after.system, after.tools) == (before.system, before.tools)


async def test_resuming_a_finished_run_does_nothing(harness):
    await harness.start([say("ok")])
    state = await harness.resume([])
    assert (state.result, harness.model.requests) == ("ok", [])


async def test_a_run_cannot_be_active_twice(harness):
    await harness.start([use(("list_files", {"path": "."}))], limits=limits(steps=1))
    with Store(harness.dir).lock(), pytest.raises(RuntimeError, match="already active"):
        await harness.resume([say("ok")])


async def test_run_ids_cannot_leave_the_runs_directory(harness):
    with pytest.raises(ConfigError, match="bad run id"):
        await resume_run("../test", None, runs=harness.runs)


async def test_checkpoints_are_private(harness):
    await harness.start([say("ok")])
    assert json.loads((harness.dir / "state.json").read_text())["status"] == "done"
    for path in [harness.dir / "state.json", harness.dir / "trace.jsonl", harness.dir / "run.json"]:
        assert os.stat(path).st_mode & 0o077 == 0
