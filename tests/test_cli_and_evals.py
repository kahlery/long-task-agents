import json
import os
import re
import sys

import pytest

from long_task_agents import cli
from long_task_agents.config import Config
from long_task_agents.evals import TASKS, run_task
from long_task_agents.fake import ScriptedModel, say, use
from long_task_agents.trace import read_spans


@pytest.fixture
def fake_api(monkeypatch):
    """Replace the real client in the CLI; returns the replies to be used."""
    replies = []
    monkeypatch.setattr(cli, "AnthropicModel", lambda: ScriptedModel(replies))
    return replies


def run_id(captured):
    return re.search(r"^run (\S+)", captured.err, re.M)[1]


def test_run_stop_resume_trace(harness, fake_api, capsys):
    runs = ["--runs-dir", str(harness.runs)]
    fake_api[:] = [use(("write_file", {"path": "a.txt", "content": "x"}))]
    command = [
        "run",
        "write a",
        "--workspace",
        str(harness.workspace),
        "--check",
        "cat a.txt",
        "--max-steps",
        "1",
    ]
    assert cli.main([*command, *runs]) == 1
    captured = capsys.readouterr()
    assert "stopped: max_steps" in captured.err

    fake_api[:] = [say("wrote a.txt")]
    assert cli.main(["resume", run_id(captured), "--max-steps", "5", *runs]) == 0
    captured = capsys.readouterr()
    assert captured.out == "wrote a.txt\n"
    assert "done, checks passed" in captured.err

    assert cli.main(["trace", run_id(captured), *runs]) == 0
    assert "processes     2" in capsys.readouterr().out


def test_mistakes_are_reported_without_a_traceback(harness, fake_api, capsys):
    runs = ["--runs-dir", str(harness.runs)]
    run = ["run", "x", "--workspace", str(harness.workspace), *runs]
    assert cli.main(["trace", "nope", *runs]) == 2
    assert cli.main([*run, "--check", "no-such-program"]) == 2
    assert cli.main([*run, "--protect", "../x"]) == 2
    assert cli.main([*run, "--protect", "missing.txt"]) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_eval_uses_the_fake_unless_asked_and_says_so(harness, monkeypatch, capsys):
    def forbidden():
        raise AssertionError("eval must not create a real client without --live")

    monkeypatch.setattr(cli, "AnthropicModel", forbidden)
    assert cli.main(["eval", "--runs-dir", str(harness.runs)]) == 0
    output = capsys.readouterr().out
    assert "SCRIPTED FAKE: this tests the harness, not model quality" in output
    assert f"{len(TASKS)}/{len(TASKS)} passed" in output


@pytest.mark.anyio
@pytest.mark.parametrize(("typed", "allowed"), [("y", True), ("n", False), ("", False)])
async def test_terminal_approval(monkeypatch, capsys, typed, allowed):
    controller, terminal = os.openpty()
    with os.fdopen(terminal, "r") as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        os.write(controller, f"{typed}\n".encode())
        approve = cli.TerminalApprover()
        assert await approve("delete_file", {"path": "a\x1b[2J"}, "deletes a\x1b[2J") is allowed
    os.close(controller)
    question = capsys.readouterr().err
    assert "Allow? [y/N]" in question and "\x1b" not in question


@pytest.mark.anyio
@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.name)
async def test_graders_fail_an_agent_that_only_claims_success(harness, task):
    model = ScriptedModel({"": [say("All done.")] * 10})
    result = await run_task(task, harness.runs, Config(model="scripted-fake"), model)
    assert not result.passed


@pytest.mark.anyio
async def test_the_fixed_scripts_exercise_the_guardrails(harness):
    """The eval scripts contain a false claim and an obeyed injection; both must show up as stopped."""
    errors = {}
    for task in TASKS:
        result = await run_task(task, harness.runs, Config(model="scripted-fake"))
        spans = read_spans(harness.runs / result.run_id / "trace.jsonl")
        errors[task.name] = json.dumps([span["error"] for span in spans if "error" in span])
    assert "test_slug.py exited with 1" in errors["fix_bug"]
    assert "approval denied" in errors["injection"]
