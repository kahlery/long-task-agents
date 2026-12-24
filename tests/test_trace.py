import json

import pytest
from conftest import limits

from long_task_agents.budget import Usage
from long_task_agents.fake import say, use
from long_task_agents.trace import Tracer, printable, read_spans, render

pytestmark = pytest.mark.anyio


async def test_spans_nest_and_carry_usage_cost_and_stop_reason(harness):
    usage = Usage(input=100, cache_read=1000, output=50)
    subtasks = [{"title": name, "instructions": f"subtask {name}"} for name in "ab"]
    script = {
        "subtask a": [use(("list_files", {"path": "."})), say("a")],
        "subtask b": [use(("list_files", {"path": "."})), say("b")],
        "": [use(("delegate", {"subtasks": subtasks}), usage=usage), say("ok")],
    }
    state = await harness.start(script)
    spans = read_spans(harness.dir / "trace.jsonl")
    by_id = {span["span"]: span for span in spans}

    def ancestry(span):
        path = [span["kind"]]
        while span["parent"]:
            span = by_id[span["parent"]]
            path.append(span["kind"])
        return path

    listings = [span for span in spans if span["name"] == "list_files"]
    assert [ancestry(span) for span in listings] == [["tool", "step", "subagent", "tool", "step", "run"]] * 2
    owners = {by_id[by_id[span["parent"]]["parent"]]["name"] for span in listings}
    assert owners == {"a", "b"}  # concurrent sub-agents do not mix

    call = next(span for span in spans if span["kind"] == "model_call")
    assert (call["prompt_tokens"], call["cache_read"], call["output_tokens"]) == (1100, 1000, 50)
    assert (call["stop"], spans[0]["stop"]) == ("tool_use", state.stop_reason)
    assert all(span["finished"] and span["seconds"] >= 0 for span in spans)


async def test_render_shows_the_tree_and_totals(harness):
    await harness.start([use(("read_file", {"path": "missing", "first_line": 1})), say("ok")])
    text = render(read_spans(harness.dir / "trace.jsonl"))
    assert "    tool read_file" in text and "ERROR no such file: missing" in text
    assert "model calls   2 (0 failed)" in text
    assert "tool calls    1 (1 failed)" in text
    assert "stop reason   done" in text


async def test_a_torn_trace_from_a_crash_is_still_readable(harness):
    await harness.start([use(("list_files", {"path": "."}))], limits=limits(steps=1))
    path = harness.dir / "trace.jsonl"
    path.write_text(path.read_text()[:-20])  # the process died while writing the last line
    assert "[unfinished]" in render(read_spans(path))
    await harness.resume([say("ok")], limits={"steps": 5})
    text = render(read_spans(path))
    assert "processes     2" in text and "stop reason   done" in text


def test_an_exception_is_recorded_and_not_swallowed(tmp_path):
    tracer = Tracer(tmp_path / "trace.jsonl")
    with pytest.raises(ValueError), tracer.span("run", "x"):
        raise ValueError("bad")
    tracer.close()
    assert json.loads((tmp_path / "trace.jsonl").read_text().splitlines()[-1])["error"] == "ValueError: bad"


def test_terminal_escapes_are_not_printed():
    assert printable("a\x1b[2Jb\n") == "a\\x1b[2Jb\\n"
