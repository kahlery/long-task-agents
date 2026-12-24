import asyncio
import json

import pytest
from conftest import limits, results

from long_task_agents.budget import Usage
from long_task_agents.fake import ScriptedModel, say, use
from long_task_agents.models import ModelError

pytestmark = pytest.mark.anyio


def delegate(*names):
    subtasks = [{"title": name, "instructions": f"subtask {name}"} for name in names]
    return use(("delegate", {"subtasks": subtasks}))


def reports(state):
    (result,) = results(state)
    return {report["title"]: report for report in json.loads(result["content"])}


async def test_children_have_their_own_context_and_report_in_one_message(harness):
    script = {
        "subtask a": [use(("write_file", {"path": "a.txt", "content": "a"})), say("report a")],
        "subtask b": [say("report b")],
        "": [delegate("a", "b"), say("ok")],
    }
    state = await harness.start(script, task="the parent's private task", subagent_model="claude-haiku-5-5")
    assert {name: report["report"] for name, report in reports(state).items()} == {
        "a": "report a",
        "b": "report b",
    }
    children = [r for r in harness.model.requests if r.messages[0]["content"].startswith("subtask")]
    assert "private task" not in json.dumps([request.messages for request in children])
    assert {request.model for request in children} == {"claude-haiku-5-5"}
    assert harness.model.requests[0].model == "claude-opus-5-6"


async def test_children_cannot_delegate(harness):
    script = {"subtask a": [delegate("b"), say("gave up")], "": [delegate("a"), say("ok")]}
    await harness.start(script)
    child = [r for r in harness.model.requests if r.messages[0]["content"] == "subtask a"]
    assert "delegate" not in [tool["name"] for tool in child[0].tools]
    answer = child[1].messages[-1]["content"][0]
    assert answer["is_error"] and "unknown tool: delegate" in answer["content"]


async def test_concurrency_is_limited_but_used(harness):
    running = peak = 0

    class Counting(ScriptedModel):
        async def complete(self, request):
            nonlocal running, peak
            child = request.messages[0]["content"].startswith("subtask")
            running += child
            peak = max(peak, running)
            await asyncio.sleep(0.01)
            running -= child
            return await super().complete(request)

    names = "abcdef"
    script = {**{f"subtask {name}": [say(name)] for name in names}, "": [delegate(*names), say("ok")]}
    state = await harness.start(Counting(script), max_parallel=2)
    assert peak == 2
    assert list(reports(state)) == list(names)


async def test_a_failing_child_does_not_affect_its_siblings(harness):
    script = {
        "subtask api": [ModelError("bad request", retryable=False)],
        "subtask bug": [ValueError("unexpected")],
        "subtask good": [use(("write_file", {"path": "good.txt", "content": "x"})), say("fine")],
        "": [delegate("api", "bug", "good"), say("ok")],
    }
    state = await harness.start(script)
    found = reports(state)
    assert {name: report["status"] for name, report in found.items()} == {
        "api": "failed",
        "bug": "failed",
        "good": "done",
    }
    assert found["api"]["reason"] == "api_error: bad request"
    assert "is_error" not in results(state)[0]
    assert harness.read("good.txt") == "x"


async def test_an_error_is_reported_when_every_child_fails(harness):
    script = {"subtask a": [ModelError("no", retryable=False)], "": [delegate("a"), say("ok")]}
    assert results(await harness.start(script))[0]["is_error"]


async def test_child_spending_counts_against_the_parent(harness):
    dear = Usage(output=50_000)  # $1
    script = {
        "subtask a": [say("a", usage=dear)],
        "subtask b": [say("b", usage=dear)],
        "": [delegate("a", "b"), say("never sent")],
    }
    state = await harness.start(script, limits=limits(cost_usd=2.0))
    assert state.stop_reason == "cost_budget"


async def test_a_child_stops_at_its_own_budget(harness):
    writes = [use(("write_file", {"path": "n", "content": str(number)})) for number in range(9)]
    script = {"subtask a": writes, "subtask b": [say("b")], "": [delegate("a", "b"), say("ok")]}
    state = await harness.start(script, child_limits=limits(steps=2))
    assert reports(state)["a"]["reason"].startswith("max_steps")
    assert reports(state)["b"]["status"] == "done"
    assert state.status == "done"


async def test_the_number_of_children_is_limited(harness):
    state = await harness.start([delegate("a", "b", "c"), say("ok")], max_children=2)
    assert "at most 2 sub-agents" in results(state)[0]["content"]


async def test_resume_runs_only_unfinished_children(harness):
    class Crash(BaseException):
        pass

    dear = Usage(output=50_000)  # $1
    turn = delegate("first", "second")
    write = use(("write_file", {"path": "second.txt", "content": "x"}), usage=dear)
    script = {"subtask first": [say("first", usage=dear)], "subtask second": [write, Crash()], "": [turn]}
    with pytest.raises(Crash):
        await harness.start(script, max_parallel=1, child_limits=limits(cost_usd=5.0))

    state = await harness.resume({"subtask second": [say("second")], "": [say("ok")]})
    assert {name: report["report"] for name, report in reports(state).items()} == {
        "first": "first",
        "second": "second",
    }
    assert [r.messages[0]["content"] for r in harness.model.requests] == ["subtask second", "do it"]


async def test_child_spending_before_a_crash_still_counts_after_resume(harness):
    class Crash(BaseException):
        pass

    dear = Usage(output=50_000)  # $1
    script = {"subtask a": [say("a", usage=dear)], "subtask b": [Crash()], "": [delegate("a", "b")]}
    with pytest.raises(Crash):
        await harness.start(script, max_parallel=1, limits=limits(cost_usd=1.5))
    state = await harness.resume({"": []}, limits={"cost_usd": 1.0})
    assert reports(state)["b"]["reason"].startswith("cost_budget")
    assert state.stop_reason == "cost_budget"
