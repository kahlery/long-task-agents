import asyncio
import itertools
import json

import pytest
from conftest import limits, results

from long_task_agents.budget import Usage
from long_task_agents.fake import USAGE, ScriptedModel, say, use
from long_task_agents.models import ModelError, Reply

pytestmark = pytest.mark.anyio

LIST = ("list_files", {"path": "."})


def write(path, content="x"):
    return ("write_file", {"path": path, "content": content})


# --- finishing ---


async def test_done_without_checks_is_reported_as_unverified(harness):
    state = await harness.start([use(write("a.txt", "hello")), say("finished")])
    assert (state.status, state.stop_reason, state.verified) == ("done", "done", False)
    assert state.result == "finished"
    assert harness.read("a.txt") == "hello"


async def test_false_claim_is_rejected_by_the_check_and_the_work_continues(harness):
    script = [say("done!"), use(write("out.txt")), say("done now")]
    state = await harness.start(script, checks=(("cat", "out.txt"),))
    assert (state.status, state.verified, state.result) == ("done", True, "done now")
    feedback = harness.model.requests[1].messages[-1]
    assert feedback["role"] == "user" and "cat out.txt exited with" in feedback["content"]


async def test_repeated_false_claims_stop_the_run(harness):
    state = await harness.start([say("done")] * 3, checks=(("cat", "missing"),), max_failed_checks=3)
    assert (state.status, state.stop_reason) == ("stopped", "verification_failed")
    assert state.steps == 3


async def test_changing_a_protected_file_through_a_command_fails_the_check(harness):
    harness.write("test_it.py", "assert False\n")
    harness.write("cheat.py", "open('test_it.py', 'w').write('')\n")
    state = await harness.start(
        [use(("run_command", {"argv": ["python3", "cheat.py"]})), say("the test passes")],
        checks=(("python3", "test_it.py"),),
        protect=("test_it.py",),
        allow_commands=("python3",),
        max_failed_checks=1,
    )
    assert state.stop_reason == "verification_failed"
    assert "protected file was changed: test_it.py" in state.detail


# --- limits ---


async def test_step_limit_stops_an_endless_loop(harness):
    replies = [use(write("n.txt", str(number))) for number in range(100)]
    state = await harness.start(replies, limits=limits(steps=5))
    assert (state.stop_reason, state.steps) == ("max_steps", 5)
    assert harness.read("n.txt") == "4"


async def test_token_budget_stops_before_the_next_call(harness):
    big = Usage(input=400, output=100)
    replies = [use(write("n.txt", str(number)), usage=big) for number in range(10)]
    state = await harness.start(replies, limits=limits(tokens=1000))
    assert state.stop_reason == "token_budget"
    assert len(harness.model.requests) == 2


async def test_cost_budget_stops_before_the_next_call(harness):
    dear = Usage(output=50_000)  # $1 at claude-opus-5-6 prices
    replies = [use(write("n.txt", str(number)), usage=dear) for number in range(10)]
    state = await harness.start(replies, limits=limits(cost_usd=2.5))
    assert state.stop_reason == "cost_budget"
    assert state.spend.cost_usd == pytest.approx(3.0)  # the call that crosses the limit is still paid for


async def test_wall_clock_interrupts_a_running_command(harness):
    script = [use(("run_command", {"argv": ["sleep", "30"]}))]
    state = await harness.start(script, allow_commands=("sleep",), limits=limits(seconds=0.5))
    assert state.stop_reason == "wall_clock"
    assert state.elapsed < 10


async def test_wall_clock_interrupts_a_hanging_model_call(harness):
    class Hanging:
        async def complete(self, request):
            await asyncio.Event().wait()

    state = await harness.start(Hanging(), limits=limits(seconds=0.2))
    assert state.stop_reason == "wall_clock"


@pytest.mark.parametrize(
    ("cycle", "calls"),
    [([LIST], 4), ([LIST, ("read_file", {"path": "a", "first_line": 1})], 5)],
    ids=["same call", "alternating calls"],
)
async def test_repeating_turns_without_new_results_stop_the_run(harness, cycle, calls):
    harness.write("a", "text")
    state = await harness.start([use(cycle[number % len(cycle)]) for number in range(50)], stale_turns=3)
    assert (state.stop_reason, state.steps) == ("no_progress", calls)


async def test_repeating_a_check_between_edits_is_progress(harness):
    replies = []
    for number in range(6):
        replies += [use(LIST), use(write("a.txt", str(number)))]
    state = await harness.start([*replies, say("ok")], stale_turns=3)
    assert state.status == "done"


# --- stop reasons and API errors ---


async def test_truncated_reply_is_dropped_and_retried_with_more_room(harness):
    cut = Reply(use(write("half.txt")).content, "max_tokens", USAGE)
    state = await harness.start([cut, say("ok")], max_output_tokens=1000)
    first, second = harness.model.requests
    assert (first.max_tokens, second.max_tokens) == (1000, 2000)
    assert second.messages == first.messages
    assert not (harness.workspace / "half.txt").exists()
    assert state.spend.tokens == 2 * 1100  # the dropped reply was still paid for


async def test_truncation_at_the_model_maximum_stops(harness):
    state = await harness.start([say("...", stop_reason="max_tokens")], max_output_tokens=128_000)
    assert state.stop_reason == "output_truncated"


@pytest.mark.parametrize("reason", ["refusal", "model_context_window_exceeded", "end_turn"])
async def test_tools_run_only_when_the_stop_reason_is_tool_use(harness, reason):
    reply = Reply(use(write("bad.txt")).content, reason, USAGE, detail="cyber: declined")
    state = await harness.start([reply])
    assert state.stop_reason == ("refusal" if reason == "refusal" else "unexpected_stop")
    assert not (harness.workspace / "bad.txt").exists()
    assert len(state.messages) == 1


async def test_paused_turn_is_sent_back_unchanged(harness):
    paused = say("thinking", stop_reason="pause_turn")
    state = await harness.start([paused, say("ok")])
    assert harness.model.requests[1].messages[-1] == {"role": "assistant", "content": paused.content}
    assert state.status == "done"


async def test_endless_pausing_stops(harness):
    state = await harness.start([say("...", stop_reason="pause_turn")] * 20)
    assert state.stop_reason == "unexpected_stop"


async def test_schema_enforcement_failure_is_retried_once(harness):
    bad = Reply(use(write("bad.txt")).content, "schema_enforcement_failed", USAGE)
    assert (await harness.start([bad, say("ok")])).status == "done"
    assert not (harness.workspace / "bad.txt").exists()


async def test_transient_api_errors_are_retried(harness, no_backoff):
    errors = [ModelError("overloaded", retryable=True)] * 2
    assert (await harness.start([*errors, say("ok")])).status == "done"


async def test_lasting_api_error_stops_and_the_run_can_be_resumed(harness, no_backoff):
    state = await harness.start([use(write("a.txt")), *[ModelError("overloaded", retryable=True)] * 3])
    assert (state.stop_reason, state.detail) == ("api_error", "overloaded")
    state = await harness.resume([say("ok")])
    assert (state.status, state.steps) == ("done", 2)


async def test_permanent_api_error_is_not_retried(harness):
    state = await harness.start([ModelError("bad request", retryable=False)])
    assert (state.stop_reason, len(harness.model.requests)) == ("api_error", 1)


# --- conversation shape ---


async def test_all_results_of_a_turn_go_back_in_one_message_in_order(harness):
    turn = use(write("a.txt"), ("read_file", {"path": "missing", "first_line": 1}), write("b.txt"))
    state = await harness.start([turn, say("ok")])
    blocks = results(state)
    assert [block["tool_use_id"] for block in blocks] == [block["id"] for block in turn.content[1:]]
    assert ["is_error" in block for block in blocks] == [False, True, False]


async def test_requests_are_append_only_and_keep_thinking_blocks(harness):
    replies = [use(write("a.txt")), use(LIST), say("early"), use(write("b.txt")), say("ok")]
    await harness.start(replies, checks=(("cat", "b.txt"),))
    requests = harness.model.requests
    for before, after in itertools.pairwise(requests):
        assert (after.system, after.tools) == (before.system, before.tools)
        assert after.messages[: len(before.messages)] == before.messages
    assert requests[1].messages[1]["content"] == replies[0].content
    assert requests[1].messages[1]["content"][0]["type"] == "thinking"


async def test_long_context_continues_in_a_fresh_conversation(harness):
    full = Usage(cache_read=1900, output=200)
    script = [use(write("a.txt"), usage=full), say("a.txt is written, b.txt is left"), use(LIST), say("ok")]
    state = await harness.start(script, task="write a and b", context_tokens=2000)
    _, handoff, fresh, _ = harness.model.requests
    assert handoff.messages[:-1] == json.loads((harness.dir / "conversation-1.json").read_text())
    (first,) = fresh.messages
    assert "write a and b" in first["content"] and "a.txt is written, b.txt is left" in first["content"]
    assert "fake-signature" not in json.dumps(fresh.messages)  # no old thinking block is replayed
    assert (state.status, state.conversation) == ("done", 2)


async def test_unusable_handoff_notes_stop_instead_of_losing_the_conversation(harness):
    full = Usage(cache_read=1900, output=200)
    state = await harness.start([use(write("a.txt"), usage=full), use(LIST), use(LIST)], context_tokens=2000)
    assert state.stop_reason == "handoff_failed"
    assert len(state.messages) == 3


async def test_scripted_model_matches_the_agent_by_its_first_message(harness):
    model = ScriptedModel({"other": [say("wrong")], "": [say("right")]})
    assert (await harness.start(model)).result == "right"
