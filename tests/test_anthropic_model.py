"""The real SDK against an in-memory HTTP transport: checks the request we send and how we read the stream."""

import json

import anthropic
import httpx2
import pytest

from long_task_agents.budget import Usage
from long_task_agents.models import AnthropicModel, ModelError, Request

pytestmark = pytest.mark.anyio

REQUEST = Request(
    model="claude-opus-5-6",
    system="system prompt",
    tools=[{"name": "t", "description": "d", "strict": True, "input_schema": {"type": "object"}}],
    messages=[{"role": "user", "content": "hi"}],
    max_tokens=32_000,
    effort="medium",
)


def sse(*events):
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)


START = {
    "type": "message_start",
    "message": {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-6",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 10,
            "cache_read_input_tokens": 200,
            "cache_creation_input_tokens": 30,
            "output_tokens": 1,
        },
    },
}


def block(index, start, *deltas):
    return [
        {"type": "content_block_start", "index": index, "content_block": start},
        *({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas),
        {"type": "content_block_stop", "index": index},
    ]


def end(stop_reason, **delta):
    return [
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None, **delta},
            "usage": {"output_tokens": 42},
        },
        {"type": "message_stop"},
    ]


def model(respond, **options):
    client = anthropic.AsyncAnthropic(
        **{"api_key": "test", "max_retries": 0, **options},
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(respond)),
    )
    return AnthropicModel(client)


def stream(*events):
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=sse(*events))


async def test_request_shape_and_lossless_content(harness):
    sent = []

    def respond(request):
        sent.append(json.loads(request.content))
        return stream(
            START,
            *block(
                0,
                {"type": "thinking", "thinking": "", "signature": ""},
                {"type": "signature_delta", "signature": "sig=="},
            ),
            *block(1, {"type": "text", "text": ""}, {"type": "text_delta", "text": "Looking."}),
            *block(
                2,
                {"type": "tool_use", "id": "toolu_1", "name": "t", "input": {}},
                {"type": "input_json_delta", "partial_json": '{"path": '},
                {"type": "input_json_delta", "partial_json": '"a.txt"}'},
            ),
            *end("tool_use"),
        )

    adapter = model(respond)
    reply = await adapter.complete(REQUEST)
    assert reply.stop_reason == "tool_use"
    assert reply.usage == Usage(input=10, output=42, cache_read=200, cache_write=30)
    # Exactly the fields the API sent, the empty thinking block with its signature included.
    assert reply.content == [
        {"type": "thinking", "thinking": "", "signature": "sig=="},
        {"type": "text", "text": "Looking."},
        {"type": "tool_use", "id": "toolu_1", "name": "t", "input": {"path": "a.txt"}},
    ]

    body = sent[0]
    assert (body["model"], body["max_tokens"], body["stream"]) == ("claude-opus-5-6", 32_000, True)
    assert body["output_config"] == {"effort": "medium"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["tools"] == REQUEST.tools
    # Rejected by this model.
    assert not {"thinking", "tool_choice", "temperature", "top_p", "top_k"} & body.keys()

    history = [*REQUEST.messages, {"role": "assistant", "content": reply.content}]
    await adapter.complete(Request(**{**REQUEST.__dict__, "messages": history}))
    assert sent[1]["messages"] == history


async def test_refusal_carries_its_details():
    details = {"type": "refusal", "category": "cyber", "explanation": "not allowed"}
    reply = await model(lambda _: stream(START, *end("refusal", stop_details=details))).complete(REQUEST)
    assert (reply.stop_reason, reply.detail) == ("refusal", "cyber: not allowed")


@pytest.mark.parametrize(
    ("status", "kind", "retryable"),
    [
        (400, "invalid_request_error", False),
        (401, "authentication_error", False),
        (429, "rate_limit_error", True),
        (529, "overloaded_error", True),
    ],
)
async def test_http_errors(status, kind, retryable):
    error = {"type": "error", "error": {"type": kind, "message": "no"}}
    with pytest.raises(ModelError) as caught:
        await model(lambda _: httpx2.Response(status, json=error)).complete(REQUEST)
    assert caught.value.retryable is retryable


async def test_an_error_event_inside_a_stream_is_retryable():
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    with pytest.raises(ModelError) as caught:
        await model(lambda _: stream(START, error)).complete(REQUEST)
    assert caught.value.retryable


async def test_a_dropped_connection_is_retryable():
    def respond(_):
        raise httpx2.ConnectError("refused")

    with pytest.raises(ModelError) as caught:
        await model(respond).complete(REQUEST)
    assert caught.value.retryable


async def test_a_stream_that_ends_early_is_not_taken_as_a_reply():
    partial = block(0, {"type": "text", "text": ""}, {"type": "text_delta", "text": "half"})
    with pytest.raises(ModelError) as caught:
        await model(lambda _: stream(START, *partial)).complete(REQUEST)
    assert caught.value.retryable


async def test_missing_credentials_give_a_useful_message():
    with pytest.raises(ModelError, match="ant auth login"):
        await model(lambda _: stream(START), api_key=None).complete(REQUEST)
