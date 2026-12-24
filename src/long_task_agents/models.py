"""The model interface the loop depends on, and its Anthropic implementation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import anthropic
import httpx2

from .budget import Usage

RETRYABLE_TYPES = {"rate_limit_error", "overloaded_error", "api_error", "timeout_error"}


@dataclass(frozen=True)
class Request:
    model: str
    system: str
    tools: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    max_tokens: int
    effort: str


@dataclass(frozen=True)
class Reply:
    """`content` holds Messages API content blocks as plain dicts, sent back unchanged."""

    content: list[dict[str, Any]]
    stop_reason: str
    usage: Usage = field(default_factory=Usage)
    detail: str = ""


class ModelError(Exception):
    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class Model(Protocol):
    async def complete(self, request: Request) -> Reply: ...


class AnthropicModel:
    def __init__(self, client: anthropic.AsyncAnthropic | None = None) -> None:
        self._client = client or anthropic.AsyncAnthropic()

    async def complete(self, request: Request) -> Reply:
        try:
            # Streamed because long outputs can outlast an HTTP timeout. Nothing shows the partial output,
            # so tool inputs keep the API's default buffering and validation (no eager_input_streaming).
            # `thinking` is omitted: it is always on for claude-opus-5-6, and effort controls its depth.
            async with self._client.messages.stream(
                model=request.model,
                max_tokens=request.max_tokens,
                system=[{"type": "text", "text": request.system, "cache_control": {"type": "ephemeral"}}],
                tools=request.tools,
                messages=request.messages,
                cache_control={"type": "ephemeral"},
                output_config={"effort": request.effort},
            ) as stream:
                message = await stream.get_final_message()
        except anthropic.APIStatusError as error:
            # An error event inside a stream carries HTTP status 200, so the error type matters too.
            status = error.status_code
            retryable = error.type in RETRYABLE_TYPES or status in (408, 409, 429) or status >= 500
            raise ModelError(str(error), retryable=retryable) from error
        except (anthropic.APIConnectionError, httpx2.TransportError) as error:
            raise ModelError(f"connection failed: {error}", retryable=True) from error
        except anthropic.AnthropicError as error:
            raise ModelError(str(error), retryable=False) from error
        except TypeError as error:
            if "authentication" not in str(error):
                raise
            raise ModelError(
                "no Anthropic credential found: run `ant auth login` or set ANTHROPIC_API_KEY",
                retryable=False,
            ) from error

        if message.stop_reason is None:
            raise ModelError("the stream ended before the message was complete", retryable=True)
        usage = message.usage
        details = message.stop_details
        return Reply(
            content=[block.to_dict(mode="json") for block in message.content],
            stop_reason=message.stop_reason,
            usage=Usage(
                input=usage.input_tokens,
                output=usage.output_tokens,
                cache_read=usage.cache_read_input_tokens or 0,
                cache_write=usage.cache_creation_input_tokens or 0,
            ),
            detail=f"{details.category}: {details.explanation}" if details else "",
        )
