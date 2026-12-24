import asyncio
import functools
import inspect
import socket
from pathlib import Path

import pytest

from long_task_agents import Config, Limits, resume_run, start_run
from long_task_agents.fake import ScriptedModel

# A model with real prices, so budget tests work; the replies still come from a script.
MODEL = "claude-opus-5-6"


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    """Cancel a hanging async test, so the traceback shows the await it hangs in. The timeout in
    pyproject.toml is the backstop, but it only sees the event loop waiting."""
    test = pyfuncitem.obj
    if inspect.iscoroutinefunction(test):

        @functools.wraps(test)
        async def limited(**arguments):
            async with asyncio.timeout(30):
                await test(**arguments)

        pyfuncitem.obj = limited


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """No network, no credentials and no home directory, whatever the developer's machine has."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("tests must not open network connections")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def no_backoff(monkeypatch):
    async def instant(_seconds):
        return None

    monkeypatch.setattr("long_task_agents.agent.asyncio.sleep", instant)


class Harness:
    def __init__(self, tmp_path: Path) -> None:
        self.workspace = tmp_path / "workspace"
        self.workspace.mkdir()
        self.runs = tmp_path / "runs"
        self.dir = self.runs / "test"

    async def start(self, model, *, task="do it", approve=None, **config):
        if not hasattr(model, "complete"):
            model = ScriptedModel(model)
        self.model = model
        options = {"approve": approve} if approve else {}
        config = Config(**{"model": MODEL, **config})
        return await start_run(task, self.workspace, config, model, runs=self.runs, run_id="test", **options)

    async def resume(self, model, **options):
        if not hasattr(model, "complete"):
            model = ScriptedModel(model)
        self.model = model
        return await resume_run("test", model, runs=self.runs, **options)

    def write(self, name: str, content: str) -> None:
        path = self.workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def read(self, name: str) -> str:
        return (self.workspace / name).read_text()


@pytest.fixture
def harness(tmp_path):
    return Harness(tmp_path)


def limits(**values) -> Limits:
    return Limits(**values)


def results(state, turn=-1):
    """The tool_result blocks of a turn: -1 is the last one."""
    turns = [
        message["content"]
        for message in state.messages
        if message["role"] == "user"
        and isinstance(message["content"], list)
        and message["content"][0]["type"] == "tool_result"
    ]
    return turns[turn]
