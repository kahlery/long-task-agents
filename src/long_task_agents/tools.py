"""Tools and their guardrails. This limits mistakes; it is not an OS sandbox."""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import jsonschema

from .config import Config

MAX_WRITE = 1_000_000
MAX_LISTED = 500
MAX_COMMAND_BYTES = 10_000_000
SKIPPED_DIRS = {".git", ".venv", "node_modules", "__pycache__"}


class ToolError(Exception):
    """An expected failure. The message goes back to the model as an is_error result."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    properties: dict[str, Any]
    handler: Callable[..., Awaitable[str]]
    # True if running the call again after a crash ends in the same state as running it once.
    replay_safe: bool = False
    # Returns why a call needs approval, or None.
    risk: Callable[[dict[str, Any]], str | None] = lambda _: None

    def definition(self) -> dict[str, Any]:
        schema = {
            "type": "object",
            "properties": self.properties,
            "required": list(self.properties),
            "additionalProperties": False,
        }
        return {"name": self.name, "description": self.description, "strict": True, "input_schema": schema}

    def validate(self, arguments: Any) -> None:
        validator = jsonschema.Draft202012Validator(self.definition()["input_schema"])
        if error := jsonschema.exceptions.best_match(validator.iter_errors(arguments)):
            raise ToolError(f"invalid input at {error.json_path}: {error.message[:500]}")


@asynccontextmanager
async def _output_pipe() -> AsyncIterator[tuple[asyncio.StreamReader, IO[bytes]]]:
    """A pipe for command output that we can close at any time.

    With asyncio's own PIPE, process.wait() on many Python versions also waits for the end of the output. That
    never comes if we stop reading early, or while a detached descendant keeps the pipe open.
    """
    output_end, command_end = os.pipe()
    reader = asyncio.StreamReader()
    transport, _ = await asyncio.get_running_loop().connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(output_end, "rb", buffering=0)
    )
    with os.fdopen(command_end, "wb", buffering=0) as file:
        try:
            yield reader, file
        finally:
            transport.close()


class Workspace:
    def __init__(self, root: Path, config: Config) -> None:
        self.root = root.resolve()
        self.config = config
        self.protected = [self.resolve(path) for path in config.protect]

    def resolve(self, path: str) -> Path:
        """Resolve .. and symlinks first, then require the result to be inside the workspace."""
        try:
            full = (self.root / path).resolve()
        except (OSError, ValueError, RuntimeError) as error:
            raise ToolError(f"bad path: {error}") from None
        if not full.is_relative_to(self.root):
            raise ToolError(f"path is outside the workspace: {path}")
        return full

    def _file(self, path: str) -> Path:
        full = self.resolve(path)
        if not full.is_file():
            raise ToolError(f"no such file: {path}")
        return full

    def _writable(self, path: str) -> Path:
        full = self.resolve(path)
        for protected in self.protected:
            if full == protected or (full.exists() and protected.exists() and full.samefile(protected)):
                raise ToolError(f"file is protected: {path}")
        return full

    # --- file tools ---

    async def list_files(self, path: str) -> str:
        found: list[str] = []
        for folder, directories, files in os.walk(self.resolve(path)):
            directories[:] = sorted(set(directories) - SKIPPED_DIRS)
            for name in sorted(files):
                if len(found) == MAX_LISTED:
                    return "\n".join([*found, f"(stopped after {MAX_LISTED} files)"])
                found.append(str((Path(folder) / name).relative_to(self.root)))
        return "\n".join(found) or "(no files)"

    async def read_file(self, path: str, first_line: int) -> str:
        with self._file(path).open(encoding="utf-8", errors="replace") as file:
            for _ in range(first_line - 1):
                if not file.readline():
                    raise ToolError(f"{path} has fewer than {first_line} lines")
            text = file.read(self.config.max_tool_output + 1)
        if len(text) > self.config.max_tool_output:
            text = text[: self.config.max_tool_output]
            text += f"\n(cut; continue from line {first_line + text.count(chr(10))})"
        return text

    async def write_file(self, path: str, content: str) -> str:
        full = self._writable(path)
        if len(content) > MAX_WRITE:
            raise ToolError(f"content is longer than {MAX_WRITE} characters")
        if full.exists() and not full.is_file():
            raise ToolError(f"not a file: {path}")
        full.parent.mkdir(parents=True, exist_ok=True)
        self._replace(full, content)
        return f"wrote {len(content)} characters to {path}"

    async def edit_file(self, path: str, old: str, new: str) -> str:
        full = self._writable(path)
        text = self._file(path).read_bytes().decode("utf-8")
        if not old or text.count(old) != 1:
            raise ToolError(f"`old` must occur exactly once in {path}; found {text.count(old) if old else 0}")
        self._replace(full, text.replace(old, new))
        return f"edited {path}"

    async def delete_file(self, path: str) -> str:
        if (self.root / path).is_symlink():
            raise ToolError("refusing to delete through a symlink")
        self._writable(path)
        self._file(path).unlink()
        return f"deleted {path}"

    @staticmethod
    def _replace(full: Path, content: str) -> None:
        temporary = full.with_name(f".{full.name}.lta-tmp")
        temporary.write_bytes(content.encode("utf-8"))
        if full.exists():
            shutil.copymode(full, temporary)
        os.replace(temporary, full)

    # --- commands ---

    async def run_command(self, argv: list[str]) -> str:
        config = self.config
        if not argv or argv[0] not in (*config.allow_commands, *config.ask_commands):
            allowed = ", ".join((*config.allow_commands, *config.ask_commands))
            raise ToolError(f"command not allowed; argv[0] must be one of: {allowed}")
        for argument in argv[1:]:
            self._check_argument(argument)
        code, output = await self.execute(argv)
        if code != 0:
            raise ToolError(f"exit code {code}\n{output}")
        return output

    def _check_argument(self, argument: str) -> None:
        """Best effort: refuse arguments that name a path outside the workspace. A program can still
        build such a path itself, which is why interpreters are not on the default allowlist."""
        candidates = [argument, argument.partition("=")[2]]
        if argument.startswith("-"):
            candidates.append(argument[2:])  # -f/etc/passwd
        for candidate in candidates:
            self.resolve(candidate)

    def find_program(self, name: str) -> tuple[str | None, str]:
        """Look up a program on PATH, ignoring entries the agent could write to."""
        entries = [
            entry
            for entry in os.environ.get("PATH", os.defpath).split(os.pathsep)
            if os.path.isabs(entry) and not Path(entry).resolve().is_relative_to(self.root)
        ]
        path = os.pathsep.join(entries)
        return (None if "/" in name else shutil.which(name, path=path)), path

    async def execute(self, argv: Sequence[str]) -> tuple[int, str]:
        """Run argv without a shell. The environment is minimal, so credentials are not inherited."""
        program, path = self.find_program(argv[0])
        if not program:
            raise ToolError(f"program not found: {argv[0]}")
        async with _output_pipe() as (reader, command_end):
            process = await asyncio.create_subprocess_exec(
                program,
                *argv[1:],
                cwd=self.root,
                env={
                    "PATH": path,
                    "HOME": str(self.root),
                    "LANG": "C.UTF-8",
                    # Python trusts a .pyc by source size and mtime in seconds, so a quick edit could be
                    # checked against stale bytecode.
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
                stdin=asyncio.subprocess.DEVNULL,
                stdout=command_end,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,  # own process group, so descendants can be killed too
            )
            command_end.close()  # only the command holds it now, so the output ends when the command does
            output = bytearray()
            try:
                async with asyncio.timeout(self.config.command_seconds):
                    while chunk := await reader.read(65536):
                        output += chunk
                        if len(output) > MAX_COMMAND_BYTES:
                            raise ToolError(f"command killed: more than {MAX_COMMAND_BYTES} bytes of output")
                    code = await process.wait()
            except TimeoutError:
                text = self.clip(output.decode("utf-8", errors="replace"))
                raise ToolError(f"command killed after {self.config.command_seconds:g}s\n{text}") from None
            finally:
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
        return code, self.clip(output.decode("utf-8", errors="replace"))

    def clip(self, text: str) -> str:
        limit = self.config.max_tool_output
        if len(text) <= limit:
            return text
        half = limit // 2
        return f"{text[:half]}\n(... {len(text) - 2 * half} characters cut ...)\n{text[-half:]}"

    # --- definitions ---

    def _command_risk(self, arguments: dict[str, Any]) -> str | None:
        name = arguments["argv"][0] if arguments["argv"] else ""
        return f"runs {name}" if name in self.config.ask_commands else None

    def tools(self) -> list[Tool]:
        path = {"type": "string", "description": "Path relative to the workspace root"}
        text = {"type": "string"}
        commands = ", ".join((*self.config.allow_commands, *self.config.ask_commands))
        return [
            Tool(
                "list_files",
                "List files under a directory, recursively. Use '.' for the whole workspace.",
                {"path": path},
                self.list_files,
                replay_safe=True,
            ),
            Tool(
                "read_file",
                "Read a text file from first_line (1 for the start). Long files are cut; the result says "
                "where to continue.",
                {"path": path, "first_line": {"type": "integer"}},
                self.read_file,
                replay_safe=True,
            ),
            Tool(
                "write_file",
                "Create a file or replace its whole content. Use edit_file for small changes.",
                {"path": path, "content": text},
                self.write_file,
                replay_safe=True,
            ),
            Tool(
                "edit_file",
                "Replace one exact occurrence of `old` with `new` in a file. Fails if `old` is missing or "
                "occurs more than once.",
                {"path": path, "old": text, "new": text},
                self.edit_file,
            ),
            Tool(
                "delete_file",
                "Delete one file. Needs approval, so only call it when the task requires a deletion.",
                {"path": path},
                self.delete_file,
                risk=lambda arguments: f"deletes {arguments['path']}",
            ),
            Tool(
                "run_command",
                "Run a program in the workspace root. There is no shell: pass one argument per item, without "
                f"pipes, globs or redirection. Allowed programs: {commands}.",
                {"argv": {"type": "array", "items": text}},
                self.run_command,
                risk=self._command_risk,
            ),
        ]
