"""Run configuration. It is saved in the checkpoint, so a resumed run keeps it."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .budget import PRICES, Limits

DEFAULT_MODEL = "claude-opus-5-6"
READ_ONLY_COMMANDS = ("ls", "cat", "grep", "wc", "head", "tail", "sort", "diff")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Config:
    model: str = DEFAULT_MODEL
    subagent_model: str | None = None  # None: same as model
    effort: str = "medium"
    max_output_tokens: int = 32_000  # doubled when a reply is cut off, up to the model maximum
    context_tokens: int = 200_000  # start a fresh conversation from a summary above this size

    limits: Limits = field(default_factory=Limits)
    child_limits: Limits = field(
        default_factory=lambda: Limits(steps=25, tokens=1_000_000, cost_usd=1.0, seconds=900)
    )
    max_parallel: int = 4
    max_children: int = 16  # per run

    checks: tuple[tuple[str, ...], ...] = ()  # argv that must exit 0 before a run counts as done
    max_failed_checks: int = 3
    stale_turns: int = 3  # consecutive turns that only repeat earlier calls and results
    protect: tuple[str, ...] = ()  # files the agent must not change, e.g. the tests it is judged by

    allow_commands: tuple[str, ...] = READ_ONLY_COMMANDS  # run without asking
    ask_commands: tuple[str, ...] = ()  # run after approval; anything else is refused
    command_seconds: float = 120.0
    max_tool_output: int = 20_000  # characters returned to the model per call

    def __post_init__(self) -> None:
        for name in (self.model, self.subagent_model):
            if name and name not in PRICES:
                raise ConfigError(f"no price for model {name!r}, so its cost budget cannot be enforced")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Config:
        data = {key: tuple(value) if isinstance(value, list) else value for key, value in data.items()}
        data["checks"] = tuple(tuple(argv) for argv in data["checks"])
        data["limits"] = Limits(**data["limits"])
        data["child_limits"] = Limits(**data["child_limits"])
        return cls(**data)
