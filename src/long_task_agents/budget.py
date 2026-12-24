"""Token usage, prices and nested budgets."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

PRICES_AS_OF = "2026-12-10"


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens. Cache rates are multiples of the input price."""

    input: float
    output: float
    cache_read: float = 0.1
    cache_write: float = 1.25  # 5-minute TTL, the only one this project requests


PRICES = {
    "claude-opus-5-6": Price(4, 20, cache_read=0.05),
    "claude-sonnet-5-6": Price(2, 10, cache_read=0.05),
    "claude-haiku-5-5": Price(0.10, 0.50),
    "scripted-fake": Price(0, 0),  # fake.ScriptedModel: no API, no cost
}
# model: (prompt size above which the long-prompt price applies to the whole request, that price)
LONG_PROMPT = {"claude-haiku-5-5": (100_000, Price(0.50, 2.50))}


@dataclass(frozen=True)
class Usage:
    """`input` is the uncached remainder only, as in the API's usage object."""

    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0

    @property
    def prompt(self) -> int:
        return self.input + self.cache_read + self.cache_write


@dataclass(frozen=True)
class Spend:
    tokens: int = 0  # everything processed: prompt (cached or not) plus output
    cost_usd: float = 0.0

    def __add__(self, other: Spend) -> Spend:
        return Spend(self.tokens + other.tokens, self.cost_usd + other.cost_usd)


def spend_for(model: str, usage: Usage) -> Spend:
    price = PRICES[model]
    if model in LONG_PROMPT and usage.prompt > LONG_PROMPT[model][0]:
        price = LONG_PROMPT[model][1]
    prompt = usage.input + usage.cache_read * price.cache_read + usage.cache_write * price.cache_write
    cost = (prompt * price.input + usage.output * price.output) / 1_000_000
    return Spend(usage.prompt + usage.output, cost)


@dataclass(frozen=True)
class Limits:
    steps: int = 50  # model calls of one agent; sub-agents have their own count
    tokens: int = 3_000_000
    cost_usd: float = 5.0
    seconds: float = 3600.0


@dataclass
class Budget:
    """Spending charged to a budget also counts against every ancestor."""

    limits: Limits
    parent: Budget | None = None
    spent: Spend = field(default_factory=Spend)
    elapsed_before: float = 0.0  # active seconds from earlier processes of a resumed run

    def __post_init__(self) -> None:
        self._started = time.monotonic()

    def charge(self, spend: Spend) -> None:
        self.spent += spend
        if self.parent:
            self.parent.charge(spend)

    def elapsed(self) -> float:
        return self.elapsed_before + time.monotonic() - self._started

    def seconds_left(self) -> float:
        own = self.limits.seconds - self.elapsed()
        return min(own, self.parent.seconds_left()) if self.parent else own

    def exceeded(self) -> tuple[str, str] | None:
        """The first limit reached here or in an ancestor, as (reason, detail)."""
        if self.spent.tokens >= self.limits.tokens:
            return "token_budget", f"{self.spent.tokens} of {self.limits.tokens} tokens used"
        if self.spent.cost_usd >= self.limits.cost_usd:
            return "cost_budget", f"${self.spent.cost_usd:.4f} of ${self.limits.cost_usd:.4f} used"
        if self.elapsed() >= self.limits.seconds:
            return "wall_clock", f"{self.limits.seconds:g}s limit reached"
        return self.parent.exceeded() if self.parent else None
