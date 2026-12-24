import json

import pytest

from long_task_agents import Config, Limits
from long_task_agents.budget import Budget, Spend, Usage, spend_for
from long_task_agents.config import ConfigError

MILLION = 1_000_000


@pytest.mark.parametrize(
    ("model", "usage", "dollars"),
    [
        ("claude-opus-5-6", Usage(input=MILLION, output=MILLION), 24.0),
        ("claude-opus-5-6", Usage(cache_read=MILLION), 0.20),
        ("claude-opus-5-6", Usage(cache_write=MILLION), 5.0),
        ("claude-sonnet-5-6", Usage(input=MILLION, output=MILLION), 12.0),
        ("claude-sonnet-5-6", Usage(cache_read=MILLION), 0.10),
        ("claude-haiku-5-5", Usage(input=100_000, output=MILLION), 0.51),
        # The long-prompt price depends on the whole prompt, cached part included.
        ("claude-haiku-5-5", Usage(input=1, cache_read=100_000), 0.0050005),
    ],
)
def test_cost(model, usage, dollars):
    assert spend_for(model, usage).cost_usd == pytest.approx(dollars)


def test_all_prompt_tokens_count_towards_the_token_budget():
    assert spend_for("claude-opus-5-6", Usage(1, 2, 3, 4)).tokens == 10


def test_a_child_is_stopped_by_its_parents_limit():
    parent = Budget(Limits(tokens=100))
    first, second = Budget(Limits(tokens=80), parent), Budget(Limits(tokens=80), parent)
    first.charge(Spend(60))
    assert second.exceeded() is None
    second.charge(Spend(50))
    assert second.exceeded() == ("token_budget", "110 of 100 tokens used")


def test_a_child_gets_no_more_time_than_its_parent_has():
    parent = Budget(Limits(seconds=100), elapsed_before=95)
    assert Budget(Limits(seconds=50), parent).seconds_left() <= 5


def test_a_model_without_a_price_is_refused():
    with pytest.raises(ConfigError, match="cannot be enforced"):
        Config(model="unknown-model")


def test_config_survives_the_checkpoint():
    config = Config(checks=(("python3", "t.py"),), protect=("t.py",), limits=Limits(steps=3))
    assert Config.from_dict(json.loads(json.dumps(config.to_dict()))) == config
