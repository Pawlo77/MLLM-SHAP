"""LLM fill absence policy with stand-in language models.

@see [[src/mllm_shap/masking/llm_fill.py]]
"""

import logging
import sys
from types import ModuleType

import pytest

from mllm_shap import ExplainConfig
from mllm_shap.domain.coalition import CoalitionMask
from mllm_shap.domain.conversation import ConversationSnapshot
from mllm_shap.errors import BackendUnavailableError, ConfigError
from mllm_shap.masking.llm_fill import (
    HfCausalLmFiller,
    KeptWordsFiller,
    LlmFillOptions,
    LlmFillPolicy,
    _fill_model,
    insert_words,
    kept_word_fills,
    number_blanks,
)
from mllm_shap.masking.partitions import TokenPartitioner
from mllm_shap.plugins import PluginContext
from tests.masking.test_infill import FakeFiller


class ScriptedCompleter:
    """Return the scripted replies in order and record each prompt and seed."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, int]] = []

    def complete(self, text: str, seed: int) -> str:
        self.calls.append((text, seed))
        return self.replies.pop(0)


@pytest.mark.parametrize(
    ("completed", "words"),
    [
        ("Who are you?", ["are"]),
        ("  Who   are\nyou?  ", ["are"]),
        ("Who is you?", ["is"]),
        ("Who are you!", None),
        ("Who are two you?", None),
        ("Who you?", None),
        ("Who [BLANK] you?", None),
    ],
)
def test_fills_are_read_only_when_every_kept_word_is_unchanged(
    completed: str, words: list[str] | None
) -> None:
    assert kept_word_fills("Who [BLANK] you?", completed) == words


def test_a_reply_that_changes_a_kept_word_is_retried_then_masked_lm_filled(
    caplog: pytest.LogCaptureFixture,
) -> None:
    good = ScriptedCompleter("Whom were you?", "Who are you?")
    filler = KeptWordsFiller(good, FakeFiller())
    assert filler.fill("Who [BLANK] you?", seed=5) == ["are"]
    assert [seed for _, seed in good.calls] == [5, 6]
    assert filler.fallbacks == 0

    fallback = FakeFiller()
    greedy = ScriptedCompleter("Hi.")
    filler = KeptWordsFiller(greedy, fallback, retry=False)
    with caplog.at_level(logging.WARNING, logger="mllm_shap.masking.llm_fill"):
        assert filler.fill("Who [BLANK] you?") == ["fill0"]
    assert (len(greedy.calls), filler.fallbacks) == (1, 1)
    assert fallback.calls == ["Who <mask> you?"]
    assert "masked-LM fill used (1 so far)" in caplog.text


@pytest.mark.parametrize(
    ("reply", "completed"),
    [
        ("1: are\n2: happy", "Who are you, happy?"),
        ("Fills:\n [2] happy. \n\n1) are,", "Who are you, happy?"),
        ("are\nhappy", "are\nhappy"),
        ("1: are", "1: are"),
        ("1: are\n2: very happy", "1: are\n2: very happy"),
        ("1: a\n2: b\n3: c", "1: a\n2: b\n3: c"),
    ],
)
def test_numbered_words_go_into_the_blanks_only_when_one_per_blank(
    reply: str, completed: str
) -> None:
    assert insert_words("Who [BLANK] you, [BLANK]?", reply) == completed


def test_the_prompt_numbers_the_blanks() -> None:
    assert number_blanks("[BLANK] are you, [BLANK]?") == "[1] are you, [2]?"


def test_the_policy_writes_the_models_words_into_the_blanks(
    sample_snapshot: ConversationSnapshot,
) -> None:
    players = TokenPartitioner().partition(sample_snapshot)
    mask = CoalitionMask.from_sequence((True, False, True, True, False, True))
    completer = ScriptedCompleter("Who were you?", "I seem helpful.")
    policy = LlmFillPolicy(filler=KeptWordsFiller(completer, FakeFiller()))
    rendered = policy.apply(sample_snapshot, players, mask)
    assert [m.text for m in rendered.messages()] == ["Who were you?", "I seem helpful."]
    assert completer.calls == [("Who [BLANK] you?", 0), ("I [BLANK] helpful.", 0)]
    assert policy.name == "llm_fill"


def _context(kind: str, **options: object) -> PluginContext:
    config = ExplainConfig.model_validate({
        "backend": {
            "kind": kind,
            "model_id": "explained/model",
            "options": {"revision": "abc"},
        }
    })
    return PluginContext(config=config, options=options)


def test_the_fill_model_is_the_option_or_the_explained_model() -> None:
    assert LlmFillPolicy(_context("mock")).name == "llm_fill"
    default = ("Qwen/Qwen3-4B-Instruct-2507", None)
    assert _fill_model(LlmFillOptions(), _context("mock")) == default
    options = LlmFillOptions(self=True)
    assert _fill_model(options, _context("transformers")) == ("explained/model", "abc")


def test_a_missing_transformers_install_names_the_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(BackendUnavailableError, match=r"mllm-shap\[infill\]"):
        HfCausalLmFiller("model-that-does-not-exist-locally").complete("[BLANK]", 0)


@pytest.mark.parametrize(
    ("kind", "options", "error"),
    [
        ("transformers", {"model": "m", "self": True}, "drop options"),
        ("transformers", {"revision": "r", "self": True}, "drop options"),
        ("mock", {"self": True}, "needs the transformers backend"),
    ],
)
def test_the_fill_model_must_be_named_once(
    kind: str, options: dict[str, object], error: str
) -> None:
    with pytest.raises(ConfigError, match=error):
        LlmFillPolicy(_context(kind, **options))
