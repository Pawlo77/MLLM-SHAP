"""Phrase groups from a dependency parse: depth, punctuation, contractions, speech.

A fake parser stands in for spaCy, which CI does not install.

@see [[src/mllm_shap/masking/phrases.py]]
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from mllm_shap import ExplainConfig, ExplainRunner
from mllm_shap.domain.conversation import ConversationSnapshot, Message, Turn
from mllm_shap.domain.enums import Role
from mllm_shap.errors import ConfigError
from mllm_shap.masking.partitions import TokenPartitioner
from mllm_shap.masking.phrases import PhrasePartitioner, load_spacy, phrase_groups
from mllm_shap.plugins import PluginContext, PluginGroup, default_registry

Word = tuple[str, int]
"""A parsed word and the index of its head in the document; the root heads itself."""


@dataclass(eq=False)
class _Token:
    i: int
    idx: int
    text: str
    is_punct: bool
    head: Any = None


class _Doc:
    def __init__(self, text: str, sentences: list[list[Word]]) -> None:
        tokens: list[_Token] = []
        heads: list[int] = []
        self.sents: list[list[_Token]] = []
        position = 0
        for sentence in sentences:
            current = []
            for word, head in sentence:
                position = text.index(word, position)
                token = _Token(len(tokens), position, word, not word[0].isalnum())
                position += len(word)
                tokens.append(token)
                heads.append(head)
                current.append(token)
            self.sents.append(current)
        for token, head in zip(tokens, heads, strict=True):
            token.head = tokens[head]


def _parser(parses: dict[str, list[list[Word]]]) -> Any:
    return lambda text: _Doc(text, parses[text])


CAT = "The cat sat on the mat."
CAT_PARSE = [
    [("The", 1), ("cat", 2), ("sat", 2), ("on", 2), ("the", 5), ("mat", 3), (".", 2)]
]


def _snapshot(*texts: str) -> ConversationSnapshot:
    return ConversationSnapshot.from_turns((
        Turn(messages=tuple(Message(role=Role.USER, text=t) for t in texts)),
    ))


def _groups(snapshot: ConversationSnapshot, parses: dict, depth: int = 1) -> object:
    words = TokenPartitioner().partition(snapshot)
    return phrase_groups(snapshot, words, _parser(parses), depth)


def test_depth_one_cuts_below_the_root() -> None:
    # "The cat" | "sat" | "on the mat."
    assert _groups(_snapshot(CAT), {CAT: CAT_PARSE}) == ((0, 1), 2, (3, 4, 5))


def test_depth_two_cuts_one_level_lower() -> None:
    # "the mat." is the only subtree two levels below "sat".
    assert _groups(_snapshot(CAT), {CAT: CAT_PARSE}, depth=2) == (0, 1, 2, 3, (4, 5))


def test_contractions_and_punctuation_stay_one_player_in_one_phrase() -> None:
    text = "I can't go — now."
    parse = [
        [("I", 3), ("ca", 3), ("n't", 3), ("go", 3), ("—", 3), ("now", 3), (".", 3)]
    ]
    snapshot = _snapshot(text)
    groups = _groups(snapshot, {text: parse})
    assert groups == (0, 1, 2, 3, 4)
    words = TokenPartitioner().partition(snapshot)
    assert [span.text for span in words.spans] == ["I", "can't", "go", "—", "now."]


def test_messages_and_sentences_nest() -> None:
    second = "Dogs bark. Cats sat on mats."
    parses = {
        CAT: CAT_PARSE,
        second: [
            [("Dogs", 1), ("bark", 1), (".", 1)],
            [("Cats", 4), ("sat", 4), ("on", 4), ("mats", 5), (".", 4)],
        ],
    }
    groups = _groups(_snapshot(CAT, second), parses)
    assert groups == (((0, 1), 2, (3, 4, 5)), ((6, 7), (8, 9, (10, 11))))


def test_every_player_sits_in_exactly_one_group() -> None:
    def flatten(node: object) -> list[int]:
        return (
            [node] if isinstance(node, int) else [p for c in node for p in flatten(c)]
        )

    text = "I can't go — now."
    parse = [
        [("I", 3), ("ca", 3), ("n't", 3), ("go", 3), ("—", 3), ("now", 3), (".", 3)]
    ]
    for snapshot, parses in (
        (_snapshot(CAT), {CAT: CAT_PARSE}),
        (_snapshot(text), {text: parse}),
    ):
        words = TokenPartitioner().partition(snapshot)
        groups = phrase_groups(snapshot, words, _parser(parses), 1)
        assert sorted(flatten(groups)) == list(range(words.num_players))


def test_typed_and_spoken_text_get_the_same_groups() -> None:
    pytest.importorskip("librosa")
    pytest.importorskip("soundfile")
    from mllm_shap.alignment.partitions import SgpaSegmentPartitioner
    from mllm_shap.alignment.sgpa import SpectrogramGuidedAligner
    from mllm_shap.domain.conversation import AudioPart, TextPart
    from tests.alignment._fakes import RATE, FakeCtc, speech

    text = "ab — c"
    parse = [[("ab", 0), ("—", 0), ("c", 0)]]
    spoken = ConversationSnapshot.from_turns((
        Turn(
            messages=(
                Message(
                    role=Role.USER, content=(TextPart(text), AudioPart(speech(), RATE))
                ),
            )
        ),
    ))
    sgpa = SgpaSegmentPartitioner(aligner=SpectrogramGuidedAligner(FakeCtc()))
    heard = PhrasePartitioner(parser=_parser({text: parse}), words=sgpa).partition(
        spoken
    )
    typed = PhrasePartitioner(
        parser=_parser({text: parse}), words=TokenPartitioner()
    ).partition(_snapshot(text))
    # SGPA cannot spell the dash, so it is no spoken player; the rest group alike.
    assert [s.text for s in heard.spans] == ["ab", "c"]
    assert heard.groups == (0, 1)
    assert typed.groups == (0, 1, 2)


def test_partition_keeps_the_word_players() -> None:
    snapshot = _snapshot(CAT)
    players = PhrasePartitioner(
        parser=_parser({CAT: CAT_PARSE}), words=TokenPartitioner()
    ).partition(snapshot)
    words = TokenPartitioner().partition(snapshot)
    assert players.player_ids == words.player_ids
    assert players.spans == words.spans
    assert players.groups == ((0, 1), 2, (3, 4, 5))


def test_missing_spacy_raises_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "spacy", None)
    with pytest.raises(ImportError, match="syntax extra"):
        load_spacy("en_core_web_sm")


def _config(tmp_path: Path, **explanation: object) -> ExplainConfig:
    return ExplainConfig.model_validate({
        "backend": {"kind": "mock", "model_id": "mock"},
        "generation": {"max_new_tokens": 4},
        "explanation": {
            "estimand": "owen",
            "estimator": "exact",
            "budget": {"fraction": 1.0},
            "players": "phrases",
            "absence_policy": "pad",
            "archive": {"path": str(tmp_path / "{run_id}")},
            **explanation,
        },
    })


def test_owen_run_takes_the_phrase_grouping_and_reanalyzes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "mllm_shap.masking.phrases.load_spacy", lambda model: _parser({CAT: CAT_PARSE})
    )
    runner = ExplainRunner(_config(tmp_path))
    first = runner.explain_sync(_snapshot(CAT))
    config = first.manifest.config
    assert config is not None
    assert config.explanation.groups == [[0, 1], 2, [3, 4, 5]]
    again = runner.reanalyze(tmp_path / first.run_id)
    assert again.result.values == pytest.approx(first.result.values, abs=1e-12)


def test_owen_without_any_grouping_raises(tmp_path: Path) -> None:
    config = _config(tmp_path, players="tokens")
    with pytest.raises(ConfigError, match="partition that groups"):
        ExplainRunner(config).explain_sync(_snapshot(CAT))


def test_word_options_go_to_the_word_partition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mllm_shap.masking.phrases.load_spacy", lambda model: _parser({CAT: CAT_PARSE})
    )
    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock", "model_id": "mock"},
        "explanation": {
            "players": "phrases",
            "plugin_options": {"phrases": {"words_options": {"roles": ["assistant"]}}},
        },
    })
    registry = default_registry()
    partitioner = registry.resolve(
        PluginGroup.PARTITIONS,
        "phrases",
        PluginContext(config=config, registry=registry),
    )
    assert isinstance(partitioner, PhrasePartitioner)
    with pytest.raises(ValueError, match="at least one explainable token"):
        partitioner.partition(_snapshot(CAT))
