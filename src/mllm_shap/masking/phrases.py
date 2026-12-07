"""Phrase groups over word players, from a dependency parse.

The players are the words of another partition (``tokens`` or ``sgpa_segments``);
:attr:`~mllm_shap.domain.players.PlayerSet.groups` nests them by message, sentence
and phrase. A phrase is a dependency subtree cut at ``depth`` below the sentence
root; words above the cut stand alone. A player joins the phrase of the first
parsed word its text covers, so the same text typed or spoken gets the same groups.

@domain masking
@see [[knowledge/architecture/masking]]
@tested-by [[tests/masking/test_phrases.py]]
"""

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from pydantic import Field

from ..domain.conversation import ConversationSnapshot
from ..domain.players import GroupTree, PlayerSet
from ..protocols.partition import PlayerPartitioner
from ..protocols.plugin import PluginOptions

if TYPE_CHECKING:
    from ..plugins.context import PluginContext

_PARTITIONS = "mllm_shap.partitions"
"""Plugin group of partitions; ``PluginGroup`` would import the registry here."""

Parser = Callable[[str], Any]
"""Text to a spaCy ``Doc``: ``sents`` of tokens with ``i``, ``idx``, ``text``,
``head`` and ``is_punct``."""


class PhraseOptions(PluginOptions):
    """Options of the ``phrases`` partition."""

    words: Literal["tokens", "sgpa_segments"] = "tokens"
    """Partition whose players are the words."""

    words_options: dict[str, object] = Field(default_factory=dict)
    """Options of the ``words`` partition."""

    model: str = "en_core_web_sm"
    """Installed spaCy pipeline with a dependency parser."""

    depth: int = Field(default=1, ge=1)
    """Dependency depth at which subtrees become phrases; 1 cuts below the root."""


def load_spacy(model: str) -> Parser:
    """Return the spaCy pipeline ``model``.

    Raises:
        ImportError: If spaCy or the pipeline is not installed.
    """
    try:
        import spacy
    except ImportError as error:
        msg = "partition 'phrases' needs the syntax extra (mllm-shap[syntax])"
        raise ImportError(msg) from error
    try:
        return cast("Parser", spacy.load(model))
    except OSError as error:
        msg = f"spaCy pipeline {model!r} is missing: python -m spacy download {model}"
        raise ImportError(msg) from error


def phrase_groups(
    snapshot: ConversationSnapshot, words: PlayerSet, parser: Parser, depth: int
) -> GroupTree:
    """Nest the word players by message, sentence and phrase.

    A group with one member is replaced by that member.
    """
    messages = snapshot.messages()
    docs: dict[int, list[list[Any]]] = {}
    nested: dict[int, dict[int, dict[int, list[int]]]] = {}
    for index, span in enumerate(words.spans):
        if span.message_index not in docs:
            text = messages[span.message_index].text
            docs[span.message_index] = [list(s) for s in parser(text).sents]
        sentence, token = _first_token(docs[span.message_index], span.start, span.end)
        phrases = nested.setdefault(span.message_index, {}).setdefault(sentence, {})
        phrases.setdefault(_cut(token, depth), []).append(index)
    return _collapse([
        [list(phrases.values()) for phrases in sentences.values()]
        for sentences in nested.values()
    ])


def _first_token(sentences: list[list[Any]], start: int, end: int) -> tuple[int, Any]:
    """Return the sentence and first word inside ``[start, end)``, punctuation last."""
    inside = [
        (number, token)
        for number, sentence in enumerate(sentences)
        for token in sentence
        if token.idx < end and token.idx + len(token.text) > start
    ]
    return next((pair for pair in inside if not pair[1].is_punct), inside[0])


def _cut(token: Any, depth: int) -> int:
    """Return the index of ``token``'s ancestor at ``depth``, or its own above it."""
    chain = [token]
    while chain[-1].head.i != chain[-1].i:
        chain.append(chain[-1].head)
    # chain runs from the token up to the root, which has depth 0.
    return int(chain[max(0, len(chain) - 1 - depth)].i)


def _collapse(node: list[Any]) -> GroupTree:
    children = [_collapse(c) if isinstance(c, list) else c for c in node]
    return children[0] if len(children) == 1 else tuple(children)


class PhrasePartitioner:
    """Group word players into phrases, sentences and messages."""

    options_model: ClassVar[type[PluginOptions]] = PhraseOptions
    """Options accepted from ``explanation.plugin_options``."""

    def __init__(
        self,
        context: "PluginContext | None" = None,
        parser: Parser | None = None,
        words: PlayerPartitioner | None = None,
    ) -> None:
        """Read the options; ``parser`` and ``words`` stand in for spaCy and words."""
        self._options = PhraseOptions.model_validate(context.options if context else {})
        self._context = context
        self._parser = parser
        self._words = words

    @property
    def name(self) -> str:
        """Return the registered partition identifier."""
        return "phrases"

    def partition(self, snapshot: ConversationSnapshot) -> PlayerSet:
        """Return the word players with their phrase grouping.

        Raises:
            ImportError: If spaCy or its pipeline is not installed.
        """
        players = self._word_partitioner().partition(snapshot)
        if self._parser is None:
            self._parser = load_spacy(self._options.model)
        tree = phrase_groups(snapshot, players, self._parser, self._options.depth)
        return PlayerSet(
            player_ids=players.player_ids,
            spans=players.spans,
            hidden_text=players.hidden_text,
            groups=tree,
        )

    def _word_partitioner(self) -> PlayerPartitioner:
        if self._words is None:
            if self._context is None:
                msg = "partition 'phrases' needs a plugin context or a word partition"
                raise ValueError(msg)
            # Built through the registry, with the word partition's own options.
            name = self._options.words
            config = self._context.config
            explanation = config.explanation.model_copy(
                update={"plugin_options": {name: self._options.words_options}}
            )
            context = dataclasses.replace(
                self._context,
                config=config.model_copy(update={"explanation": explanation}),
            )
            words = self._context.registry.resolve(_PARTITIONS, name, context)
            self._words = cast("PlayerPartitioner", words)
        return self._words
