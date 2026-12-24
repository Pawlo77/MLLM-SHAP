"""Tests for attribution label helpers.

@see [[src/mllm_shap/viz/labels.py]]
"""

import pytest

from mllm_shap.domain.conversation import ConversationSnapshot, Message, Turn
from mllm_shap.domain.enums import Role
from mllm_shap.errors import ConfigError
from mllm_shap.masking.partitions import TokenPartitioner
from mllm_shap.viz.labels import group_labels, token_labels


def _snapshot(text: str) -> ConversationSnapshot:
    turn = Turn(messages=(Message(role=Role.USER, text=text),))
    return ConversationSnapshot.from_turns((turn,))


def test_token_labels_align_with_partition() -> None:
    """Token labels follow the same order as the token partitioner."""
    snapshot = _snapshot("refund within thirty days")
    player_set = TokenPartitioner().partition(snapshot)
    labels = token_labels(snapshot, player_set)
    assert labels == ("refund", "within", "thirty", "days")


def test_token_labels_reject_mismatched_player_set() -> None:
    """Misaligned player ids raise ValueError."""
    snapshot = _snapshot("one two")
    player_set = TokenPartitioner().partition(_snapshot("other text"))
    with pytest.raises(ValueError, match="does not align"):
        token_labels(snapshot, player_set)


def test_token_labels_prefix_the_speaker() -> None:
    snapshot = ConversationSnapshot.from_turns((
        Turn(messages=(Message(role=Role.USER, text="hi there", speaker="bob"),)),
    ))
    player_set = TokenPartitioner().partition(snapshot)
    assert token_labels(snapshot, player_set) == ("bob: hi", "bob: there")


def test_group_labels_number_the_top_level_groups() -> None:
    labels = group_labels(("a", "b", "c", "d"), [[0, [1, 3]], 2])
    assert labels == ("[1] a", "[1] b", "[2] c", "[1] d")
    with pytest.raises(ConfigError, match="exactly once"):
        group_labels(("a", "b"), [[0], [0]])
