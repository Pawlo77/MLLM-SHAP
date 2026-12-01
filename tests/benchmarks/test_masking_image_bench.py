"""Performance benchmark for rendering image players.

@see [[src/mllm_shap/masking/image.py]]
"""

import numpy as np
import pytest
from pytest_benchmark.fixture import BenchmarkFixture

pytest.importorskip("PIL")

from mllm_shap.domain.coalition import CoalitionMask
from mllm_shap.domain.conversation import (
    ConversationSnapshot,
    ImagePart,
    Message,
    TextPart,
    Turn,
)
from mllm_shap.domain.enums import Role
from mllm_shap.domain.players import PlayerSet, PlayerSpan
from mllm_shap.masking.image import encode_png
from mllm_shap.masking.policies import PadPolicy

SIDE, CELLS = 224, 4
"""A 224 px square image cut into a 4 by 4 grid of players."""


@pytest.mark.bench
def test_render_half_of_a_four_by_four_grid(benchmark: BenchmarkFixture) -> None:
    """Paint the absent half of 16 grid players with the mean fill."""
    pixels = np.random.default_rng(0).integers(0, 256, (SIDE, SIDE, 3), dtype=np.uint8)
    message = Message(
        role=Role.USER, content=(TextPart("what is it?"), ImagePart(encode_png(pixels)))
    )
    snapshot = ConversationSnapshot.from_turns((Turn(messages=(message,)),))
    step = SIDE // CELLS
    spans = tuple(
        PlayerSpan(
            message_index=0,
            start=0,
            end=0,
            text="",
            region=((col * step, row * step, (col + 1) * step, (row + 1) * step),),
        )
        for row in range(CELLS)
        for col in range(CELLS)
    )
    players = PlayerSet(player_ids=tuple(map(str, range(len(spans)))), spans=spans)
    mask = CoalitionMask.from_sequence(tuple(i % 2 == 0 for i in range(len(spans))))
    policy = PadPolicy(image_fill="mean")

    rendered = benchmark(lambda: policy.apply(snapshot, players, mask))

    assert rendered.messages()[0].content[1] != message.content[1]
