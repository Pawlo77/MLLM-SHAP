"""The image mock answers one token per visible coloured square.

@see [[src/mllm_shap/backends/mock/image.py]]
"""

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("PIL")

from mllm_shap import ExplainConfig, ExplainRunner, PluginGroup
from mllm_shap.backends.mock import MockImageBackend
from mllm_shap.domain.config import GenerationConfig
from mllm_shap.domain.conversation import (
    ConversationSnapshot,
    ImagePart,
    Message,
    TextPart,
    Turn,
)
from mllm_shap.domain.enums import Role
from mllm_shap.plugins import default_registry
from tests.pipeline._doubles import WordCountValue

SQUARES = Path(__file__).parents[2] / "examples" / "colour_squares.png"
"""Six coloured squares, one in each cell of a 3 by 2 grid on 28 px steps."""


def _snapshot(image: ImagePart | None = None) -> ConversationSnapshot:
    content = (TextPart("colours?"), image or ImagePart(SQUARES))
    return ConversationSnapshot.from_turns((
        Turn(messages=(Message(role=Role.USER, content=content),)),
    ))


def test_each_visible_square_adds_one_token() -> None:
    record = asyncio.run(
        MockImageBackend(model_id="stub").generate(_snapshot(), GenerationConfig())
    )
    words = record.text.split()
    assert words[0] == "colours?"
    assert len(words) == 1 + 6
    assert len(set(words[1:])) == 6


@pytest.mark.parametrize("policy", ["pad", "neutral"])
def test_exact_shapley_of_the_six_cells_is_one_per_square(policy: str) -> None:
    registry = default_registry()
    registry.register(PluginGroup.VALUE_FNS, "word_count", WordCountValue)
    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock_image", "model_id": "stub"},
        "explanation": {
            "players": "image_grid",
            "absence_policy": policy,
            "estimator": "exact",
            "value_fn": "word_count",
            "plugin_options": {"image_grid": {"rows": 2, "cols": 3}},
            "archive": {"path": ""},
        },
    })
    output = ExplainRunner(config, registry=registry).explain_sync(_snapshot())
    assert output.result.values == pytest.approx((1.0,) * 6, abs=1e-9)
