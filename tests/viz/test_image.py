"""Heatmaps of image players over their picture.

@see [[src/mllm_shap/viz/image.py]]
@see [[src/mllm_shap/viz/conversation.py]]
"""

from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("PIL")

from mllm_shap import ExplainConfig, ExplainRunner
from mllm_shap.domain.conversation import (
    ConversationSnapshot,
    ImagePart,
    Message,
    TextPart,
    Turn,
)
from mllm_shap.domain.enums import Role
from mllm_shap.domain.players import PlayerSpan
from mllm_shap.viz import plot_conversation, plot_image_players
from mllm_shap.viz.colors import SHAP_BLUE_RGB, SHAP_RED_RGB

SQUARES = Path(__file__).parents[2] / "examples" / "colour_squares.png"
"""Six coloured squares on a 224 by 168 picture."""


def _span(*boxes: tuple[int, int, int, int], label: str) -> PlayerSpan:
    return PlayerSpan(0, 0, 0, "", label=label, region=boxes)


def test_each_box_is_shaded_by_the_sign_of_its_player() -> None:
    spans = [
        _span((0, 0, 112, 168), label="left"),
        _span((112, 0, 224, 84), (112, 84, 224, 168), label="right"),
    ]
    figure = plot_image_players(ImagePart(SQUARES), spans, [0.5, -0.25])
    (axis,) = figure.axes
    boxes = [p for p in axis.patches if p.get_label() == "player"]
    assert len(boxes) == 3
    assert boxes[0].get_facecolor()[:3] == pytest.approx(SHAP_RED_RGB)
    assert boxes[2].get_facecolor()[:3] == pytest.approx(SHAP_BLUE_RGB)
    assert boxes[0].get_facecolor()[3] == pytest.approx(2 * boxes[2].get_facecolor()[3])
    assert {t.get_text() for t in axis.texts} == {"left", "right"}


def test_a_zero_player_leaves_its_pixels_unveiled() -> None:
    spans = [
        _span((0, 0, 112, 168), label="left"),
        _span((112, 0, 224, 168), label="right"),
    ]
    figure = plot_image_players(ImagePart(SQUARES), spans, [1.0, 0.0])
    boxes = [p for p in figure.axes[0].patches if p.get_label() == "player"]
    assert boxes[1].get_facecolor()[3] == 0.0


def test_a_fine_grid_draws_no_cell_labels() -> None:
    spans = [
        _span((x, y, x + 28, y + 28), label=f"r{y}c{x}")
        for y in range(0, 168, 28)
        for x in range(0, 168, 28)
    ]
    figure = plot_image_players(ImagePart(SQUARES), spans, [0.1] * len(spans))
    assert not figure.axes[0].texts


def test_conversation_figure_adds_an_image_strip() -> None:
    content = (TextPart("colours?"), ImagePart(SQUARES))
    snapshot = ConversationSnapshot.from_turns((
        Turn(messages=(Message(role=Role.USER, content=content),)),
    ))
    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock_image", "model_id": "stub"},
        "explanation": {
            "players": "image_grid",
            "absence_policy": "pad",
            "archive": {"path": ""},
        },
    })
    output = ExplainRunner(config).explain_sync(snapshot)
    assert output.player_set is not None
    figure = plot_conversation(output, snapshot, output.player_set)
    titles = [axis.get_title(loc="left") for axis in figure.axes[1:]]
    assert titles == ["user 1 (image)"]
