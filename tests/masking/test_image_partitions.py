"""Image players from grid cells and from object boxes.

@see [[src/mllm_shap/masking/partitions.py]]
"""

import numpy as np
import pytest

pytest.importorskip("PIL")

from mllm_shap import ExplainConfig
from mllm_shap.domain.conversation import (
    ConversationSnapshot,
    ImagePart,
    Message,
    TextPart,
    Turn,
)
from mllm_shap.domain.enums import Role
from mllm_shap.domain.players import PlayerSet
from mllm_shap.masking.image import encode_png
from mllm_shap.masking.partitions import ImageBoxPartitioner, ImageGridPartitioner
from mllm_shap.plugins.context import PluginContext


def _snapshot(width: int, height: int, images: int = 1) -> ConversationSnapshot:
    picture = ImagePart(encode_png(np.zeros((height, width, 3), dtype=np.uint8)))
    content = (TextPart("Is there a dog?"), *(picture,) * images)
    message = Message(role=Role.USER, content=content)
    return ConversationSnapshot.from_turns((Turn(messages=(message,)),))


def _context(players: str, **options: object) -> PluginContext:
    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock", "model_id": "stub"},
        "explanation": {"players": players},
    })
    return PluginContext(config=config, options=options)


def _coverage(players: PlayerSet, width: int, height: int, part: int = 0) -> np.ndarray:
    counts = np.zeros((height, width), dtype=int)
    for span in players.spans:
        if span.region is not None and span.part == part:
            for left, top, right, bottom in span.region:
                counts[top:bottom, left:right] += 1
    return counts


@pytest.mark.parametrize(
    ("snap", "xs", "ys"),
    [(28, [0, 84, 140, 224], [0, 84, 168]), (32, [0, 64, 160, 224], [0, 64, 168])],
)
def test_a_three_by_two_grid_covers_the_image_on_the_snap_grid(
    snap: int, xs: list[int], ys: list[int]
) -> None:
    context = _context("image_grid", rows=2, cols=3, snap_px=snap)
    players = ImageGridPartitioner(context).partition(_snapshot(224, 168))
    assert players.num_players == 6
    assert (_coverage(players, 224, 168) == 1).all()
    lefts = sorted({box[0] for span in players.spans for box in span.region or ()})
    tops = sorted({box[1] for span in players.spans for box in span.region or ()})
    assert lefts == xs[:-1]
    assert tops == ys[:-1]
    assert players.spans[0].label == "r1c1"


def test_every_image_gets_its_own_grid_and_ids() -> None:
    context = _context("image_grid", rows=1, cols=2)
    snapshot = _snapshot(112, 56, images=2)
    players = ImageGridPartitioner(context).partition(snapshot)
    assert [span.part for span in players.spans] == [0, 0, 1, 1]
    assert players.player_ids[2] == f"{snapshot.snapshot_id}:0:0:i1:0:0"
    assert players.spans[2].label == "image 2 r1c1"


def test_question_words_join_the_image_players() -> None:
    context = _context("image_grid", rows=1, cols=2, question=True)
    snapshot = _snapshot(112, 56)
    players = ImageGridPartitioner(context).partition(snapshot)
    assert [span.text for span in players.spans][:4] == ["Is", "there", "a", "dog?"]
    assert players.player_ids[0] == f"{snapshot.snapshot_id}:0:0:w0"
    assert players.num_players == 6


def test_a_grid_finer_than_the_snap_grid_is_refused() -> None:
    context = _context("image_grid", rows=3, cols=1, snap_px=28)
    with pytest.raises(ValueError, match="3 rows need more than the 2"):
        ImageGridPartitioner(context).partition(_snapshot(56, 56))


def test_box_players_cover_every_pixel_once_and_smaller_categories_win() -> None:
    boxes = {"dog": [[10, 10, 60, 60]], "cat": [[40, 40, 90, 90], [0, 80, 20, 100]]}
    players = ImageBoxPartitioner(_context("image_boxes", boxes=boxes)).partition(
        _snapshot(100, 100)
    )
    assert [span.label for span in players.spans] == ["cat", "dog", "background"]
    assert (_coverage(players, 100, 100) == 1).all()
    dog = np.zeros((100, 100), dtype=bool)
    for left, top, right, bottom in players.spans[1].region or ():
        dog[top:bottom, left:right] = True
    assert dog.sum() == 50 * 50  # dog (2500 px) is smaller than cat (2900 px)
    assert players.player_ids[0].endswith(":0:0:i0:cat")


def test_boxes_need_an_image_and_valid_corners() -> None:
    text_only = ConversationSnapshot.from_turns((
        Turn(messages=(Message(role=Role.USER, text="hi"),)),
    ))
    boxes = {"dog": [[0, 0, 5, 5]]}
    with pytest.raises(ValueError, match="needs a message with an ImagePart"):
        ImageBoxPartitioner(_context("image_boxes", boxes=boxes)).partition(text_only)
    flipped = {"dog": [[5, 0, 0, 5]]}
    with pytest.raises(ValueError, match="left < right"):
        ImageBoxPartitioner(_context("image_boxes", boxes=flipped)).partition(
            _snapshot(10, 10)
        )


def test_float_boxes_round_outward_to_whole_pixels() -> None:
    boxes = {"dog": [[10.4, 10.6, 50.2, 60.9]]}
    players = ImageBoxPartitioner(_context("image_boxes", boxes=boxes)).partition(
        _snapshot(100, 100)
    )
    assert players.spans[0].region == ((10, 10, 51, 61),)
