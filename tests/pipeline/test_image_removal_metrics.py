"""Removal metrics of image players against area-matched random regions.

@see [[src/mllm_shap/pipeline/faithfulness.py]]
"""

import asyncio
import logging

import numpy as np
import pytest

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
from mllm_shap.masking.image import encode_png
from mllm_shap.pipeline.faithfulness import (
    area_matched_sets,
    image_removal_metrics,
    patch_players,
)


def _snapshot() -> ConversationSnapshot:
    picture = ImagePart(encode_png(np.zeros((168, 224, 3), dtype=np.uint8)))
    message = Message(role=Role.USER, content=(TextPart("colours?"), picture))
    return ConversationSnapshot.from_turns((Turn(messages=(message,)),))


def _config(policy: str = "pad", fill: str = "grey") -> ExplainConfig:
    return ExplainConfig.model_validate({
        "backend": {"kind": "mock", "model_id": "stub"},
        "explanation": {
            "players": "image_grid",
            "absence_policy": policy,
            "plugin_options": {policy: {"image_fill": fill}},
            "archive": {"path": ""},
        },
    })


def _explained():
    return ExplainRunner(_config()).explain_sync(_snapshot())


def test_every_explanation_player_owns_the_patches_inside_its_cell() -> None:
    output = _explained()
    assert output.player_set is not None
    patches, owned = patch_players(_snapshot(), output.player_set, 28)
    assert patches.num_players == 8 * 6
    assert sorted(len(cells) for cells in owned) == [6, 6, 9, 9, 9, 9]
    assert set().union(*owned) == set(range(48))


def test_random_regions_remove_as_many_patches_as_the_top_players() -> None:
    owned = [{0, 1, 2}, {3}, {4, 5}]
    top, random = area_matched_sets(owned, [0.1, 0.9, 0.5], (1, 2), 5, seed=0)
    assert top == {1: {3}, 2: {3, 4, 5}}
    assert all(len(region) == len(top[k]) for k in top for region in random[k])
    assert random == area_matched_sets(owned, [0.1, 0.9, 0.5], (1, 2), 5, seed=0)[1]


def test_metrics_compare_the_ranking_with_area_matched_regions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    output = _explained()
    assert output.player_set is not None
    values = output.result.values

    def score(fill: str):
        return asyncio.run(
            image_removal_metrics(
                _config(fill=fill),
                _snapshot(),
                output.player_set,
                values,
                random_sets=4,
                explained_with=_config(),
            )
        )

    with caplog.at_level(logging.WARNING):
        metrics = score("blur")
    assert metrics.ks == tuple(range(7))
    assert metrics.deletion_win_rate is not None
    assert not metrics.circular
    assert "favour the explainer" not in caplog.text
    with caplog.at_level(logging.WARNING):
        assert score("grey").circular
    assert "favour the explainer" in caplog.text


def test_the_explanation_config_with_its_partition_options_can_be_reused() -> None:
    output = _explained()
    assert output.player_set is not None
    config = _config(fill="blur").model_copy(deep=True)
    config.explanation.plugin_options["image_grid"] = {"rows": 2, "cols": 3}
    metrics = asyncio.run(
        image_removal_metrics(
            config, _snapshot(), output.player_set, output.result.values, random_sets=2
        )
    )
    assert metrics.num_players == 48


def test_no_control_is_drawn_when_the_top_players_own_every_patch() -> None:
    _, random = area_matched_sets([{0, 1}, {2}], [0.5, 0.1], (0, 1, 2), 3, seed=0)
    assert random[2] == []
    assert all(len(region) == 2 for region in random[1])


def test_an_image_below_one_patch_is_refused() -> None:
    from mllm_shap.domain.players import PlayerSet, PlayerSpan

    picture = ImagePart(encode_png(np.zeros((20, 20, 3), dtype=np.uint8)))
    message = Message(role=Role.USER, content=(TextPart("q"), picture))
    snapshot = ConversationSnapshot.from_turns((Turn(messages=(message,)),))
    players = PlayerSet(
        player_ids=("a",),
        spans=(PlayerSpan(0, 0, 0, "", region=((0, 0, 20, 20),)),),
    )
    with pytest.raises(ValueError, match="no whole 28 px patch"):
        patch_players(snapshot, players, 28)
