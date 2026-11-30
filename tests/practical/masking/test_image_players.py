"""Image players of a real PNG through the whole pipeline.

@see [[src/mllm_shap/alignment/partitions.py]]
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mllm_shap import ExplainRunner
from mllm_shap.domain.conversation import (
    ConversationSnapshot,
    ImagePart,
    Message,
    TextPart,
    Turn,
)
from tests.practical._harness import MODELS, Scenario, scenario_cases

ROOT = Path(__file__).parents[3]
"""Repository root, where the example image lives."""


@pytest.mark.parametrize(
    "scenario",
    [
        *scenario_cases("partition.image_grid"),
        *scenario_cases("partition.image_boxes"),
    ],
)
def test_image_players_cover_the_picture_once_and_stay_efficient(
    scenario: Scenario, practical_record: dict[str, Any]
) -> None:
    """Every pixel belongs to one player and the values sum to v(N) - v(empty)."""
    pytest.importorskip("PIL")
    message = scenario.snapshot.messages()[0]
    image = ImagePart(ROOT / scenario.expect["image"])
    content = (TextPart(message.text), image)
    snapshot = ConversationSnapshot.from_turns((
        Turn(messages=(Message(role=message.role, content=content),)),
    ))
    output = ExplainRunner(scenario.config(MODELS[scenario.tier])).explain_sync(
        snapshot
    )
    assert output.player_set is not None
    coverage = np.zeros((168, 224), dtype=int)
    for span in output.player_set.spans:
        for left, top, right, bottom in span.region or ():
            coverage[top:bottom, left:right] += 1
    practical_record["numbers"] = {"players": output.player_set.num_players}

    assert output.player_set.num_players == scenario.expect["players"]
    assert (coverage == 1).all()
    assert sum(output.result.values) == pytest.approx(
        output.result.grand_value - output.result.base_value
    )
