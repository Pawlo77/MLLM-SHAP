"""A vision language model sees an image; its cells get values.

@see [[src/mllm_shap/backends/transformers/processor.py]]
@see [[src/mllm_shap/backends/transformers/image.py]]
@see [[src/mllm_shap/masking/image.py]]
@see [[src/mllm_shap/pipeline/faithfulness.py]]
"""

import asyncio
import math
from typing import Any

import pytest

from mllm_shap import ExplainRunner, PadPolicy
from mllm_shap.backends.transformers import TransformersTextBackend
from mllm_shap.domain.coalition import CoalitionMask
from mllm_shap.domain.conversation import ConversationSnapshot
from mllm_shap.domain.players import PlayerSet
from mllm_shap.masking.partitions import ImageGridPartitioner
from mllm_shap.pipeline.config import ExplainConfig
from mllm_shap.pipeline.faithfulness import image_removal_metrics
from mllm_shap.plugins import PluginContext
from tests.practical._harness import (
    MODELS,
    PracticalModel,
    Scenario,
    image_snapshot,
    scenario_cases,
)

RED = (42, 42)
"""A pixel of the red square in ``examples/colour_squares.png``."""


def _cells(config: ExplainConfig, snapshot: ConversationSnapshot) -> PlayerSet:
    options = config.explanation.plugin_options["image_grid"]
    return ImageGridPartitioner(
        PluginContext(config=config, options=options)
    ).partition(snapshot)


@pytest.mark.parametrize("scenario", scenario_cases("conversation.image"))
def test_vision_model_names_the_colours_and_explains_the_cells(
    scenario: Scenario,
    vision_model: PracticalModel,
    practical_record: dict[str, Any],
) -> None:
    """The full image yields the colours; exact values are efficient."""
    pytest.importorskip("torchvision")
    config = scenario.config(MODELS[scenario.tier])
    snapshot = image_snapshot(scenario)
    output = ExplainRunner(config, backend=vision_model.backend).explain_sync(snapshot)
    answer = asyncio.run(
        vision_model.backend.generate(snapshot, config.generation)
    ).text.lower()
    assert output.player_set is not None
    practical_record["properties"] = {"answer": answer}
    practical_record["numbers"] = {
        span.display_label: value
        for span, value in zip(
            output.player_set.spans, output.result.values, strict=True
        )
    }

    assert sum(colour in answer for colour in scenario.expect["colours"]) >= 3
    assert sum(output.result.values) == pytest.approx(
        output.result.grand_value - output.result.base_value
    )


@pytest.mark.parametrize("scenario", scenario_cases("conversation.image"))
def test_batched_generation_matches_one_prompt_at_a_time(
    scenario: Scenario,
    vision_model: PracticalModel,
    practical_record: dict[str, Any],
) -> None:
    """Six renders of two questions of different lengths match at batch size 1 and 6.

    Rows of different lengths are padded, as 0.11.4 failed to do for the per-token
    type ids of Qwen2.5-VL (float32).
    """
    pytest.importorskip("torchvision")
    config = scenario.config(MODELS[scenario.tier])
    single = vision_model.backend
    batched = TransformersTextBackend(
        PluginContext(
            config=config.model_copy(
                update={
                    "backend": config.backend.model_copy(
                        update={"options": {**config.backend.options, "batch_size": 6}}
                    )
                }
            )
        )
    )
    batched._model, batched._processor = single._model, single._processor
    batched._tokenizer, batched._device = single._tokenizer, single._device
    snapshots = [
        image_snapshot(scenario),
        image_snapshot(scenario, scenario.expect["ask_yes"]),
    ]
    cells = _cells(config, snapshots[0])
    renders = [
        PadPolicy().apply(
            snapshots[dropped % 2],
            cells,
            CoalitionMask.from_sequence(tuple(i != dropped for i in range(6))),
        )
        for dropped in range(6)
    ]

    async def answers(backend: TransformersTextBackend) -> list[str]:
        records = await asyncio.gather(
            *(backend.generate(r, config.generation) for r in renders)
        )
        return [record.text for record in records]

    alone, together = asyncio.run(answers(single)), asyncio.run(answers(batched))
    practical_record["properties"] = {"answers": alone}
    assert together == alone


@pytest.mark.parametrize("scenario", scenario_cases("conversation.image"))
def test_forced_score_matches_the_generated_answer(
    scenario: Scenario,
    vision_model: PracticalModel,
    practical_record: dict[str, Any],
) -> None:
    """The forced log-probability of the generated reply equals generate's (float32)."""
    pytest.importorskip("torchvision")
    config = scenario.config(MODELS[scenario.tier])
    snapshot = image_snapshot(scenario, scenario.expect["ask_yes"])
    backend = vision_model.backend
    generation = config.generation.model_copy(update={"max_new_tokens": 1})
    record = asyncio.run(backend.generate(snapshot, generation))
    (forced,) = asyncio.run(backend.score_continuations(snapshot, [record.text]))
    practical_record["numbers"] = {
        "generated": list(record.logprobs or ()),
        "forced": list(forced.token_logprobs),
    }
    assert record.text.lower().startswith("yes")
    assert forced.token_logprobs == pytest.approx(record.logprobs, abs=1e-3)


@pytest.mark.parametrize("scenario", scenario_cases("masking.image_fills"))
def test_every_fill_hides_the_red_square(
    scenario: Scenario,
    vision_model: PracticalModel,
    practical_record: dict[str, Any],
) -> None:
    """Filling the red square's cell lowers forced log P(Yes), whatever the fill."""
    pytest.importorskip("torchvision")
    config = scenario.config(MODELS[scenario.tier])
    snapshot = image_snapshot(scenario)
    cells = _cells(config, snapshot)
    red = next(
        i
        for i, span in enumerate(cells.spans)
        if any(
            left <= RED[0] < right and top <= RED[1] < bottom
            for left, top, right, bottom in span.region or ()
        )
    )
    without_red = CoalitionMask.from_sequence(
        tuple(i != red for i in range(cells.num_players))
    )

    def log_yes(render: ConversationSnapshot) -> float:
        backend = vision_model.backend
        (score,) = asyncio.run(backend.score_continuations(render, ["Yes"]))
        return float(score.token_logprobs[0])

    full = log_yes(snapshot)
    drops = {
        fill: full
        - log_yes(PadPolicy(image_fill=fill).apply(snapshot, cells, without_red))
        for fill in scenario.expect["fills"]
    }
    practical_record["numbers"] = {"log_yes_full": full, **drops}

    assert full > math.log(0.5)
    assert min(drops.values()) >= scenario.expect["min_drop"]


@pytest.mark.parametrize("scenario", scenario_cases("faithfulness.image_control"))
def test_top_cells_beat_area_matched_random_regions(
    scenario: Scenario,
    vision_model: PracticalModel,
    practical_record: dict[str, Any],
) -> None:
    """Removing the top-ranked cells lowers v more than random regions of equal area."""
    pytest.importorskip("torchvision")
    config = scenario.config(MODELS[scenario.tier])
    snapshot = image_snapshot(scenario)
    backend = vision_model.backend
    output = ExplainRunner(config, backend=backend).explain_sync(snapshot)
    assert output.player_set is not None
    metrics = asyncio.run(
        image_removal_metrics(
            scenario.config(MODELS[scenario.tier], scenario.variants[0]),
            snapshot,
            output.player_set,
            output.result.values,
            explained_with=config,
            backend=backend,
        )
    )
    practical_record["numbers"] = {
        "values": list(output.result.values),
        "deletion_win_rate": metrics.deletion_win_rate,
        "insertion_win_rate": metrics.insertion_win_rate,
    }

    assert not metrics.circular
    assert (metrics.deletion_win_rate or 0.0) >= scenario.expect["min_win_rate"]
