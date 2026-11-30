"""A vision language model sees an image; its cells get values.

@see [[src/mllm_shap/backends/transformers/processor.py]]
@see [[src/mllm_shap/backends/transformers/image.py]]
"""

import asyncio
from pathlib import Path
from typing import Any

import pytest

from mllm_shap import ExplainRunner, PadPolicy
from mllm_shap.backends.transformers import TransformersTextBackend
from mllm_shap.domain.coalition import CoalitionMask
from mllm_shap.domain.conversation import (
    ConversationSnapshot,
    ImagePart,
    Message,
    TextPart,
    Turn,
)
from mllm_shap.masking.partitions import ImageGridPartitioner
from mllm_shap.plugins import PluginContext
from tests.practical._harness import MODELS, PracticalModel, Scenario, scenario_cases

ROOT = Path(__file__).parents[3]
"""Repository root, where the example image lives."""


def _snapshot(scenario: Scenario, text: str | None = None) -> ConversationSnapshot:
    picture = ImagePart(ROOT / scenario.expect["image"])
    question = text or scenario.snapshot.messages()[0].text
    message = Message(
        role=scenario.snapshot.messages()[0].role, content=(picture, TextPart(question))
    )
    return ConversationSnapshot.from_turns((Turn(messages=(message,)),))


@pytest.mark.parametrize("scenario", scenario_cases("conversation.image"))
def test_vision_model_names_the_colours_and_explains_the_cells(
    scenario: Scenario,
    vision_model: PracticalModel,
    practical_record: dict[str, Any],
) -> None:
    """The full image yields the colours; exact values are efficient."""
    pytest.importorskip("torchvision")
    config = scenario.config(MODELS[scenario.tier])
    snapshot = _snapshot(scenario)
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
    """Six coalition renders give the same tokens at batch size 1 and 6 (float32)."""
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
    snapshot = _snapshot(scenario)
    cells = ImageGridPartitioner(
        PluginContext(config=config, options={"rows": 2, "cols": 3})
    ).partition(snapshot)
    renders = [
        PadPolicy().apply(
            snapshot,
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
    snapshot = _snapshot(scenario, scenario.expect["ask_yes"])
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
