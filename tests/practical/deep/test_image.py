"""Deep tier: an LM Studio vision model explains image cells over both payload paths.

@see [[src/mllm_shap/backends/api/payload.py]]
@see [[src/mllm_shap/backends/lmstudio/backend.py]]
"""

from typing import Any

import pytest

from mllm_shap import ExplainRunner
from mllm_shap.plugins import PluginContext, default_registry
from mllm_shap.plugins.backends import instantiate_backend
from tests.practical._harness import (
    LOOP,
    MODELS,
    PracticalModel,
    Scenario,
    image_snapshot,
    scenario_cases,
)


@pytest.mark.parametrize("scenario", scenario_cases("deep.conversation.image"))
def test_lm_studio_names_the_colours_and_explains_the_cells(
    scenario: Scenario,
    deep_vision_model: PracticalModel,  # skips unless LM Studio serves the VLM
    practical_record: dict[str, Any],
) -> None:
    """The OpenAI payload and the SDK upload each name the colours, efficiently."""
    pytest.importorskip("lmstudio")
    snapshot = image_snapshot(scenario)
    numbers: dict[str, Any] = {}
    for name, variant in (("api", None), ("lmstudio", scenario.variants[0])):
        config = scenario.config(MODELS[scenario.tier], variant)
        backend = instantiate_backend(
            PluginContext(config=config, registry=default_registry())
        )
        record = LOOP.run_until_complete(backend.generate(snapshot, config.generation))
        output = LOOP.run_until_complete(
            ExplainRunner(config, backend=backend).explain(snapshot)
        )
        answer = record.text.lower()
        numbers[name] = {"answer": answer, "values": list(output.result.values)}

        assert sum(colour in answer for colour in scenario.expect["colours"]) >= 3
        assert sum(output.result.values) == pytest.approx(
            output.result.grand_value - output.result.base_value
        )
    practical_record["numbers"] = numbers
