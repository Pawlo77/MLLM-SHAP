"""Several sampled draws per coalition: config, keys, fills and averaged values.

@see [[src/mllm_shap/pipeline/orchestrator.py]]
"""

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from mllm_shap import ExplainConfig, ExplainRunner, PluginGroup, PluginRegistry
from mllm_shap.backends.mock import MockBackend
from mllm_shap.domain.config import GenerationConfig
from mllm_shap.domain.conversation import ConversationSnapshot
from mllm_shap.domain.generation import ForcedScore, GenerationRecord
from mllm_shap.masking.infill import InfillPolicy
from mllm_shap.masking.partitions import TokenPartitioner
from mllm_shap.pipeline.context import ExplainContext
from mllm_shap.pipeline.orchestrator import ExplainOrchestrator
from mllm_shap.plugins.context import PluginContext
from mllm_shap.runtime.archive import RunArchive
from mllm_shap.runtime.dedup import build_coalition_key
from tests.masking.test_infill import SeedFiller
from tests.pipeline.test_orchestrator import (
    RecordingBackend,
    SingleMaskEstimator,
    _registry,
    _snapshot,
)


class CountingBackend:
    """The n-th generation of a prompt has n words, so draws differ."""

    def __init__(self, context: object | None = None) -> None:
        _ = context
        self.calls: dict[str, int] = {}

    @property
    def model_id(self) -> str:
        return "counting"

    async def generate(
        self, snapshot: ConversationSnapshot, generation: GenerationConfig
    ) -> GenerationRecord:
        prompt = " ".join(message.text for message in snapshot.messages())
        self.calls[prompt] = self.calls.get(prompt, 0) + 1
        return GenerationRecord(text=" ".join(["w"] * self.calls[prompt]))


def test_draws_need_a_sampling_temperature() -> None:
    with pytest.raises(ValidationError):
        GenerationConfig(num_samples=4, temperature=0.0)
    assert GenerationConfig(num_samples=4, temperature=0.7, top_k=0).num_samples == 4
    assert GenerationConfig().num_samples == 1


def test_the_first_draw_keeps_the_key_of_a_single_draw() -> None:
    args = {
        "snapshot_id": "s",
        "player_ids": ("a", "b"),
        "mask_present": (True, False),
        "absence_policy": "delete",
        "model_id": "m",
        "generation": GenerationConfig(),
    }
    assert build_coalition_key(**args, draw=0) == build_coalition_key(**args)
    assert build_coalition_key(**args, draw=1) != build_coalition_key(**args)


def test_each_coalition_is_drawn_num_samples_times_and_scored_by_the_mean() -> None:
    estimator = SingleMaskEstimator()
    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock", "model_id": "counting"},
        "generation": {"temperature": 0.7, "top_k": 0, "num_samples": 4},
        "explanation": {
            "estimator": "fake",
            "value_fn": "word_count",
            "absence_policy": "delete",
            "archive": {"path": ""},
        },
    })
    snapshot = _snapshot()
    context = ExplainContext(
        config=config,
        snapshot=snapshot,
        player_set=TokenPartitioner().partition(snapshot),
        registry=_registry(estimator),
        run_id="draws-test",
    )
    backend = CountingBackend()
    output = asyncio.run(ExplainOrchestrator(context, backend).run())
    # The base answer is the grand coalition's first draw, so it is a cache hit.
    assert output.metrics.requested == 3 * 4
    assert output.metrics.executed == 3 * 4 - 1
    assert set(backend.calls.values()) == {4}
    assert set(estimator.seen.values()) == {2.5}


class GrowingBackend(CountingBackend):
    """The first draw of a prompt is one word, the second repeats the prompt."""

    async def generate(
        self, snapshot: ConversationSnapshot, generation: GenerationConfig
    ) -> GenerationRecord:
        prompt = " ".join(message.text for message in snapshot.messages())
        self.calls[prompt] = self.calls.get(prompt, 0) + 1
        return GenerationRecord(text="w" if self.calls[prompt] == 1 else prompt)


def test_reanalyze_scores_a_coalition_by_the_mean_of_its_draws(
    tmp_path: Path,
) -> None:
    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock", "model_id": "counting"},
        "generation": {"temperature": 0.7, "top_k": 0, "num_samples": 2},
        "explanation": {
            "estimator": "exact",
            "value_fn": "word_count",
            "absence_policy": "delete",
            "archive": {"path": str(tmp_path)},
        },
    })
    runner = ExplainRunner(
        config, _registry(SingleMaskEstimator()), backend=GrowingBackend()
    )
    live = runner.explain_sync(_snapshot())
    replay = runner.reanalyze(tmp_path)
    assert replay.result.values == pytest.approx(live.result.values)
    assert replay.result.grand_value == pytest.approx(live.result.grand_value)
    assert any(abs(value) > 0 for value in live.result.values)


def _sampled_infill(filler: SeedFiller) -> PluginRegistry:
    class SeededInfill(InfillPolicy):
        def __init__(self, context: PluginContext) -> None:
            super().__init__(context, filler=filler)

    registry = _registry(SingleMaskEstimator())
    registry.register(
        PluginGroup.ABSENCE_POLICIES, "infill", SeededInfill, replace=True
    )
    return registry


def _sampled_config(archive: Path, backend: dict[str, object]) -> ExplainConfig:
    return ExplainConfig.model_validate({
        "backend": backend,
        "generation": {"temperature": 0.7, "top_k": 0, "num_samples": 2},
        "explanation": {
            "estimator": "exact",
            "value_fn": "word_count",
            "absence_policy": "infill",
            "plugin_options": {"infill": {"temperature": 0.7, "seed": 3}},
            "archive": {"path": str(archive)},
        },
    })


def _live(archive: Path) -> RecordingBackend:
    backend = RecordingBackend()
    config = _sampled_config(archive, {"kind": "mock", "model_id": "recording"})
    ExplainRunner(config, _sampled_infill(SeedFiller()), backend=backend).explain_sync(
        _snapshot()
    )
    return backend


def test_each_draw_renders_its_own_fill_and_a_rerun_repeats_them(
    tmp_path: Path,
) -> None:
    first = _live(tmp_path / "first")
    # Seven masks with an absent word, two draws each, plus the grand coalition.
    assert len(set(first.prompts)) == 7 * 2 + 1
    assert sorted(_live(tmp_path / "again").prompts) == sorted(first.prompts)
    with RunArchive.load(tmp_path / "first") as archive:
        fills = [row.fills for row in archive.history_lazy() if row.fills]
    assert len(set(fills)) == 7 * 2
    manifest = json.loads((tmp_path / "first" / "manifest.json").read_text())
    assert manifest["absence_options"] == {
        "model": "roberta-base",
        "revision": None,
        "temperature": 0.7,
        "seed": 3,
        "image_fill": "grey",
    }


def test_a_replay_reads_the_archived_fills_without_the_filler(
    tmp_path: Path,
) -> None:
    _live(tmp_path / "live")
    filler = SeedFiller()
    replay = {
        "kind": "replay",
        "model_id": "recording",
        "options": {"archives": [str(tmp_path / "live")]},
    }
    output = ExplainRunner(
        _sampled_config(tmp_path / "replay", replay), _sampled_infill(filler)
    ).explain_sync(_snapshot())
    assert output.metrics.executed == 0
    assert filler.calls == []


class ForcingRecorder(MockBackend):
    """Mock backend that remembers every prompt it scores."""

    def __init__(self) -> None:
        super().__init__()
        self.prompts: list[str] = []

    async def score_continuations(
        self,
        snapshot: ConversationSnapshot,
        continuations: Sequence[str],
        top_k: int = 0,
    ) -> list[ForcedScore]:
        self.prompts.append(" ".join(m.text for m in snapshot.messages()))
        return await super().score_continuations(snapshot, continuations, top_k)


def test_rescore_rebuilds_each_draw_from_its_archived_fills(tmp_path: Path) -> None:
    live = _live(tmp_path / "live")
    filler = SeedFiller()
    config = _sampled_config(tmp_path / "rescored", {"kind": "mock", "model_id": "m"})
    config = config.model_copy(
        update={
            "explanation": config.explanation.model_copy(
                update={"value_fn": "tf_logprob"}
            )
        }
    )
    backend = ForcingRecorder()
    runner = ExplainRunner(config, _sampled_infill(filler), backend=backend)
    asyncio.run(runner.rescore(_snapshot(), tmp_path / "live"))
    assert filler.calls == []
    assert set(backend.prompts) == set(live.prompts)
