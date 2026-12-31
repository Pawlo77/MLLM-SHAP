"""The speaking mock gives a spoken-answer game with closed-form Shapley values.

@see [[src/mllm_shap/backends/mock/media_out.py]]
"""

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("soundfile")

from mllm_shap import ExplainConfig, ExplainRunner
from mllm_shap.backends.mock import MockMediaOutBackend
from mllm_shap.backends.mock.media_out import tone_samples
from mllm_shap.domain.config import GenerationConfig
from mllm_shap.domain.conversation import ConversationSnapshot, Message, Turn
from mllm_shap.domain.enums import Role
from mllm_shap.domain.generation import GenerationRecord
from mllm_shap.runtime.archive import RunArchive
from mllm_shap.value.media import MediaAgreementValue

WORDS = ("say", "hello", "to", "everyone")
SNAPSHOT = ConversationSnapshot.from_turns((
    Turn(messages=(Message(role=Role.USER, text=" ".join(WORDS)),)),
))


def _config(
    archive: Path | str, policy: str, backend: dict[str, object] | None = None
) -> ExplainConfig:
    return ExplainConfig.model_validate({
        "backend": backend or {"kind": "mock_media_out", "model_id": "stub"},
        "generation": {"output": "audio"},
        "explanation": {
            "estimator": "exact",
            "value_fn": "media_agreement",
            "absence_policy": policy,
            "archive": {"path": str(archive)},
        },
    })


@pytest.mark.parametrize("policy", ["delete", "pad", "neutral"])
def test_exact_shapley_of_a_word_is_its_tone_length(
    policy: str, tmp_path: Path
) -> None:
    root = tmp_path / "live"
    live = ExplainRunner(_config(root, policy)).explain_sync(SNAPSHOT)
    lengths = [tone_samples(word) for word in WORDS]
    assert lengths == [12, 20, 8, 32]
    assert live.result.values == pytest.approx(lengths, abs=1e-9)
    assert live.result.base_value == 0.0

    replay = {
        "kind": "replay",
        "model_id": "stub",
        "options": {"archives": [str(root)]},
    }
    replayed = ExplainRunner(_config("", policy, replay)).explain_sync(SNAPSHOT)
    assert replayed.metrics.executed == 0
    assert replayed.result.values == live.result.values


def test_the_seed_changes_the_sound_but_not_what_is_voiced() -> None:
    backend = MockMediaOutBackend(model_id="stub")

    def speak(seed: int) -> GenerationRecord:
        settings = GenerationConfig(output="audio", seed=seed)
        return asyncio.run(backend.generate(SNAPSHOT, settings))

    first, again, other = speak(1), speak(1), speak(2)
    assert first.media == again.media
    assert first.media != other.media
    assert MediaAgreementValue().score(first, other) == 72.0


def test_text_output_has_no_media(tmp_path: Path) -> None:
    config = _config(tmp_path / "text", "delete").model_copy(
        update={"generation": GenerationConfig()}
    )
    explanation = config.explanation.model_copy(update={"value_fn": "tfidf_cosine"})
    ExplainRunner(config.model_copy(update={"explanation": explanation})).explain_sync(
        SNAPSHOT
    )
    with RunArchive.load(tmp_path / "text") as archive:
        rows = list(archive.history_lazy())
    assert {row.media for row in rows} == {()}
    assert " ".join(WORDS) in {row.generation_text for row in rows}
