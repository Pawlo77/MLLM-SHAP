"""Generated media from the backend through the archive, replay and reanalysis.

@see [[src/mllm_shap/domain/generation.py]]
"""

import dataclasses
import re
import shutil
from pathlib import Path

import pytest

from mllm_shap import ExplainConfig, ExplainRunner, PluginGroup, PluginRegistry
from mllm_shap.backends.mock import MockBackend
from mllm_shap.domain.config import GenerationConfig
from mllm_shap.domain.conversation import ConversationSnapshot, Message, Turn
from mllm_shap.domain.enums import Role
from mllm_shap.domain.generation import GenerationRecord, OutputMedia
from mllm_shap.errors import ConfigError
from mllm_shap.plugins import register_builtin_plugins
from mllm_shap.protocols import ValueInfo
from mllm_shap.protocols.backend import GenerationResult
from mllm_shap.runtime.archive import RunArchive


class MediaBackend(MockBackend):
    """Speak and draw bytes that count the prompt's "say" words, one per seed."""

    @property
    def output_modalities(self) -> frozenset[str]:
        return frozenset({"text", "audio"})

    async def generate(
        self, snapshot: ConversationSnapshot, generation: GenerationConfig
    ) -> GenerationRecord:
        record = await super().generate(snapshot, generation)
        words = snapshot.messages()[-1].text.split().count("say")
        return dataclasses.replace(
            record,
            media=(
                OutputMedia.from_bytes(
                    "audio",
                    "audio/wav",
                    b"a" * words
                    + f"{generation.audio.speaker}{generation.seed}".encode(),
                ),
                OutputMedia.from_bytes("image", "image/png", b"a" * 2 * words),
            ),
        )


class MediaBytes:
    """v(S) = number of ``a`` bytes, all media together."""

    info = ValueInfo(
        value_range=(0.0, float("inf")), reads_base=False, needs=("audio",)
    )

    def __init__(self, context: object | None = None) -> None:
        _ = context

    @property
    def name(self) -> str:
        return "media_bytes"

    def score(self, base: GenerationResult, candidate: GenerationResult) -> float:
        assert isinstance(candidate, GenerationRecord)
        assert [item.kind for item in candidate.media] == ["audio", "image"]
        return float(sum(item.data().count(b"a") for item in candidate.media))


class SameVoice:
    """v(S) = 1 when the audio ends in the full answer's voice, else 0."""

    info = ValueInfo(value_range=(0.0, 1.0), reads_base=True, needs=("audio",))

    def __init__(self, context: object | None = None) -> None:
        _ = context

    @property
    def name(self) -> str:
        return "same_voice"

    def score(self, base: GenerationResult, candidate: GenerationResult) -> float:
        voices = [
            re.sub(rb"^a*|\d+$", b"", record.media[0].data())
            for record in (base, candidate)
            if isinstance(record, GenerationRecord)
        ]
        return float(voices[0] == voices[1])


@pytest.fixture
def registry() -> PluginRegistry:
    registry = PluginRegistry()
    register_builtin_plugins(registry)
    registry.register(PluginGroup.BACKENDS, "media", MediaBackend)
    registry.register(PluginGroup.VALUE_FNS, "media_bytes", MediaBytes)
    registry.register(PluginGroup.VALUE_FNS, "same_voice", SameVoice)
    return registry


SNAPSHOT = ConversationSnapshot.from_turns((
    Turn(messages=(Message(role=Role.USER, text="say it say"),)),
))


def _config(
    archive: Path | str, backend: dict[str, object], **generation: object
) -> ExplainConfig:
    return ExplainConfig.model_validate({
        "backend": {"model_id": "media", **backend},
        "generation": {"output": "audio", **generation},
        "explanation": {
            "estimator": "exact",
            "value_fn": "media_bytes",
            "normalizer": "identity",
            "archive": {"path": str(archive)},
        },
    })


def test_a_moved_archive_replays_and_reanalyzes_its_media(
    tmp_path: Path, registry: PluginRegistry
) -> None:
    live_config = _config(tmp_path / "live", {"kind": "media"})
    live = ExplainRunner(live_config, registry=registry).explain_sync(SNAPSHOT)
    assert live.result.values == pytest.approx((3.0, 0.0, 3.0))

    moved = tmp_path / "moved"
    shutil.move(tmp_path / "live", moved)
    replay = _config(
        tmp_path / "again", {"kind": "replay", "options": {"archives": [str(moved)]}}
    )
    runner = ExplainRunner(replay, registry=registry)
    replayed = runner.explain_sync(SNAPSHOT)
    assert replayed.metrics.executed == 0
    assert replayed.result.values == live.result.values
    # The replay's own archive holds the media too.
    assert runner.reanalyze(tmp_path / "again").result.values == live.result.values


def test_replay_takes_the_full_answer_of_the_asked_voice(
    tmp_path: Path, registry: PluginRegistry
) -> None:
    for voice in ("Finn", "Chelsie"):
        config = _config(tmp_path / voice, {"kind": "media"}, audio={"speaker": voice})
        ExplainRunner(config, registry=registry).explain_sync(SNAPSHOT)
    archives = {"archives": [str(tmp_path / "Finn"), str(tmp_path / "Chelsie")]}
    again = _config(
        tmp_path / "again",
        {"kind": "replay", "options": archives},
        audio={"speaker": "Chelsie"},
    )
    again = again.model_copy(
        update={
            "explanation": again.explanation.model_copy(
                update={"value_fn": "same_voice"}
            )
        }
    )
    replayed = ExplainRunner(again, registry=registry).explain_sync(SNAPSHOT)
    assert replayed.result.grand_value == 1.0


def _hashes(root: Path) -> dict[str, str]:
    with RunArchive.load(root) as archive:
        return {r.coalition_key: r.media[0].sha256 for r in archive.history_lazy()}


def test_each_draw_has_its_own_seed_and_a_rerun_repeats_every_answer(
    tmp_path: Path, registry: PluginRegistry
) -> None:
    for run in ("first", "second"):
        config = _config(tmp_path / run, {"kind": "media"}, num_samples=2)
        ExplainRunner(config, registry=registry).explain_sync(SNAPSHOT)
    first = _hashes(tmp_path / "first")
    assert first == _hashes(tmp_path / "second")
    assert len(set(first.values())) == len(first) == 2 * 2**3


def test_an_output_the_run_cannot_serve_is_refused_before_generating(
    registry: PluginRegistry,
) -> None:
    def explain(backend: str, output: str) -> None:
        config = _config("", {"kind": backend}, output=output)
        ExplainRunner(config, registry=registry).explain_sync(SNAPSHOT)

    with pytest.raises(ConfigError, match=r"'mock' cannot serve .*'audio', only text"):
        explain("mock", "audio")
    with pytest.raises(ConfigError, match="only audio, text"):
        explain("media", "image")
    with pytest.raises(ConfigError, match=r"set generation\.output: audio"):
        explain("mock", "text")
    config = _config("", {"kind": "media"}).model_dump(exclude_defaults=True)
    config["explanation"]["value_fn"] = "self_logprob"
    with pytest.raises(ConfigError, match="only text answers have"):
        ExplainRunner(
            ExplainConfig.model_validate(config), registry=registry
        ).explain_sync(SNAPSHOT)


def test_a_replay_fallback_repeats_the_live_answers_it_computes(
    tmp_path: Path, registry: PluginRegistry
) -> None:
    ExplainRunner(
        _config(tmp_path / "live", {"kind": "media"}), registry=registry
    ).explain_sync(SNAPSHOT)
    # A text archive holds no audio, so the fallback generates every answer.
    text = ExplainConfig.model_validate({
        "backend": {"kind": "mock", "model_id": "media"},
        "explanation": {
            "estimator": "exact",
            "value_fn": "tfidf_cosine",
            "archive": {"path": str(tmp_path / "text")},
        },
    })
    ExplainRunner(text, registry=registry).explain_sync(SNAPSHOT)

    def replay(fallback: str) -> None:
        options = {
            "archives": [str(tmp_path / "text")],
            "fallback": {"kind": fallback, "model_id": "media"},
        }
        config = _config(tmp_path / fallback, {"kind": "replay", "options": options})
        ExplainRunner(config, registry=registry).explain_sync(SNAPSHOT)

    replay("media")
    assert _hashes(tmp_path / "live") == _hashes(tmp_path / "media")
    with pytest.raises(ConfigError, match="'replay' cannot serve"):
        replay("mock")
