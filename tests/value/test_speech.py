"""Tests for the speech value functions with injected encoders.

@see [[src/mllm_shap/value/speech.py]]
"""

from typing import ClassVar

import numpy as np
import pytest

from mllm_shap.domain.generation import GenerationRecord, OutputMedia
from mllm_shap.errors import ConfigError
from mllm_shap.pipeline.config import ExplainConfig
from mllm_shap.plugins import PluginContext, default_registry
from mllm_shap.value.speech import SpeechBertScoreValue, TranscribedValue


class _Frames:
    """Speech encoder: the bytes name the frames, ``a`` and ``b`` are axes."""

    def __init__(self) -> None:
        self.calls: list[bytes] = []

    def encode(self, audio: bytes) -> np.ndarray:
        self.calls.append(audio)
        axes = {"a": (1.0, 0.0), "b": (0.0, 1.0)}
        return np.array([axes[c] for c in audio.decode()])


def _spoken(name: str) -> GenerationRecord:
    audio = OutputMedia.from_bytes("audio", "audio/wav", name.encode())
    return GenerationRecord(text="", media=(audio,))


def test_speech_bertscore_is_precision_of_the_answer_frames() -> None:
    encoder = _Frames()
    value_fn = SpeechBertScoreValue(encoder=encoder)
    reference = _spoken("ab")
    # Answer frames {a, a, b}: every frame has a perfect match in {a, b}.
    assert value_fn.score(reference, _spoken("aab")) == pytest.approx(1.0)
    # Answer {a, a}: also perfect; reference {a} against answer {a, b}:
    # b has best cosine 0 to {a}, so precision is (1 + 0) / 2.
    assert value_fn.score(_spoken("a"), _spoken("ab")) == pytest.approx(0.5)
    assert encoder.calls.count(b"ab") == 1  # each answer is encoded once


def test_speech_bertscore_needs_audio_among_the_media() -> None:
    value_fn = SpeechBertScoreValue(encoder=_Frames())
    drawn = OutputMedia.from_bytes("image", "image/png", b"a")
    with pytest.raises(ConfigError, match="no audio media"):
        value_fn.score(GenerationRecord(text="x", media=(drawn,)), _spoken("a"))


class _Recognizer:
    TEXT: ClassVar = {b"one": "the cat sat", b"two": "the dog sat"}

    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, audio: bytes) -> str:
        self.calls += 1
        return self.TEXT[audio]


def _transcribed(
    recognizer: _Recognizer, inner: str = "reference_wer"
) -> TranscribedValue:
    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock", "model_id": "m"},
        "explanation": {
            "value_fn": "transcribed",
            "plugin_options": {"transcribed": {"value_fn": inner}},
        },
    })
    context = PluginContext(
        config=config,
        registry=default_registry(),
        options={"value_fn": inner},
    )
    return TranscribedValue(context, recognizer=recognizer)


def test_transcribed_applies_a_text_value_function_to_the_transcripts() -> None:
    recognizer = _Recognizer()
    value_fn = _transcribed(recognizer)
    one, two = _spoken("one"), _spoken("two")
    assert value_fn.score(one, one) == 1.0
    assert value_fn.score(one, two) == pytest.approx(1 - 1 / 3)  # word error rate
    assert recognizer.calls == 2  # each recording is transcribed once


def test_transcribed_fits_a_corpus_value_function_on_the_transcripts() -> None:
    value_fn = _transcribed(_Recognizer(), inner="tfidf_cosine")
    one, two = _spoken("one"), _spoken("two")
    value_fn.fit([one, two])
    assert value_fn.score(one, one) == pytest.approx(1.0)
    assert 0.0 < value_fn.score(one, two) < 1.0


def test_speech_value_functions_load_encoders_lazily_and_report_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mllm_shap.value import speech

    loaded: list[str] = []

    def speech_encoder(name: str, layer: int, revision: str) -> _Frames:
        loaded.append(f"{name}:{layer}:{revision}")
        return _Frames()

    def recognizer(name: str, revision: str = "main") -> _Recognizer:
        loaded.append(f"{name}:{revision}")
        return _Recognizer()

    monkeypatch.setattr(speech, "load_speech_encoder", speech_encoder)
    monkeypatch.setattr(speech, "load_recognizer", recognizer)

    value_fn = SpeechBertScoreValue()
    assert value_fn.score(_spoken("a"), _spoken("a")) == pytest.approx(1.0)
    assert value_fn.name == "speech_bertscore"
    assert value_fn.manifest_info()["layer"] == "14"

    transcribed = _transcribed(_Recognizer())
    transcribed._recognizer = None
    assert transcribed.name == "transcribed"
    assert transcribed.manifest_info()["value_fn"] == "reference_wer"
    transcribed.score(_spoken("one"), _spoken("one"))
    assert loaded == ["microsoft/wavlm-large:14:main", "openai/whisper-base:main"]
