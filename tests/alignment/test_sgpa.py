"""Spectrogram-guided alignment with a fake CTC model over synthetic tone bursts.

@see [[src/mllm_shap/alignment/sgpa.py]]
"""

from typing import ClassVar

import numpy as np
import pytest

pytest.importorskip("librosa")
pytest.importorskip("soundfile")

from mllm_shap.alignment.io import decode_audio, encode_wav
from mllm_shap.alignment.sgpa import SpectrogramGuidedAligner, _spellable
from mllm_shap.domain.conversation import AudioPart
from tests.alignment._fakes import FRAME, FRAMES, RATE, FakeCtc, LanguageCtc, speech

ENGLISH = dict.fromkeys(["<pad>", "|", "'", *"ABCDEFGHIJKLMNOPQRSTUVWXYZ"], 0)
"""Vocabulary of ``wav2vec2-base-960h``: upper case, no accented letters."""


def _align(transcript: str, **kwargs: bool) -> list:
    aligner = SpectrogramGuidedAligner(FakeCtc())
    return aligner.align(transcript, AudioPart(speech(), RATE), **kwargs)


def test_tokens_align_to_their_bursts_with_a_shared_refined_boundary() -> None:
    first, second = _align("ab c")
    assert (first.token, second.token) == ("ab", "c")
    assert first.start_time <= 0.1 + 1e-9
    assert 0.3 <= first.end_time == second.start_time <= 0.45
    assert second.end_time >= 0.6
    assert first.boundary_refined
    assert first.confidence == pytest.approx(1.0)
    assert (first.start_sample, first.end_sample) == (
        round(first.start_time * RATE),
        round(first.end_time * RATE),
    )


def test_tokens_without_model_characters_are_skipped() -> None:
    segments = _align("ab — c")
    assert [(s.token, s.token_index) for s in segments] == [("ab", 0), ("c", 2)]


def test_attached_audio_is_the_segment_slice() -> None:
    segment = _align("ab c", attach_audio=True)[0]
    waveform, rate = decode_audio(segment.audio)
    assert rate == RATE
    assert len(waveform) == segment.end_sample - segment.start_sample


def test_transcript_without_model_characters_is_refused() -> None:
    with pytest.raises(ValueError, match="no characters"):
        _align("— …")


def test_boundary_weights_must_be_usable() -> None:
    with pytest.raises(ValueError, match="weight"):
        SpectrogramGuidedAligner(FakeCtc(), energy_weight=0.0, flux_weight=0.0)


@pytest.mark.gpu
def test_wav2vec2_log_probs_are_normalised_per_frame() -> None:
    """A tiny random Wav2Vec2 checkpoint loads and yields log-probabilities."""
    pytest.importorskip("transformers")
    from mllm_shap.alignment.sgpa import Wav2Vec2Ctc

    model = Wav2Vec2Ctc("hf-internal-testing/tiny-random-wav2vec2", revision="main")
    lp = model.log_probs(np.zeros(model.sample_rate, dtype=np.float32))
    assert lp.ndim == 2
    assert lp.shape[1] == len(model.vocab)
    assert np.exp(lp).sum(axis=1) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.gpu
def test_wav2vec2_load_prints_no_report(capfd: pytest.CaptureFixture[str]) -> None:
    """The expected missing ``masked_spec_embed`` does not print a load report."""
    pytest.importorskip("transformers")
    from mllm_shap.alignment.sgpa import Wav2Vec2Ctc

    Wav2Vec2Ctc("hf-internal-testing/tiny-random-wav2vec2", revision="main")
    assert "LOAD REPORT" not in capfd.readouterr().err


class _HfLogging:
    level = 30

    def get_verbosity(self) -> int:
        return self.level

    def set_verbosity_error(self) -> None:
        self.level = 40

    def set_verbosity(self, level: int) -> None:
        self.level = level


class _Model:
    def to(self, device: str) -> "_Model":
        return self

    def eval(self) -> "_Model":
        return self


def _fake_hub(monkeypatch: pytest.MonkeyPatch, missing: set[str]) -> _HfLogging:
    """Replace the optional imports of ``Wav2Vec2Ctc`` with in-memory fakes."""
    from types import SimpleNamespace

    from mllm_shap.alignment import sgpa

    hf_logging = _HfLogging()
    tokenizer = SimpleNamespace(get_vocab=lambda: {"<pad>": 0}, pad_token_id=0)
    processor = SimpleNamespace(
        tokenizer=tokenizer, feature_extractor=SimpleNamespace(sampling_rate=RATE)
    )
    transformers = SimpleNamespace(
        Wav2Vec2Processor=SimpleNamespace(from_pretrained=lambda *_, **__: processor),
        Wav2Vec2ForCTC=SimpleNamespace(
            from_pretrained=lambda *_, **__: (_Model(), {"missing_keys": missing})
        ),
    )
    modules = {
        "transformers": transformers,
        "torch": object(),
        "transformers.utils.logging": hf_logging,
    }
    monkeypatch.setattr(sgpa, "require", modules.__getitem__)
    return hf_logging


def test_wav2vec2_load_ignores_the_training_only_weight(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The expected missing key is silent and the Transformers verbosity returns."""
    from mllm_shap.alignment.sgpa import Wav2Vec2Ctc

    hf_logging = _fake_hub(monkeypatch, {"wav2vec2.masked_spec_embed"})
    model = Wav2Vec2Ctc("any")
    assert (model.blank_id, model.sample_rate) == (0, RATE)
    assert not caplog.records
    assert hf_logging.level == 30


def test_wav2vec2_load_warns_about_other_missing_weights(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A missing weight that inference needs is still reported."""
    from mllm_shap.alignment.sgpa import Wav2Vec2Ctc

    _fake_hub(monkeypatch, {"wav2vec2.masked_spec_embed", "lm_head.weight"})
    with caplog.at_level("WARNING"):
        Wav2Vec2Ctc("any")
    assert "lm_head.weight" in caplog.text
    assert "masked_spec_embed" not in caplog.text


def test_loud_audio_keeps_unrefined_boundaries() -> None:
    """Without a quiet point the boundary stays at the middle of the CTC gap."""
    noise = np.random.default_rng(0).uniform(-0.6, 0.6, len(FRAMES) * FRAME)
    audio = AudioPart(encode_wav(noise, RATE), RATE)
    segments = SpectrogramGuidedAligner(FakeCtc()).align("ab c", audio)
    assert [s.boundary_refined for s in segments] == [False, False]
    assert 0.3 < segments[0].end_time == segments[1].start_time < 0.45


def test_short_search_window_keeps_the_rough_edge() -> None:
    """A gap narrower than one analysis frame cannot be refined."""
    aligner = SpectrogramGuidedAligner(FakeCtc())
    waveform = np.zeros(100, dtype=np.float32)
    assert aligner._refine(waveform, RATE, 0.005, 0.001) == (0.005, False)


@pytest.mark.parametrize(
    ("token", "chars"),
    [
        ("Don't!", "DON'T"),
        ("café", "CAFE"),
        ("naïve", "NAIVE"),
        ("Zoë", "ZOE"),
        ("cafe\u0301", "CAFE"),
        ("a|b", "AB"),
    ],
)
def test_english_targets_keep_the_stripped_upper_case_letters(
    token: str, chars: str
) -> None:
    """The English model spells ASCII and accented English words as in 0.11.5."""
    assert "".join(_spellable(token, ENGLISH, "|")) == chars


@pytest.mark.parametrize(
    ("token", "accented", "plain"),
    [
        ("Wąż", ["w", "ą", "ż"], ["w", "a", "z"]),
        ("łza", ["ł", "z", "a"], ["z", "a"]),
        ("Été", ["é", "t", "é"], ["e", "t", "e"]),
        ("niño", ["n", "i", "ñ", "o"], ["n", "i", "n", "o"]),
    ],
)
def test_letters_the_vocabulary_holds_keep_their_marks(
    token: str, accented: list[str], plain: list[str]
) -> None:
    """Lower-case vocabularies keep accents they hold; ``ł`` has no plain form."""
    letters = dict.fromkeys("abcdefghijklmnopqrstuvwxyz", 0)
    assert _spellable(token, letters | dict.fromkeys("ąłżéñ", 0), "|") == accented
    assert _spellable(token, letters, "|") == plain


def test_gap_padding_moves_a_boundary() -> None:
    """Defaults keep the 0.11.5 boundary; no padding starts the search in the gap."""

    def boundary(**widths: float) -> float:
        aligner = SpectrogramGuidedAligner(FakeCtc(), **widths)
        return aligner.align("ab c", AudioPart(speech(), RATE))[0].end_time

    assert boundary() == pytest.approx(0.324)
    assert boundary(gap_pad_s=0.0) != pytest.approx(0.324)


def test_each_language_aligns_with_its_own_model() -> None:
    """English uses ``model``; other languages one ``language_model`` each."""
    built: list[str] = []
    aligner = SpectrogramGuidedAligner(
        FakeCtc(), language_model=lambda code: built.append(code) or LanguageCtc(code)
    )
    audio = AudioPart(speech(), RATE)
    english = aligner.align("ab c", audio)
    assert aligner.align("ab c", audio, language="eng") == english
    assert aligner.align("ab c", audio, language="fr") == english
    aligner.align("ab c", audio, language="FRA")
    assert built == ["fra"]
    with pytest.raises(ValueError, match="'xx'"):
        aligner.align("ab c", audio, language="xx")


class _Tokenizer:
    vocab: ClassVar = {"fra": {"<pad>": 0, "é": 1}, "pol": {"<pad>": 0, "ł": 1}}
    pad_token_id = 0

    def set_target_lang(self, language: str) -> None:
        self.language = language

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocab[self.language])


class _AdapterModel:
    def __init__(self) -> None:
        self.target_lang: str | None = None
        self.loads: list[str] = []

    def load_adapter(self, language: str, revision: str | None = None) -> None:
        self.target_lang = language
        self.loads.append(language)


def test_mms_languages_share_one_checkpoint_and_switch_adapters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One checkpoint per process; an adapter loads only when another is active."""
    from types import SimpleNamespace

    from mllm_shap.alignment import sgpa

    model = _AdapterModel()
    checkpoint = SimpleNamespace(
        _processor=SimpleNamespace(tokenizer=_Tokenizer()),
        _model=model,
        sample_rate=16_000,
        log_probs=lambda waveform: np.zeros((1, 2)),
    )
    monkeypatch.setattr(sgpa, "_mms_checkpoint", lambda *_: checkpoint)
    french, polish = sgpa.MmsCtc("fra"), sgpa.MmsCtc("pol")
    assert (dict(french.vocab), dict(polish.vocab)) == (
        {"<pad>": 0, "é": 1},
        {"<pad>": 0, "ł": 1},
    )
    wave = np.zeros(16, dtype=np.float32)
    for ctc in (french, french, polish, french):
        ctc.log_probs(wave)
    assert model.loads == ["fra", "pol", "fra"]
