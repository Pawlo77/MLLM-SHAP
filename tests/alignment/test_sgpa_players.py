"""Audio players from SGPA segments, rendered by every absence policy.

@see [[src/mllm_shap/alignment/partitions.py]]
@see [[src/mllm_shap/backends/mock/audio.py]]
"""

import asyncio

import numpy as np
import pytest

pytest.importorskip("librosa")
pytest.importorskip("soundfile")

from mllm_shap import ExplainConfig, ExplainRunner, PluginGroup
from mllm_shap.alignment.io import decode_audio
from mllm_shap.alignment.partitions import SgpaSegmentPartitioner
from mllm_shap.alignment.sgpa import SpectrogramGuidedAligner
from mllm_shap.backends.mock import MockAudioBackend
from mllm_shap.domain.coalition import CoalitionMask
from mllm_shap.domain.config import GenerationConfig
from mllm_shap.domain.conversation import (
    AudioPart,
    ConversationSnapshot,
    Message,
    TextPart,
    Turn,
)
from mllm_shap.domain.enums import Role
from mllm_shap.masking.policies import (
    DeletePolicy,
    NeutralPolicy,
    PadPolicy,
)
from mllm_shap.plugins import default_registry
from tests.alignment._fakes import FRAME, FRAMES, RATE, FakeCtc, LanguageCtc, speech


def _snapshot(transcript: str = "ab — c") -> ConversationSnapshot:
    spoken = Message(
        role=Role.USER, content=(TextPart(transcript), AudioPart(speech(), RATE))
    )
    question = Message(role=Role.USER, text="What was said?")
    return ConversationSnapshot.from_turns((Turn(messages=(question, spoken)),))


def _partitioner() -> SgpaSegmentPartitioner:
    return SgpaSegmentPartitioner(aligner=SpectrogramGuidedAligner(FakeCtc()))


def _audio(snapshot: ConversationSnapshot) -> np.ndarray:
    part = snapshot.turns[0].messages[1].content[1]
    assert isinstance(part, AudioPart)
    return decode_audio(part.data())[0]


def test_players_are_spellable_words_with_text_and_sample_spans() -> None:
    snapshot = _snapshot()
    players = _partitioner().partition(snapshot)
    sid = snapshot.snapshot_id
    assert players.player_ids == (f"{sid}:0:1:0", f"{sid}:0:1:2")
    first, second = players.spans
    assert (first.message_index, first.start, first.end, first.text) == (1, 0, 2, "ab")
    assert (second.start, second.end, second.text) == (5, 6, "c")
    assert first.samples is not None
    assert second.samples is not None
    assert first.samples[1] == second.samples[0]
    assert second.samples[1] <= len(FRAMES) * FRAME


def test_delete_cuts_absent_audio_and_text() -> None:
    snapshot = _snapshot()
    players = _partitioner().partition(snapshot)
    rendered = DeletePolicy().apply(snapshot, players, CoalitionMask((True, False)))
    assert rendered.turns[0].messages[1].text == "ab — "  # the dash is no player
    start, end = players.spans[1].samples or (0, 0)
    assert len(_audio(rendered)) == len(_audio(snapshot)) - (end - start)


@pytest.mark.parametrize("policy", [PadPolicy(), NeutralPolicy()])
def test_pad_and_neutral_silence_absent_audio(
    policy: PadPolicy | NeutralPolicy,
) -> None:
    snapshot = _snapshot()
    players = _partitioner().partition(snapshot)
    rendered = policy.apply(snapshot, players, CoalitionMask((False, True)))
    before, after = _audio(snapshot), _audio(rendered)
    start, end = players.spans[0].samples or (0, 0)
    assert len(after) == len(before)
    assert np.max(np.abs(after[start:end])) == 0.0
    assert np.array_equal(after[end:], before[end:])


def test_snapshot_without_audio_is_refused() -> None:
    snapshot = ConversationSnapshot.from_turns((
        Turn(messages=(Message(role=Role.USER, text="hi"),)),
    ))
    with pytest.raises(ValueError, match="AudioPart"):
        _partitioner().partition(snapshot)


def test_audio_without_transcript_is_refused() -> None:
    silent = Message(role=Role.USER, content=(AudioPart(speech(), RATE),))
    snapshot = ConversationSnapshot.from_turns((Turn(messages=(silent,)),))
    with pytest.raises(ValueError, match="transcript"):
        _partitioner().partition(snapshot)


@pytest.mark.parametrize("backend", ["mock", "mock_audio"])
def test_explain_runs_with_audio_players_end_to_end(backend: str) -> None:
    """Both mock backends score the rendered coalitions; efficiency holds."""
    registry = default_registry()
    registry.register(
        PluginGroup.PARTITIONS,
        "sgpa_segments",
        lambda context: _partitioner(),
        replace=True,
    )
    config = ExplainConfig.model_validate({
        "backend": {"kind": backend, "model_id": "stub"},
        "explanation": {
            "players": "sgpa_segments",
            "absence_policy": "delete",
            "archive": {"path": ""},
        },
    })
    output = ExplainRunner(config, registry=registry).explain_sync(_snapshot())
    assert output.player_set is not None
    assert [span.text for span in output.player_set.spans] == ["ab", "c"]
    assert sum(output.result.values) == pytest.approx(
        output.result.grand_value - output.result.base_value
    )


def test_mock_audio_hears_only_present_audio_players() -> None:
    """Silencing a word's samples drops exactly its heard token."""
    snapshot = _snapshot()
    players = _partitioner().partition(snapshot)
    backend = MockAudioBackend(model_id="stub")

    def heard(present: tuple[bool, bool]) -> list[str]:
        rendered = PadPolicy().apply(snapshot, players, CoalitionMask(present))
        text = asyncio.run(backend.generate(rendered, GenerationConfig())).text
        return text.split()[-2:]

    both, first, neither = (
        heard((True, True)),
        heard((True, False)),
        heard((False, False)),
    )
    assert both[0] != both[1]
    assert first[-1] == both[0]
    assert both[0] not in neither
    assert both[1] not in neither + first


class CountingCtc(FakeCtc):
    """FakeCtc that counts forward passes."""

    calls = 0

    def log_probs(self, waveform: np.ndarray) -> np.ndarray:
        type(self).calls += 1
        return super().log_probs(waveform)


def test_an_aligner_aligns_the_same_audio_once() -> None:
    """Replays align one prompt's audio for every arm and seed: 0.34 s per job."""
    CountingCtc.calls = 0
    aligner = SpectrogramGuidedAligner(CountingCtc())
    audio = AudioPart(speech(), RATE)
    first = aligner.align(["ab", "c"], audio)
    assert aligner.align(["ab", "c"], AudioPart(speech(), RATE)) == first
    assert CountingCtc.calls == 1
    aligner.align(["abc"], audio)
    assert CountingCtc.calls == 2


def test_a_full_alignment_cache_drops_its_oldest_entry(monkeypatch) -> None:
    from mllm_shap.alignment import sgpa

    monkeypatch.setattr(sgpa, "ALIGNMENT_CACHE_SIZE", 1)
    CountingCtc.calls = 0
    aligner = SpectrogramGuidedAligner(CountingCtc())
    audio = AudioPart(speech(), RATE)
    aligner.align(["ab", "c"], audio)
    aligner.align(["abc"], audio)
    aligner.align(["ab", "c"], audio)
    assert CountingCtc.calls == 3


def test_partitioners_with_the_same_options_share_one_aligner(monkeypatch) -> None:
    """Each run built its partitioner anew and reloaded the CTC model: 0.16 s."""
    from mllm_shap.alignment import partitions

    built = []
    monkeypatch.setattr(
        partitions, "Wav2Vec2Ctc", lambda *a: built.append(a) or FakeCtc()
    )
    partitions.default_aligner.cache_clear()
    first = SgpaSegmentPartitioner()._get_aligner()
    assert SgpaSegmentPartitioner()._get_aligner() is first
    assert len(built) == 1
    partitions.default_aligner.cache_clear()


def test_options_reach_the_default_aligner() -> None:
    """``plugin_options.sgpa_segments`` configures the Wav2Vec2 model lazily."""
    from mllm_shap.alignment.partitions import SgpaOptions

    options = SgpaOptions(model_id="m", revision="r", device="cpu", flux_weight=0.5)
    assert (options.model_id, options.revision, options.flux_weight) == ("m", "r", 0.5)
    assert (options.language, options.detect_min_confidence) == ("en", 0.9)
    assert options.detect_languages == []
    assert (options.edge_window_s, options.gap_pad_s, options.silence_ratio) == (
        0.08,
        0.04,
        0.5,
    )
    with pytest.raises(ValueError, match="greater than or equal"):
        SgpaOptions(energy_weight=-1.0)


def test_search_widths_reach_the_default_aligner(monkeypatch) -> None:
    from mllm_shap.alignment import partitions
    from mllm_shap.plugins.context import PluginContext

    monkeypatch.setattr(partitions, "Wav2Vec2Ctc", lambda *a: FakeCtc())
    partitions.default_aligner.cache_clear()
    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock", "model_id": "stub"},
        "explanation": {"players": "sgpa_segments"},
    })
    context = PluginContext(config=config, options={"gap_pad_s": 0.0})
    aligner = SgpaSegmentPartitioner(context)._get_aligner()
    partitions.default_aligner.cache_clear()
    assert aligner._gap_pad_s == 0.0


def _languages(*clip_languages: str | None, **options: object) -> list[str]:
    """Return the model language of every clip of a one-message-per-clip snapshot."""
    from mllm_shap.plugins.context import PluginContext

    heard: list[str] = []

    class English(FakeCtc):
        def log_probs(self, waveform: np.ndarray) -> np.ndarray:
            heard.append("eng")
            return super().log_probs(waveform)

    class Other(LanguageCtc):
        def log_probs(self, waveform: np.ndarray) -> np.ndarray:
            heard.append(self.language)
            return super().log_probs(waveform)

    messages = tuple(
        Message(
            role=Role.USER,
            content=(TextPart("ab c"), AudioPart(speech(), RATE, language)),
        )
        for language in clip_languages
    )
    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock", "model_id": "stub"},
        "explanation": {"players": "sgpa_segments"},
    })
    aligner = SpectrogramGuidedAligner(English(), language_model=Other)
    SgpaSegmentPartitioner(
        PluginContext(config=config, options=options), aligner=aligner
    ).partition(ConversationSnapshot.from_turns((Turn(messages=messages),)))
    return heard


def test_mixed_snapshot_aligns_each_clip_with_its_own_model() -> None:
    assert _languages(None, "fr", "pol") == ["eng", "fra", "pol"]


def test_the_clip_language_wins_over_the_option() -> None:
    assert _languages("en", None, language="spa") == ["eng", "spa"]


def test_auto_detects_each_clip_language_from_its_transcript(monkeypatch) -> None:
    """With the detector stubbed, ``auto`` uses its result per clip."""
    from mllm_shap.alignment import partitions

    monkeypatch.setattr(partitions, "detect_language", lambda *_: "fra")
    assert _languages(None, "en", language="auto") == ["fra", "eng"]


@pytest.mark.parametrize(
    ("transcript", "language"),
    [
        ("Peux-tu m'expliquer pourquoi le ciel est bleu ?", "fra"),
        ("Napisz krótki wiersz o morzu w nocy.", "pol"),
    ],
)
def test_detection_names_a_clear_transcript_language(
    transcript: str, language: str
) -> None:
    pytest.importorskip("lingua")
    from mllm_shap.alignment.partitions import detect_language

    assert detect_language(transcript, 0.9, "clip") == language


def test_detection_chooses_only_among_the_given_languages() -> None:
    pytest.importorskip("lingua")
    from mllm_shap.alignment.partitions import detect_language

    polish = "Napisz krótki wiersz o morzu w nocy."
    assert detect_language(polish, 0.0, "clip", ("en", "fra")) in {"eng", "fra"}


@pytest.mark.parametrize("languages", [("en", "zzz"), ("en", "xx")])
def test_detection_rejects_an_unknown_language_code(languages: tuple[str, ...]) -> None:
    pytest.importorskip("lingua")
    from mllm_shap.alignment.partitions import detect_language

    with pytest.raises(ValueError, match="language"):
        detect_language("hello there", 0.9, "clip", languages)


@pytest.mark.parametrize("transcript", ["taxi hotel", "le menu", "no sé", "Paris"])
def test_an_ambiguous_transcript_falls_back_to_english_with_a_warning(
    transcript: str, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("lingua")
    from mllm_shap.alignment.partitions import detect_language

    with caplog.at_level("WARNING"):
        assert detect_language(transcript, 0.9, "s:0:1 clip 0") == "eng"
    assert "s:0:1 clip 0" in caplog.text


def test_text_roles_add_word_players_of_text_messages() -> None:
    """Typed and spoken words are players of one run; only spoken ones have samples."""
    from mllm_shap.plugins.context import PluginContext

    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock", "model_id": "stub"},
        "explanation": {"players": "sgpa_segments"},
    })
    context = PluginContext(config=config, options={"text_roles": ["user"]})
    snapshot = _snapshot()
    players = SgpaSegmentPartitioner(
        context, aligner=SpectrogramGuidedAligner(FakeCtc())
    ).partition(snapshot)
    sid = snapshot.snapshot_id
    assert [span.text for span in players.spans] == ["What", "was", "said?", "ab", "c"]
    assert [span.samples is None for span in players.spans] == [True] * 3 + [False] * 2
    assert players.player_ids[:3] == (f"{sid}:0:0:0", f"{sid}:0:0:1", f"{sid}:0:0:2")


def test_text_roles_default_to_audio_players_only() -> None:
    players = _partitioner().partition(_snapshot())
    assert all(span.samples is not None for span in players.spans)


def _align_only() -> SgpaSegmentPartitioner:
    from mllm_shap.plugins.context import PluginContext

    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock_audio", "model_id": "stub"},
        "explanation": {"players": "sgpa_segments"},
    })
    context = PluginContext(config=config, options={"transcript": "align_only"})
    return SgpaSegmentPartitioner(context, aligner=SpectrogramGuidedAligner(FakeCtc()))


@pytest.mark.parametrize("policy", [DeletePolicy(), PadPolicy(), NeutralPolicy()])
def test_align_only_transcript_never_reaches_the_model(
    policy: DeletePolicy | PadPolicy | NeutralPolicy,
) -> None:
    """The transcript builds the players; every coalition sends audio only."""
    snapshot = _snapshot()
    players = _align_only().partition(snapshot)
    assert players.hidden_text == (1,)
    for present in ((True, True), (True, False), (False, False)):
        rendered = policy.apply(snapshot, players, CoalitionMask(present))
        question, spoken = rendered.turns[0].messages
        assert question.text == "What was said?"
        assert [type(part) for part in spoken.content] == [AudioPart]


def test_align_only_values_come_from_the_audio_alone() -> None:
    """With mock_audio each spoken word moves the answer only through its sound."""
    registry = default_registry()
    registry.register(
        PluginGroup.PARTITIONS,
        "sgpa_segments",
        lambda context: _align_only(),
        replace=True,
    )
    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock_audio", "model_id": "stub"},
        "explanation": {
            "players": "sgpa_segments",
            "absence_policy": "pad",
            "archive": {"path": ""},
        },
    })
    output = ExplainRunner(config, registry=registry).explain_sync(_snapshot())
    result = output.result
    assert all(value > 0.0 for value in result.values)
    assert sum(result.values) == pytest.approx(result.grand_value - result.base_value)


def _two_clips(*text: str) -> ConversationSnapshot:
    clip = AudioPart(speech(), RATE)
    parts = (
        (TextPart(text[0]), clip, clip)
        if len(text) == 1
        else (TextPart(text[0]), clip, TextPart(text[1]), clip)
    )
    message = Message(role=Role.USER, content=parts)
    return ConversationSnapshot.from_turns((Turn(messages=(message,)),))


@pytest.mark.parametrize("text", [("ab c. ab c.",), ("ab c", "ab c")])
def test_each_clip_is_aligned_to_its_own_sentence(text: tuple[str, ...]) -> None:
    """One sentence or one text part per clip: every clip gets its words."""
    players = _partitioner().partition(_two_clips(*text))
    assert [span.part for span in players.spans] == [0, 0, 1, 1]
    assert players.spans[0].samples == players.spans[2].samples
    assert players.player_ids[2].endswith(":2")


def test_clips_without_one_sentence_each_are_refused() -> None:
    with pytest.raises(ValueError, match="2 audio clips but 1 transcript"):
        _partitioner().partition(_two_clips("ab c"))
