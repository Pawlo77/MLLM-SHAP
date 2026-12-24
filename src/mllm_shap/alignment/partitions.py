"""Audio partitions: ``sgpa_segments`` and ``uniform_segments``.

One player per spoken word, or one per equal-duration piece (the matched control).

@domain alignment
@see [[knowledge/architecture/alignment]]
@tested-by [[tests/alignment/test_sgpa_players.py]]
"""

import functools
import logging
import re
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import Field

from ..domain.conversation import AudioPart, ConversationSnapshot, Message, TextPart
from ..domain.enums import RoleName
from ..domain.players import PlayerSet, PlayerSpan
from ..masking.partitions import sentence_bounds, snapped_edges
from ..protocols.plugin import PluginOptions
from .io import decode_audio, require
from .sgpa import (
    DEFAULT_MODEL,
    EDGE_WINDOW_S,
    GAP_PAD_S,
    SILENCE_RATIO,
    MmsCtc,
    SpectrogramGuidedAligner,
    Wav2Vec2Ctc,
    _iso639_3,
)

if TYPE_CHECKING:
    from ..plugins.context import PluginContext

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\S+")


def clip_transcripts(message: Message, clips: int) -> list[tuple[int, int]]:
    """Return the range of ``message.text`` each of ``clips`` audio clips speaks.

    One clip speaks the whole text; several speak one non-empty text part each
    when the counts match, else one sentence each. Without text every clip has an
    empty range.

    Raises:
        ValueError: If neither the text parts nor the sentences match the clips.
    """
    if clips == 1 or not message.text:
        return [(0, len(message.text))] * clips
    parts = [p.text for p in message.content if isinstance(p, TextPart) and p.text]
    if len(parts) == clips:
        bounds, cursor = [], 0
        for part in parts:
            bounds.append((cursor, cursor + len(part)))
            cursor += len(part) + 1  # Message.text joins parts with one space
        return bounds
    sentences = sentence_bounds(message.text)
    if len(sentences) == clips:
        return sentences
    msg = (
        f"{clips} audio clips but {len(sentences)} transcript sentences; give each "
        "clip its own text part or join the clips"
    )
    raise ValueError(msg)


def _clip_words(
    message: Message, clips: list[AudioPart]
) -> list[tuple[int, AudioPart, int, list[re.Match[str]], int]]:
    """Return ``(part, clip, first word index, words, end of text)`` per clip."""
    words = list(_TOKEN_RE.finditer(message.text))
    result = []
    for part, ((start, end), clip) in enumerate(
        zip(clip_transcripts(message, len(clips)), clips, strict=True)
    ):
        own = [w for w in words if start <= w.start() < end]
        first = words.index(own[0]) if own else len(words)
        result.append((part, clip, first, own, end))
    return result


class SgpaOptions(PluginOptions):
    """Options of the ``sgpa_segments`` partition."""

    model_id: str = DEFAULT_MODEL
    """Hugging Face id of the Wav2Vec2 CTC model of English speech."""

    revision: str | None = None
    """Hub commit of ``model_id``; pin it for reproducible players. Other languages
    use ``MMS_MODEL`` at ``MMS_REVISION``."""

    language: str = "en"
    """Language of every clip without its own ``AudioPart.language``: an ISO 639-1 or
    639-3 code, or ``auto`` to detect it from the clip's transcript. Other languages
    than English use the multilingual ``MMS_MODEL``."""

    detect_min_confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    """Least detection confidence ``auto`` accepts; below it a clip is English and a
    warning names it."""

    detect_languages: list[str] = Field(default_factory=list)
    """Languages ``auto`` chooses from: at least two ISO 639-1 or 639-3 codes; none
    means every language ``MMS_MODEL`` can spell. Fewer candidates make short
    transcripts surer."""

    device: str = "cpu"
    """Torch device the model runs on."""

    energy_weight: float = Field(default=0.8, ge=0.0)
    """Weight of RMS energy in the boundary cost."""

    flux_weight: float = Field(default=0.2, ge=0.0)
    """Weight of spectral flux in the boundary cost."""

    edge_window_s: float = Field(default=EDGE_WINDOW_S, ge=0.0)
    """Search half-width around the first and last edge, in seconds."""

    gap_pad_s: float = Field(default=GAP_PAD_S, ge=0.0)
    """Extra search width on each side of a gap between words, in seconds."""

    silence_ratio: float = Field(default=SILENCE_RATIO, ge=0.0)
    """A cut needs RMS at most this share of its search window's mean RMS."""

    text_roles: list[RoleName] = Field(default_factory=list)
    """Roles whose text-only messages also give one player per word, so typed and
    spoken words are explained in one run; none by default."""

    transcript: Literal["send", "align_only"] = "send"
    """``send`` gives the model each audio message's transcript with its audio;
    ``align_only`` uses the transcript to build the players and sends audio only,
    so values reflect what the model hears, not what it reads."""


class SgpaSegmentPartitioner:
    """Make each spellable word of every audio message's transcript a player.

    A message qualifies when it has an :class:`~mllm_shap.AudioPart` and text: the
    text is the transcript the audio is aligned to. Each player's span covers the
    word in the text and, through ``samples``, its stretch of audio, so absence
    policies mask both. Text-only messages give word players when their role is in
    ``text_roles`` and no players otherwise.
    """

    options_model: ClassVar[type[PluginOptions]] = SgpaOptions
    """Options accepted from ``explanation.plugin_options``."""

    def __init__(
        self,
        context: "PluginContext | None" = None,
        aligner: SpectrogramGuidedAligner | None = None,
    ) -> None:
        """Use ``aligner``, or build one from the options on first use."""
        options = SgpaOptions()
        if context is not None:
            options = SgpaOptions.model_validate(context.options)
        self._options = options
        self._aligner = aligner

    @property
    def name(self) -> str:
        """Return the registered partition identifier."""
        return "sgpa_segments"

    def partition(self, snapshot: ConversationSnapshot) -> PlayerSet:
        """Align every audio message and return its words as players.

        Raises:
            ValueError: If no message has audio, or an audio message has no
                transcript text.
        """
        ids: list[str] = []
        spans: list[PlayerSpan] = []
        hidden: list[int] = []
        message_index = 0
        for turn_index, turn in enumerate(snapshot.turns):
            for local_index, message in enumerate(turn.messages):
                prefix = f"{snapshot.snapshot_id}:{turn_index}:{local_index}"
                for token_index, span in self._players(message, message_index, prefix):
                    ids.append(f"{prefix}:{token_index}")
                    spans.append(span)
                if self._options.transcript == "align_only" and any(
                    isinstance(part, AudioPart) for part in message.content
                ):
                    hidden.append(message_index)
                message_index += 1
        if not ids:
            msg = "sgpa_segments needs a message with an AudioPart and its transcript"
            raise ValueError(msg)
        return PlayerSet(
            player_ids=tuple(ids), spans=tuple(spans), hidden_text=tuple(hidden)
        )

    def _players(
        self, message: Message, message_index: int, prefix: str
    ) -> list[tuple[int, PlayerSpan]]:
        clips = [p for p in message.content if isinstance(p, AudioPart)]
        if not clips:
            if message.role.value not in self._options.text_roles:
                return []
            return [
                (
                    index,
                    PlayerSpan(
                        message_index, w.start(), w.end(), w.group(), message.speaker
                    ),
                )
                for index, w in enumerate(_TOKEN_RE.finditer(message.text))
            ]
        players: list[tuple[int, PlayerSpan]] = []
        for part, clip, first, words, _ in _clip_words(message, clips):
            if not words:
                msg = "an audio message needs its transcript as text for sgpa_segments"
                raise ValueError(msg)
            tokens = [w.group() for w in words]
            language = clip.language or self._options.language
            if language == "auto":
                language = detect_language(
                    " ".join(tokens),
                    self._options.detect_min_confidence,
                    f"{prefix} clip {part}",
                    tuple(self._options.detect_languages),
                )
            segments = self._get_aligner().align(tokens, clip, language=language)
            players.extend(
                (
                    first + segment.token_index,
                    PlayerSpan(
                        message_index=message_index,
                        start=words[segment.token_index].start(),
                        end=words[segment.token_index].end(),
                        text=segment.token,
                        speaker=message.speaker,
                        samples=(segment.start_sample, segment.end_sample),
                        part=part,
                    ),
                )
                for segment in segments
            )
        return players

    def _get_aligner(self) -> SpectrogramGuidedAligner:
        if self._aligner is None:
            options = self._options
            self._aligner = default_aligner(
                options.model_id,
                options.revision,
                options.device,
                options.energy_weight,
                options.flux_weight,
                options.edge_window_s,
                options.gap_pad_s,
                options.silence_ratio,
            )
        return self._aligner


@functools.lru_cache(maxsize=4)
def default_aligner(
    model_id: str,
    revision: str | None,
    device: str,
    energy_weight: float,
    flux_weight: float,
    edge_window_s: float,
    gap_pad_s: float,
    silence_ratio: float,
) -> SpectrogramGuidedAligner:
    """One aligner per model and settings in a process, with its models and cache."""
    return SpectrogramGuidedAligner(
        Wav2Vec2Ctc(model_id, revision, device),
        energy_weight,
        flux_weight,
        edge_window_s=edge_window_s,
        gap_pad_s=gap_pad_s,
        silence_ratio=silence_ratio,
        language_model=functools.partial(MmsCtc, device=device),
    )


_NO_MMS_VOCABULARY = (
    "AZERBAIJANI",
    "CHINESE",
    "MALAY",
    "SERBIAN",
    "SOTHO",
    "SWAHILI",
    "TSWANA",
    "URDU",
)
"""``lingua`` languages whose ISO 639-3 code has no vocabulary in ``MMS_MODEL``."""


@functools.cache
def _language_detector(languages: tuple[str, ...]) -> Any:
    """Detector over ``languages``, or every language ``MMS_MODEL`` can spell.

    Raises:
        ValueError: If a code is not a language ``lingua`` knows.
    """
    lingua = require("lingua")
    if not languages:
        missing = [getattr(lingua.Language, name) for name in _NO_MMS_VOCABULARY]
        builder = lingua.LanguageDetectorBuilder.from_all_languages_without(*missing)
        return builder.build()
    codes = {_iso639_3(code) for code in languages}
    chosen = [
        language
        for language in lingua.Language.all()
        if language.iso_code_639_3.name.lower() in codes
    ]
    if unknown := codes - {c.iso_code_639_3.name.lower() for c in chosen}:
        msg = f"detect_languages: lingua does not know {sorted(unknown)}"
        raise ValueError(msg)
    return lingua.LanguageDetectorBuilder.from_languages(*chosen).build()


def detect_language(
    transcript: str,
    min_confidence: float,
    clip: str,
    languages: tuple[str, ...] = (),
) -> str:
    """Return the ISO 639-3 code of ``transcript``'s most likely language.

    Only ``languages`` are candidates when given. Below ``min_confidence`` the clip
    is English (``eng``) and a warning names ``clip``, so a short or mixed transcript
    never picks a wrong model silently.
    """
    detector = _language_detector(languages)
    best = detector.compute_language_confidence_values(transcript)[0]
    if best.value < min_confidence:
        logger.warning(
            "%s: transcript language unsure (%s at %.2f, below %.2f); aligned as "
            "English",
            clip,
            best.language.name.lower(),
            best.value,
            min_confidence,
        )
        return "eng"
    return str(best.language.iso_code_639_3.name.lower())


class UniformOptions(PluginOptions):
    """Options of the ``uniform_segments`` partition."""

    segments: int | None = Field(default=None, ge=1)
    """Players per audio message; the word count of its transcript when ``None``."""

    frame_ms: float = Field(default=20.0, gt=0.0)
    """Frame length in milliseconds; segment boundaries sit on whole frames."""


class UniformSegmentPartitioner:
    """Cut every audio message into equal-duration segments, one player each.

    The control of ``sgpa_segments``: with the transcript's word count as the
    default ``segments`` both make the same number of players, but these ignore
    where words are. Boundaries sit on whole ``frame_ms`` frames. The transcript is
    never sent (``PlayerSet.hidden_text``), so values reflect what the model hears;
    segment ``i`` takes word ``i`` as its text anchor.
    """

    options_model: ClassVar[type[PluginOptions]] = UniformOptions
    """Options accepted from ``explanation.plugin_options``."""

    def __init__(self, context: "PluginContext | None" = None) -> None:
        """Read the options from ``context`` when given."""
        self._options = UniformOptions()
        if context is not None:
            self._options = UniformOptions.model_validate(context.options)

    @property
    def name(self) -> str:
        """Return the registered partition identifier."""
        return "uniform_segments"

    def partition(self, snapshot: ConversationSnapshot) -> PlayerSet:
        """Return the segments of every audio message as players.

        Raises:
            ValueError: If no message has audio, an audio message has neither a
                transcript nor ``segments``, or the audio has fewer frames than
                segments.
        """
        ids: list[str] = []
        spans: list[PlayerSpan] = []
        hidden: list[int] = []
        message_index = 0
        for turn_index, turn in enumerate(snapshot.turns):
            for local_index, message in enumerate(turn.messages):
                clips = [p for p in message.content if isinstance(p, AudioPart)]
                if clips:
                    prefix = f"{snapshot.snapshot_id}:{turn_index}:{local_index}"
                    for index, span in enumerate(
                        self._segments(message, clips, message_index)
                    ):
                        ids.append(f"{prefix}:{index}")
                        spans.append(span)
                    hidden.append(message_index)
                message_index += 1
        if not ids:
            msg = "uniform_segments needs a message with an AudioPart"
            raise ValueError(msg)
        return PlayerSet(
            player_ids=tuple(ids), spans=tuple(spans), hidden_text=tuple(hidden)
        )

    def _segments(
        self, message: Message, clips: list[AudioPart], message_index: int
    ) -> list[PlayerSpan]:
        spans: list[PlayerSpan] = []
        for part, clip, _, words, end_of_text in _clip_words(message, clips):
            count = self._options.segments or len(words)
            if count == 0:
                msg = "an audio message needs a transcript or the segments option"
                raise ValueError(msg)
            waveform, rate = decode_audio(clip.data())
            grid = max(1, round(rate * self._options.frame_ms / 1000.0))
            edges = snapped_edges(
                len(waveform), count, grid, "segments", "frames of the audio"
            )
            spans.extend(
                PlayerSpan(
                    message_index=message_index,
                    start=words[i].start() if i < len(words) else end_of_text,
                    end=words[i].end() if i < len(words) else end_of_text,
                    text=words[i].group() if i < len(words) else "",
                    speaker=message.speaker,
                    label=f"{1000 * edges[i] // rate}-{1000 * edges[i + 1] // rate} ms",
                    samples=(edges[i], edges[i + 1]),
                    part=part,
                )
                for i in range(count)
            )
        return spans
