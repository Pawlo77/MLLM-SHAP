"""Audio partitions: ``sgpa_segments`` and ``uniform_segments``.

One player per spoken word, or one per equal-duration piece (the matched control).

@domain alignment
@see [[knowledge/architecture/alignment]]
@tested-by [[tests/alignment/test_sgpa_players.py]]
"""

import re
from typing import TYPE_CHECKING, ClassVar, Literal

import numpy as np
from pydantic import Field

from ..domain.conversation import (
    AudioPart,
    ConversationSnapshot,
    ImagePart,
    Message,
    TextPart,
)
from ..domain.enums import RoleName
from ..domain.players import PlayerSet, PlayerSpan
from ..masking.partitions import sentence_bounds
from ..protocols.plugin import PluginOptions
from .io import decode_audio, decode_image
from .sgpa import DEFAULT_MODEL, SpectrogramGuidedAligner, Wav2Vec2Ctc

if TYPE_CHECKING:
    from ..plugins.context import PluginContext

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


def snapped_edges(
    length: int, count: int, grid: int, what: str, steps_of: str
) -> list[int]:
    """Return ``count + 1`` edges cutting ``length`` into near-equal ``grid`` pieces.

    The last piece also takes the remainder below one ``grid`` step.

    Raises:
        ValueError: If ``length`` holds fewer than ``count`` grid steps.
    """
    steps = length // grid
    if count > steps:
        msg = f"{count} {what} need more than the {steps} {steps_of}"
        raise ValueError(msg)
    return [round(k * steps / count) * grid for k in range(count)] + [length]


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
    """Hugging Face id of the Wav2Vec2 CTC model."""

    revision: str | None = None
    """Hub commit to load; pin it for reproducible players."""

    device: str = "cpu"
    """Torch device the model runs on."""

    energy_weight: float = Field(default=0.8, ge=0.0)
    """Weight of RMS energy in the boundary cost."""

    flux_weight: float = Field(default=0.2, ge=0.0)
    """Weight of spectral flux in the boundary cost."""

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
                for token_index, span in self._players(message, message_index):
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
        self, message: Message, message_index: int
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
            segments = self._get_aligner().align([w.group() for w in words], clip)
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
            model = Wav2Vec2Ctc(options.model_id, options.revision, options.device)
            self._aligner = SpectrogramGuidedAligner(
                model, options.energy_weight, options.flux_weight
            )
        return self._aligner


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


Box = tuple[int, int, int, int]
"""Pixel box ``(left, top, right, bottom)``, right and bottom exclusive."""


class ImageGridOptions(PluginOptions):
    """Options of the ``image_grid`` partition."""

    rows: int = Field(default=2, ge=1)
    """Grid rows per image."""

    cols: int = Field(default=3, ge=1)
    """Grid columns per image."""

    snap_px: int = Field(default=28, ge=1)
    """Pixel step cell edges sit on: the processor's patch size times its merge
    (28 for Qwen2.5-VL, 32 for Qwen3-Omni), so cells may differ in size."""

    question: bool = False
    """Also make each word of a message with an image a player."""


class ImageBoxOptions(PluginOptions):
    """Options of the ``image_boxes`` partition."""

    boxes: dict[str, list[list[int]]] = Field(min_length=1)
    """Boxes ``[left, top, right, bottom]`` of each category in the first image."""

    background: bool = True
    """Add one player for the pixels no box covers."""

    question: bool = False
    """Also make each word of the image's message a player."""


class ImageGridPartitioner:
    """Cut every image into a grid of cells, one player each.

    Each player's span carries its cell as ``region`` and its image as ``part``;
    ids are ``{snapshot_id}:{turn}:{message}:i{part}:{row}:{col}``, and question
    words get ``...:w{token}``.
    """

    options_model: ClassVar[type[PluginOptions]] = ImageGridOptions
    """Options accepted from ``explanation.plugin_options``."""

    def __init__(self, context: "PluginContext | None" = None) -> None:
        """Read the options from ``context`` when given."""
        self._options = ImageGridOptions()
        if context is not None:
            self._options = ImageGridOptions.model_validate(context.options)

    @property
    def name(self) -> str:
        """Return the registered partition identifier."""
        return "image_grid"

    def partition(self, snapshot: ConversationSnapshot) -> PlayerSet:
        """Return the grid cells of every image (and question words) as players.

        Raises:
            ValueError: If no message has an image, or an image has fewer
                ``snap_px`` steps than rows or columns.
        """
        options = self._options
        ids: list[str] = []
        spans: list[PlayerSpan] = []
        for prefix, index, message, images in _image_messages(snapshot):
            if options.question:
                _add_words(ids, spans, prefix, index, message)
            for part, image in enumerate(images):
                height, width = decode_image(image.data()).shape[:2]
                step = f"{options.snap_px} px steps of the image"
                xs = snapped_edges(
                    width, options.cols, options.snap_px, "columns", f"{step} width"
                )
                ys = snapped_edges(
                    height, options.rows, options.snap_px, "rows", f"{step} height"
                )
                name = f"image {part + 1} " if len(images) > 1 else ""
                for row in range(options.rows):
                    for col in range(options.cols):
                        ids.append(f"{prefix}:i{part}:{row}:{col}")
                        box = (xs[col], ys[row], xs[col + 1], ys[row + 1])
                        label = f"{name}r{row + 1}c{col + 1}"
                        spans.append(_image_span(index, message, label, (box,), part))
        if not ids:
            msg = "image_grid needs a message with an ImagePart"
            raise ValueError(msg)
        return PlayerSet(player_ids=tuple(ids), spans=tuple(spans))


class ImageBoxPartitioner:
    """Make each box category of the first image a player, plus the background.

    A category covers the union of its boxes; where categories overlap, the one
    with the smaller area wins, so every pixel belongs to exactly one player.
    Ids are ``{snapshot_id}:{turn}:{message}:i0:{category}``.
    """

    options_model: ClassVar[type[PluginOptions]] = ImageBoxOptions
    """Options accepted from ``explanation.plugin_options``."""

    def __init__(self, context: "PluginContext | None" = None) -> None:
        """Read the required ``boxes`` option from ``context``."""
        options = {} if context is None else dict(context.options)
        self._options = ImageBoxOptions.model_validate(options)

    @property
    def name(self) -> str:
        """Return the registered partition identifier."""
        return "image_boxes"

    def partition(self, snapshot: ConversationSnapshot) -> PlayerSet:
        """Return one player per category (and the background) of the first image.

        Raises:
            ValueError: If no message has an image, or a box has bad corners.
        """
        found = next(iter(_image_messages(snapshot)), None)
        if found is None:
            msg = "image_boxes needs a message with an ImagePart"
            raise ValueError(msg)
        prefix, index, message, images = found
        ids: list[str] = []
        spans: list[PlayerSpan] = []
        if self._options.question:
            _add_words(ids, spans, prefix, index, message)
        height, width = decode_image(images[0].data()).shape[:2]
        regions = _box_regions(self._options.boxes, width, height)
        if not self._options.background:
            regions.pop("background")
        for name, region in regions.items():
            ids.append(f"{prefix}:i0:{name}")
            spans.append(_image_span(index, message, name, region, 0))
        return PlayerSet(player_ids=tuple(ids), spans=tuple(spans))


def _image_messages(
    snapshot: ConversationSnapshot,
) -> list[tuple[str, int, Message, list[ImagePart]]]:
    """Return ``(id prefix, message index, message, images)`` per image message."""
    found = []
    message_index = 0
    for turn_index, turn in enumerate(snapshot.turns):
        for local_index, message in enumerate(turn.messages):
            images = [p for p in message.content if isinstance(p, ImagePart)]
            if images:
                prefix = f"{snapshot.snapshot_id}:{turn_index}:{local_index}"
                found.append((prefix, message_index, message, images))
            message_index += 1
    return found


def _add_words(
    ids: list[str], spans: list[PlayerSpan], prefix: str, index: int, message: Message
) -> None:
    for token, word in enumerate(_TOKEN_RE.finditer(message.text)):
        ids.append(f"{prefix}:w{token}")
        spans.append(
            PlayerSpan(index, word.start(), word.end(), word.group(), message.speaker)
        )


def _image_span(
    index: int, message: Message, label: str, region: tuple[Box, ...], part: int
) -> PlayerSpan:
    return PlayerSpan(
        message_index=index,
        start=0,
        end=0,
        text="",
        speaker=message.speaker,
        label=label,
        region=region,
        part=part,
    )


def _box_regions(
    boxes: dict[str, list[list[int]]], width: int, height: int
) -> dict[str, tuple[Box, ...]]:
    """Return each category's disjoint boxes, sorted by name, then ``background``.

    Raises:
        ValueError: If a box does not have four corners with left < right and
            top < bottom.
    """
    clipped: dict[str, list[Box]] = {}
    for name, corners in boxes.items():
        clipped[name] = []
        for box in corners:
            if len(box) != 4 or not (box[0] < box[2] and box[1] < box[3]):
                msg = (
                    f"box {box} of {name!r} needs [left, top, right, bottom] "
                    "with left < right and top < bottom"
                )
                raise ValueError(msg)
            left, top = min(max(box[0], 0), width), min(max(box[1], 0), height)
            right, bottom = min(max(box[2], 0), width), min(max(box[3], 0), height)
            clipped[name].append((left, top, right, bottom))
    xs = sorted({
        0,
        width,
        *(b[i] for bs in clipped.values() for b in bs for i in (0, 2)),
    })
    ys = sorted({
        0,
        height,
        *(b[i] for bs in clipped.values() for b in bs for i in (1, 3)),
    })
    area = np.outer(np.diff(ys), np.diff(xs))
    cover = {}
    for name, rects in clipped.items():
        cells = np.zeros(area.shape, dtype=bool)
        for left, top, right, bottom in rects:
            cells[
                ys.index(top) : ys.index(bottom), xs.index(left) : xs.index(right)
            ] = True
        cover[name] = cells
    owner = np.full(area.shape, "", dtype=object)
    for name in sorted(cover, key=lambda n: (int(area[cover[n]].sum()), n)):
        owner[(owner == "") & cover[name]] = name
    names = [*sorted(cover), "background"]
    return {
        name: _merged_boxes(owner == ("" if name == "background" else name), xs, ys)
        for name in names
    }


def _merged_boxes(cells: np.ndarray, xs: list[int], ys: list[int]) -> tuple[Box, ...]:
    """Return the cells marked in ``cells`` as boxes, adjacent cells of a row merged."""
    boxes: list[Box] = []
    for row in range(cells.shape[0]):
        col = 0
        while col < cells.shape[1]:
            if not cells[row, col]:
                col += 1
                continue
            start = col
            while col < cells.shape[1] and cells[row, col]:
                col += 1
            boxes.append((xs[start], ys[row], xs[col], ys[row + 1]))
    return tuple(boxes)
