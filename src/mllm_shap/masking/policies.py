"""Absence policies for rendering masked conversation snapshots.

@domain masking
@see [[knowledge/architecture/masking]]
@tested-by [[tests/masking/test_policies.py]]
"""

from typing import TYPE_CHECKING, ClassVar

from ..domain.coalition import CoalitionMask
from ..domain.conversation import ConversationSnapshot
from ..domain.players import PlayerSet, PlayerSpan
from ..protocols.plugin import PluginOptions
from .audio import hide_text, render_audio
from .image import ImageFill, render_images
from .tokens import render_spans

if TYPE_CHECKING:
    from ..plugins.context import PluginContext


def _require_spans(players: PlayerSet, mask: CoalitionMask) -> tuple[PlayerSpan, ...]:
    mask.validate_against(players)
    if not players.spans:
        msg = "player set has no spans; build it with a partitioner"
        raise ValueError(msg)
    return players.spans


def _render_media(
    rendered: ConversationSnapshot,
    players: PlayerSet,
    mask: CoalitionMask,
    image_fill: ImageFill | None,
) -> ConversationSnapshot:
    """Edit absent audio and image players, then hide alignment-only transcripts.

    ``image_fill=None`` is ``delete``: audio is cut and whole images dropped;
    otherwise audio is silenced and image regions painted with ``image_fill``.
    """
    cut = image_fill is None
    audio = render_audio(rendered, players.spans, mask.present, cut=cut)
    images = render_images(audio, players.spans, mask.present, image_fill)
    return hide_text(images, players.hidden_text)


class PadOptions(PluginOptions):
    """Options of the ``pad`` absence policy."""

    placeholder: str = "[MASK]"
    """Placeholder text inserted for absent players."""

    image_fill: ImageFill = "grey"
    """What absent image regions show (``image`` extra)."""


class NeutralOptions(PluginOptions):
    """Options of the ``neutral`` absence policy."""

    fill_char: str = "_"
    """Single character repeated to match each absent player's length."""

    image_fill: ImageFill = "grey"
    """What absent image regions show (``image`` extra)."""


class DeletePolicy:
    """Remove absent players from the rendered conversation."""

    options_model: ClassVar[type[PluginOptions]] = PluginOptions
    """Accepts no ``explanation.plugin_options``."""

    def __init__(self, context: "PluginContext | None" = None) -> None:
        """Accept the plugin context; this plugin reads no settings from it."""
        _ = context

    @property
    def name(self) -> str:
        """Return the registered absence-policy identifier."""
        return "delete"

    def apply(
        self,
        snapshot: ConversationSnapshot,
        players: PlayerSet,
        mask: CoalitionMask,
    ) -> ConversationSnapshot:
        """Drop absent players (text, and audio samples) keeping the message structure.

        The empty coalition keeps every message with empty player text (v(empty)).
        """
        spans = _require_spans(players, mask)
        rendered = render_spans(
            snapshot,
            spans,
            [
                span.text if present else None
                for span, present in zip(spans, mask.present, strict=True)
            ],
        )
        return _render_media(rendered, players, mask, image_fill=None)


class PadPolicy:
    """Replace absent players with a fixed mask placeholder."""

    options_model: ClassVar[type[PluginOptions]] = PadOptions
    """Options accepted from ``explanation.plugin_options``."""

    def __init__(
        self,
        context: "PluginContext | None" = None,
        placeholder: str = "[MASK]",
        image_fill: ImageFill = "grey",
    ) -> None:
        """Set the placeholder and image fill; options in ``context`` override them."""
        if context is not None:
            placeholder = context.option("placeholder", placeholder)
            image_fill = context.option("image_fill", image_fill)
        self.placeholder = placeholder
        """Placeholder text inserted for absent players."""
        self.image_fill: ImageFill = image_fill
        """What absent image regions show."""

    @property
    def name(self) -> str:
        """Return the registered absence-policy identifier."""
        return "pad"

    def apply(
        self,
        snapshot: ConversationSnapshot,
        players: PlayerSet,
        mask: CoalitionMask,
    ) -> ConversationSnapshot:
        """Substitute absent players with :attr:`placeholder`; silence their audio."""
        spans = _require_spans(players, mask)
        rendered = render_spans(
            snapshot,
            spans,
            [
                span.text if present else self.placeholder
                for span, present in zip(spans, mask.present, strict=True)
            ],
        )
        return _render_media(rendered, players, mask, self.image_fill)


class NeutralPolicy:
    """Replace absent players with neutral fillers that preserve their width."""

    options_model: ClassVar[type[PluginOptions]] = NeutralOptions
    """Options accepted from ``explanation.plugin_options``."""

    def __init__(
        self,
        context: "PluginContext | None" = None,
        fill_char: str = "_",
        image_fill: ImageFill = "grey",
    ) -> None:
        """Set the filler and image fill; options in ``context`` override them."""
        if context is not None:
            fill_char = context.option("fill_char", fill_char)
            image_fill = context.option("image_fill", image_fill)
        self.fill_char = fill_char
        """Single character repeated to match each absent player's length."""
        self.image_fill: ImageFill = image_fill
        """What absent image regions show."""

    @property
    def name(self) -> str:
        """Return the registered absence-policy identifier."""
        return "neutral"

    def apply(
        self,
        snapshot: ConversationSnapshot,
        players: PlayerSet,
        mask: CoalitionMask,
    ) -> ConversationSnapshot:
        """Substitute width-matched fillers for absent players; silence their audio."""
        if len(self.fill_char) != 1:
            msg = "fill_char must be exactly one character"
            raise ValueError(msg)
        spans = _require_spans(players, mask)
        rendered = render_spans(
            snapshot,
            spans,
            [
                span.text if present else self.fill_char * len(span.text)
                for span, present in zip(spans, mask.present, strict=True)
            ],
        )
        return _render_media(rendered, players, mask, self.image_fill)
