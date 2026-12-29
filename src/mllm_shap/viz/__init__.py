"""Token attribution visualization plugins.

@domain viz
@see [[knowledge/architecture/viz]]
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .audio import plot_audio_segments
    from .conversation import plot_conversation, render_conversation_html
    from .image import plot_image_players
    from .media import plot_output_media
    from .render import (
        display_attribution_html,
        render_attribution,
        render_attribution_html,
    )

__all__ = [
    "display_attribution_html",
    "plot_audio_segments",
    "plot_conversation",
    "plot_image_players",
    "plot_output_media",
    "render_attribution",
    "render_attribution_html",
    "render_conversation_html",
]


def __getattr__(name: str) -> object:
    # ``render`` imports the pipeline; loading it lazily lets the plugin registry
    # import the renderer classes without an import cycle.
    if name == "plot_audio_segments":
        from . import audio

        return audio.plot_audio_segments
    if name == "plot_image_players":
        from . import image

        return image.plot_image_players
    if name == "plot_output_media":
        from . import media

        return media.plot_output_media
    if name in {"plot_conversation", "render_conversation_html"}:
        from . import conversation

        return getattr(conversation, name)
    if name in __all__:
        from . import render

        return getattr(render, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
