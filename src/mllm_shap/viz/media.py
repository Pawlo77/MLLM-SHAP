"""Figure of generated media: the full answer above the best coalitions' answers.

@domain viz
@see [[knowledge/architecture/viz]]
@tested-by [[tests/viz/test_media.py]]
"""

import dataclasses
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, cast

import numpy as np

from ..alignment.io import decode_audio
from ..domain.generation import GenerationRecord
from ..masking.codec import MaskCodec
from ..runtime.archive import CoalitionRecord
from ..value.generation_records import generation_record_from_text
from ..value.speech import spoken_audio
from .style import SHAP_BLUE, TEXT_MUTED, _import_pyplot, apply_attribution_theme

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def plot_output_media(
    rows: Iterable[CoalitionRecord],
    score: Callable[[GenerationRecord, GenerationRecord], float],
    top_k: int = 3,
) -> "Figure":
    """Draw the spoken answer to the full input above the ``top_k`` closest ones.

    ``rows`` is :meth:`~mllm_shap.runtime.archive.RunArchive.history_lazy` of an open
    archive and ``score`` a value function's ``score``; coalitions are ranked by it.
    Each title gives the players present as 1, in player order, and the score.
    Needs the ``viz`` and ``audio`` extras.

    Raises:
        ValueError: If ``rows`` lacks the full input.
    """
    answers: dict[tuple[bool, ...], GenerationRecord] = {}
    for row in rows:
        record = dataclasses.replace(
            generation_record_from_text(row.generation_text),
            logprobs=row.logprobs,
            forced=dict(row.forced),
            media=row.media,
        )
        # The first row of a mask is its first draw.
        answers.setdefault(tuple(MaskCodec.unpack(row.mask)), record)
    full = next((mask for mask in answers if all(mask)), None)
    if full is None:
        msg = "rows lack the full input's answer"
        raise ValueError(msg)
    base = answers.pop(full)
    scored = [(score(base, answer), mask) for mask, answer in answers.items()]
    best = sorted(scored, reverse=True)[:top_k]

    plt = _import_pyplot()
    apply_attribution_theme()
    panels = [("full input", base, TEXT_MUTED)]
    for value, mask in best:
        bits = "".join("1" if present else "0" for present in mask)
        panels.append((f"{bits}: {value:.4g}", answers[mask], SHAP_BLUE))
    figure, axes = plt.subplots(
        len(panels),
        1,
        figsize=(10, 1.4 * len(panels) + 0.6),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for axis, (title, answer, colour) in zip(axes[:, 0], panels, strict=True):
        audio = spoken_audio(answer, "plot_output_media")
        waveform, rate = decode_audio(audio.data())
        axis.plot(
            np.arange(len(waveform)) / rate, waveform, color=colour, linewidth=0.6
        )
        axis.set_title(title, loc="left", fontsize=10)
        axis.set_ylabel("amplitude")
    axes[-1, 0].set_xlabel("time (s)")
    figure.tight_layout()
    return cast("Figure", figure)
