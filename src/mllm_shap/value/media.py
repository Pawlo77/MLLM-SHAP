"""Model-free value function on generated media, for tests and demos.

@domain value
@see [[knowledge/architecture/value]]
@tested-by [[tests/backends/test_mock_media_out.py]]
"""

from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numpy.typing import NDArray

from ..alignment.io import decode_audio
from ..protocols.backend import GenerationResult
from ..protocols.plugin import PluginOptions
from ..protocols.value import ValueInfo
from .speech import spoken_audio

if TYPE_CHECKING:
    from ..plugins.context import PluginContext

VOICED = 0.01
"""Absolute amplitude (of full scale 1) above which a sample is voiced."""


class MediaAgreementValue:
    """Count the samples voiced in both spoken answers.

    It compares when the answers sound and ignores what they say, so it suits
    ``mock_media_out``, whose exact values it makes known in closed form.
    """

    options_model: ClassVar[type[PluginOptions]] = PluginOptions
    """Accepts no ``explanation.plugin_options``."""

    info: ClassVar[ValueInfo] = ValueInfo(
        value_range=(0.0, float("inf")), reads_base=True, needs=("audio",)
    )

    def __init__(self, context: "PluginContext | None" = None) -> None:
        """Accept the plugin context; this plugin reads no settings from it."""
        _ = context

    @property
    def name(self) -> str:
        """Return the registered value-function identifier."""
        return "media_agreement"

    def score(self, base: GenerationResult, candidate: GenerationResult) -> float:
        """Return the number of samples voiced in both answers."""
        reference, heard = self._voiced(base), self._voiced(candidate)
        length = min(len(reference), len(heard))
        return float(np.count_nonzero(reference[:length] & heard[:length]))

    def _voiced(self, result: GenerationResult) -> NDArray[np.bool_]:
        waveform, _ = decode_audio(spoken_audio(result, self.name).data())
        return np.abs(waveform) > VOICED
