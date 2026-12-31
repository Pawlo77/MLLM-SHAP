"""Deterministic mock backend that speaks its answer.

@domain backends
@see [[knowledge/architecture/backends]]
@tested-by [[tests/backends/test_mock_media_out.py]]
"""

import dataclasses

import numpy as np
from numpy.typing import NDArray

from ...alignment.io import encode_wav
from ...domain.config import GenerationConfig
from ...domain.conversation import ConversationSnapshot
from ...domain.generation import GenerationRecord, OutputMedia
from ...value.generation_records import generation_record_from_text, stable_token_id
from .._chat import message_chat_text
from .backend import MockBackend

RATE = 8_000
"""Sample rate of the spoken answers."""

SLOTS = 256
"""Slots of an answer; a word's text picks its slot, so few words rarely share one."""

SLOT_SAMPLES = 32
"""Longest tone, in samples."""


class MockMediaOutBackend(MockBackend):
    """Repeat the prompt's words, and with ``output: audio`` voice each as a tone.

    A word always sounds in the same slot, for :func:`tone_samples` samples, whatever
    else is said. Under ``media_agreement`` words in distinct slots are therefore worth
    their tone lengths, and the fillers of ``pad`` and ``neutral`` nothing, because the
    full answer is silent in their slots. Repeats of a word share its slot. The seed
    sets the loudness only. Needs the ``audio`` extra.
    """

    @property
    def output_modalities(self) -> frozenset[str]:
        """Return text and audio."""
        return frozenset({"text", "audio"})

    async def generate(
        self,
        snapshot: ConversationSnapshot,
        generation: GenerationConfig,
    ) -> GenerationRecord:
        """Return the first ``max_new_tokens`` words of ``snapshot``, spoken or not."""
        words = [
            word
            for message in snapshot.messages()
            for word in message_chat_text(message).split()
        ][: generation.max_new_tokens]
        record = generation_record_from_text(" ".join(words))
        if generation.output == "text":
            return record
        wav = encode_wav(_speak(words, generation.seed or 0), RATE)
        spoken = OutputMedia.from_bytes("audio", "audio/wav", wav)
        return dataclasses.replace(record, media=(spoken,))


def tone_samples(word: str) -> int:
    """Return how many samples ``word`` sounds for: four per character, capped."""
    return min(4 * len(word), SLOT_SAMPLES)


def _speak(words: list[str], seed: int) -> NDArray[np.float32]:
    waveform = np.zeros(SLOTS * SLOT_SAMPLES, dtype=np.float32)
    loudness = 0.25 + 0.5 * (seed % 10_007) / 10_007
    for word in words:
        start = stable_token_id(word) % SLOTS * SLOT_SAMPLES
        # A square wave has no zero samples, so every sample of a tone is voiced.
        sign = np.where(np.arange(tone_samples(word)) // 4 % 2, -1.0, 1.0)
        waveform[start : start + len(sign)] = loudness * sign
    return waveform
