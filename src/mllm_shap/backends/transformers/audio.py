"""Model inputs for audio language models through a Hugging Face processor.

@domain backends
@see [[knowledge/architecture/backends]]
@tested-by [[tests/backends/test_transformers_audio.py]]
"""

import base64
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...alignment.io import decode_audio, encode_wav
from ...domain.config import ContentOrder
from ...domain.conversation import AudioPart, ConversationSnapshot, Message, TextPart
from .._chat import chat_role, message_parts
from .chat import render_prompt


def processor_inputs(
    processor: Any, snapshot: ConversationSnapshot, order: ContentOrder = "legacy"
) -> Any:
    """Encode ``snapshot`` with its audio for ``processor``.

    A processor whose chat template mentions audio gets structured audio and text
    parts (a mistral-common tokenizer, as in Voxtral, has an implicit template and
    takes each clip as base64 WAV); otherwise each audio part becomes
    ``processor.audio_token`` in the rendered prompt and the waveforms go to
    ``processor(text=..., audio=...)``. Parts follow ``order``
    (:func:`~mllm_shap.backends._chat.message_parts`, audio first under
    ``legacy``), and an audio part left empty by masking is dropped.
    """
    rate = _sampling_rate(processor)
    items = {id(m): _items(m, rate, order) for m in snapshot.messages()}
    if _template_has_audio(processor):
        conversation = [
            {
                "role": chat_role(m.role),
                "content": [_template_part(i, rate, processor) for i in items[id(m)]],
            }
            for m in snapshot.messages()
        ]
        return processor.apply_chat_template(
            conversation,
            tokenize=True,
            return_dict=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
    messages = [
        {
            "role": chat_role(m.role),
            "content": "".join(
                i if isinstance(i, str) else processor.audio_token for i in items[id(m)]
            ),
        }
        for m in snapshot.messages()
    ]
    waveforms = [
        i for m in snapshot.messages() for i in items[id(m)] if not isinstance(i, str)
    ]
    return processor(
        text=render_prompt(processor.tokenizer, messages),
        audio=waveforms or None,
        return_tensors="pt",
    )


def _items(
    message: Message, rate: int, order: ContentOrder
) -> list[str | NDArray[np.float32]]:
    """Return the message's texts and non-empty waveforms in send order."""
    items: list[str | NDArray[np.float32]] = []
    for part in message_parts(message, order, media_first=True):
        if isinstance(part, TextPart):
            items.append(part.text)
        elif isinstance(part, AudioPart):
            waveform = decode_audio(part.data(), rate)[0]
            if waveform.size:
                items.append(waveform)
    return items


def _template_part(
    item: str | NDArray[np.float32], rate: int, processor: Any
) -> dict[str, Any]:
    if isinstance(item, str):
        return {"type": "text", "text": item}
    if _is_mistral_common(processor):
        return {
            "type": "audio",
            "base64": base64.b64encode(encode_wav(item, rate)).decode(),
        }
    return {"type": "audio", "audio": item}


def _sampling_rate(processor: Any) -> int:
    # Processors name their audio component differently (Granite: audio_processor).
    extractor: Any = getattr(processor, "feature_extractor", None) or getattr(
        processor, "audio_processor", None
    )
    return int(extractor.sampling_rate)


def _is_mistral_common(processor: Any) -> bool:
    return "mistral_common" in type(processor.tokenizer).__module__


def _template_has_audio(processor: Any) -> bool:
    if _is_mistral_common(processor):
        return True
    templates = (
        getattr(processor, "chat_template", None),
        getattr(processor.tokenizer, "chat_template", None),
    )
    return any(isinstance(t, str) and "audio" in t for t in templates)
