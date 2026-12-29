"""Chat-completions request and response helpers.

@domain backends
@see [[knowledge/architecture/backends]]
@tested-by [[tests/backends/test_api.py]]
"""

import base64
import hashlib
import json
from typing import Any

from ...alignment.io import decode_audio, encode_wav
from ...domain.config import AudioOutput, ContentOrder, GenerationConfig
from ...domain.conversation import AudioPart, ConversationSnapshot, ImagePart, TextPart
from ...domain.generation import OutputMedia
from ...errors import BackendUnavailableError, ConfigError
from ...masking.image import decode_image, encode_png
from .._chat import chat_role, message_chat_text, message_parts


def snapshot_to_api_messages(
    snapshot: ConversationSnapshot, order: ContentOrder = "legacy"
) -> list[dict[str, Any]]:
    """Convert ``snapshot`` to chat messages with audio and image parts.

    A message with media sends text parts, one base64 WAV part per ``AudioPart``
    and one data-URI part per ``ImagePart`` in ``order`` (text first under
    ``legacy``); non-WAV audio is re-encoded (``audio`` extra), and images other
    than PNG or JPEG are re-encoded as PNG (``image`` extra).
    """
    messages: list[dict[str, Any]] = []
    for message in snapshot.messages():
        content: str | list[dict[str, Any]] = message_chat_text(message)
        if any(not isinstance(part, TextPart) for part in message.content):
            content = [
                _api_part(part)
                for part in message_parts(message, order, media_first=False)
            ]
        messages.append({"role": chat_role(message.role), "content": content})
    return messages


def _api_part(part: TextPart | AudioPart | ImagePart) -> dict[str, Any]:
    if isinstance(part, TextPart):
        return {"type": "text", "text": part.text}
    if isinstance(part, AudioPart):
        return _input_audio(part)
    data = part.data()
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    else:
        data, mime = encode_png(decode_image(data)), "image/png"
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def _input_audio(part: AudioPart) -> dict[str, Any]:
    data = part.data()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        data = encode_wav(*decode_audio(data))
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "input_audio", "input_audio": {"data": encoded, "format": "wav"}}


def build_chat_payload(
    model_id: str,
    messages: list[dict[str, Any]],
    generation: GenerationConfig,
) -> dict[str, Any]:
    """Build an OpenAI-style chat-completions JSON body.

    A text request asks for logprobs, an audio request for a spoken WAV answer.

    Raises:
        ConfigError: If ``generation.audio`` sets sampling, which the API cannot take.
    """
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": generation.max_new_tokens,
    }
    if generation.output == "audio":
        payload["modalities"] = ["text", "audio"]
        payload["audio"] = _audio_block(generation.audio)
        if generation.seed is not None:
            payload["seed"] = generation.seed
    else:
        payload["logprobs"] = True
    if generation.temperature > 0.0:
        payload["temperature"] = float(generation.temperature)
        if generation.top_k > 0:
            payload["top_p"] = 0.95
    else:
        payload["temperature"] = 0.0
    return payload


def _audio_block(audio: AudioOutput) -> dict[str, str]:
    if audio.model_dump(exclude={"speaker"}, exclude_none=True):
        msg = "the api backend takes only generation.audio.speaker, no audio sampling"
        raise ConfigError(msg)
    voice = {} if audio.speaker is None else {"voice": audio.speaker}
    return {"format": "wav", **voice}


def payload_cache_key(payload: dict[str, Any]) -> str:
    """Return a stable SHA256 key for deterministic request deduplication."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def extract_message_content(data: dict[str, Any]) -> str:
    """Parse assistant text from a chat-completions JSON response."""
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        msg = "unexpected chat/completions response payload"
        raise BackendUnavailableError(msg) from exc
    if not isinstance(content, str):
        msg = "chat/completions content was not a string"
        raise BackendUnavailableError(msg)
    return content.strip()


def extract_spoken_answer(data: dict[str, Any]) -> tuple[str, OutputMedia]:
    """Parse the transcript and WAV bytes of a spoken chat-completions answer."""
    try:
        audio = data["choices"][0]["message"]["audio"]
        text: str = audio["transcript"].strip()
        wav = base64.b64decode(audio["data"], validate=True)
    except (AttributeError, LookupError, TypeError, ValueError) as exc:
        msg = "chat/completions response holds no audio answer"
        raise BackendUnavailableError(msg) from exc
    return text, OutputMedia.from_bytes("audio", "audio/wav", wav)


def extract_logprobs(data: dict[str, Any]) -> tuple[float, ...] | None:
    """Return ``choices[0].logprobs.content[*].logprob``, or ``None`` when absent.

    Servers that ignore the ``logprobs`` request field (or send another shape)
    give ``None``; the ``logprob`` value function then refuses the record.
    """
    try:
        content = data["choices"][0]["logprobs"]["content"]
        values = tuple(float(item["logprob"]) for item in content)
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    return values
