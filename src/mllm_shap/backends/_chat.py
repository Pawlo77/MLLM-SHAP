"""Conversation helpers shared by chat-style backends.

@domain backends
@see [[knowledge/architecture/backends]]
"""

from ..domain.config import ContentOrder
from ..domain.conversation import (
    AudioPart,
    ConversationSnapshot,
    ImagePart,
    Message,
    TextPart,
)
from ..domain.enums import Role


def snapshot_has_audio(snapshot: ConversationSnapshot) -> bool:
    """Return whether any message of ``snapshot`` has an audio part."""
    return any(
        isinstance(part, AudioPart)
        for message in snapshot.messages()
        for part in message.content
    )


def snapshot_has_image(snapshot: ConversationSnapshot) -> bool:
    """Return whether any message of ``snapshot`` has an image part."""
    return any(
        isinstance(part, ImagePart)
        for message in snapshot.messages()
        for part in message.content
    )


def snapshot_has_media(snapshot: ConversationSnapshot) -> bool:
    """Return whether any message of ``snapshot`` has an audio or image part."""
    return snapshot_has_audio(snapshot) or snapshot_has_image(snapshot)


def message_chat_text(message: Message) -> str:
    """Return the text the model sees: ``"<speaker>: <text>"`` when a speaker is set.

    Chat templates have no speaker slot, so the name goes into the content. An
    empty message (deleted by the ``delete`` policy) stays empty.
    """
    if message.speaker is None or not message.text:
        return message.text
    return f"{message.speaker}: {message.text}"


def message_parts(
    message: Message, order: ContentOrder, media_first: bool
) -> list[TextPart | AudioPart | ImagePart]:
    """Return the parts a backend sends for ``message``, in ``order``.

    ``legacy`` sends the text as one part (:func:`message_chat_text`) before or,
    with ``media_first``, after the media; ``in_order`` keeps each non-empty part
    where it stands, the speaker prefixed to the first text part.
    """
    if order == "legacy":
        text = message_chat_text(message)
        media = [p for p in message.content if not isinstance(p, TextPart)]
        texts = [TextPart(text)] if text else []
        return [*media, *texts] if media_first else [*texts, *media]
    parts: list[TextPart | AudioPart | ImagePart] = []
    prefix = "" if message.speaker is None else f"{message.speaker}: "
    for part in message.content:
        if not isinstance(part, TextPart):
            parts.append(part)
        elif part.text:
            parts.append(TextPart(prefix + part.text))
            prefix = ""
    return parts


def chat_role(role: Role) -> str:
    """Return the chat-template role name (``Role`` values are those names)."""
    return role.value


def snapshot_to_chat_messages(snapshot: ConversationSnapshot) -> list[dict[str, str]]:
    """Convert a conversation snapshot into OpenAI-style chat messages."""
    return [
        {"role": chat_role(message.role), "content": message_chat_text(message)}
        for message in snapshot.messages()
    ]
