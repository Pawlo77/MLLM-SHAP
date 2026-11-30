"""Convert conversation snapshots to LM Studio chat contexts.

@domain backends
@see [[knowledge/architecture/backends]]
@tested-by [[tests/backends/test_lmstudio_chat.py]]
"""

from collections.abc import Callable
from typing import Any

from ...domain.conversation import ConversationSnapshot, ImagePart, Message
from ...domain.enums import Role
from .._chat import message_chat_text


def snapshot_to_chat(
    snapshot: ConversationSnapshot,
    chat_factory: Any,
    image_handle: Callable[[ImagePart], Any] | None = None,
) -> Any:
    """Build an LM Studio chat object from ``snapshot`` turns.

    A user message's images go in as ``image_handle(part)`` file handles after its
    text, the only order the SDK takes.

    Raises:
        ValueError: If a non-user message has an image, or an image comes without
            ``image_handle``.
    """
    chat: Any | None = None
    for turn in snapshot.turns:
        for message in turn.messages:
            text = message_chat_text(message)
            images = _images(message, image_handle)
            match message.role:
                case Role.SYSTEM:
                    if chat is None:
                        chat = chat_factory(text)
                    else:
                        chat.add_system_prompt(text)
                case Role.USER:
                    if chat is None:
                        chat = chat_factory()
                    if images:
                        chat.add_user_message(text, images=images)
                    else:
                        chat.add_user_message(text)
                case Role.ASSISTANT:
                    if chat is None:
                        chat = chat_factory()
                    chat.add_assistant_response(text)
                case _ as unsupported:
                    msg = (
                        f"unsupported message role for LM Studio chat: {unsupported!r}"
                    )
                    raise ValueError(msg)
    if chat is None:
        chat = chat_factory()
    return chat


def _images(
    message: Message, image_handle: Callable[[ImagePart], Any] | None
) -> list[Any]:
    parts = [p for p in message.content if isinstance(p, ImagePart)]
    if parts and (image_handle is None or message.role is not Role.USER):
        msg = "LM Studio takes images in user messages only, uploaded first"
        raise ValueError(msg)
    return [image_handle(p) for p in parts] if image_handle else []
