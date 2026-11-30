"""Image snapshots through the transformers backend, with stub processors.

@see [[src/mllm_shap/backends/transformers/processor.py]]
@see [[src/mllm_shap/backends/transformers/image.py]]
@see [[src/mllm_shap/backends/transformers/text.py]]
"""

import asyncio
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("PIL")

from mllm_shap.backends.transformers import text as transformers_text
from mllm_shap.backends.transformers.processor import processor_inputs
from mllm_shap.domain.config import GenerationConfig
from mllm_shap.domain.conversation import (
    ConversationSnapshot,
    ImagePart,
    Message,
    TextPart,
    Turn,
)
from mllm_shap.domain.enums import Role
from mllm_shap.masking.image import encode_png
from mllm_shap.pipeline.config import BackendConfig
from tests.backends._context import backend_context


class _Tokenizer:
    chat_template = ""
    pad_token_id = 0
    eos_token_id = 0
    eos_token = "</s>"

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        del add_special_tokens
        return [5, 6] if text == "Yes" else [7]

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str:
        del skip_special_tokens
        return " ".join(str(token_id) for token_id in token_ids)


class _VisionProcessor:
    """An image-text processor: no audio component, an image chat template."""

    chat_template = "{% if part.type == 'image' %}<image>{% endif %}"

    def __init__(self, encode: Any = None) -> None:
        self.tokenizer = _Tokenizer()
        self.conversations: list[Any] = []
        self.kwargs: list[dict[str, Any]] = []
        self._encode = encode or (lambda: {"ok": True})

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any:
        self.conversations.append(conversation)
        self.kwargs.append(kwargs)
        return self._encode()


def _picture(width: int = 30, height: int = 20) -> ImagePart:
    return ImagePart(encode_png(np.zeros((height, width, 3), dtype=np.uint8)))


def _snapshot() -> ConversationSnapshot:
    message = Message(
        role=Role.USER,
        content=(TextPart("Is there a dog?"), _picture()),
        speaker="ann",
    )
    return ConversationSnapshot.from_turns((Turn(messages=(message,)),))


def test_image_prompts_go_through_the_chat_template_in_either_order() -> None:
    processor = _VisionProcessor()
    processor_inputs(processor, _snapshot())
    processor_inputs(processor, _snapshot(), "in_order")
    legacy, in_order = ([m["content"] for m in c] for c in processor.conversations)
    assert [part["type"] for part in legacy[0]] == ["image", "text"]
    assert [part["type"] for part in in_order[0]] == ["text", "image"]
    assert legacy[0][0]["image"].size == (30, 20)
    assert in_order[0][0] == {"type": "text", "text": "ann: Is there a dog?"}


def test_processor_kwargs_reach_the_processor() -> None:
    processor = _VisionProcessor()
    processor_inputs(processor, _snapshot(), processor_kwargs={"max_pixels": 1024})
    assert processor.kwargs[0]["max_pixels"] == 1024


def test_a_processor_without_an_image_template_refuses_images() -> None:
    processor = _VisionProcessor()
    processor.chat_template = "{{ messages }}"
    with pytest.raises(ValueError, match="no image chat template"):
        processor_inputs(processor, _snapshot())


def _backend(processor: Any, model: Any, **options: Any) -> Any:
    backend = transformers_text.TransformersTextBackend(
        backend_context(
            BackendConfig(kind="transformers", model_id="org/vl", options=options)
        )
    )
    backend._processor, backend._tokenizer = processor, processor.tokenizer
    backend._model, backend._device = model, "cpu"
    return backend


def test_a_text_only_model_refuses_images() -> None:
    backend = _backend(_VisionProcessor(), SimpleNamespace())
    backend._processor = None
    with pytest.raises(ValueError, match="need a multimodal model"):
        asyncio.run(backend.generate(_snapshot(), GenerationConfig()))


@pytest.mark.parametrize("batch_size", [1, 4])
def test_forced_scoring_passes_image_features(batch_size: int) -> None:
    torch = pytest.importorskip("torch")

    def encode() -> dict[str, Any]:
        ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
        return {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "pixel_values": torch.ones(4, 6, dtype=torch.float64),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "mm_token_type_ids": torch.tensor([[0, 1, 0]]),
        }

    class _TorchModel:
        dtype = torch.float32
        device = torch.device("cpu")

        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def __call__(self, **kwargs: Any) -> SimpleNamespace:
            self.calls.append(kwargs)
            return SimpleNamespace(
                logits=torch.zeros(1, kwargs["input_ids"].shape[1], 16)
            )

    model = _TorchModel()
    backend = _backend(_VisionProcessor(encode), model, batch_size=batch_size)
    backend._device = torch.device("cpu")
    (yes,) = asyncio.run(backend.score_continuations(_snapshot(), ["Yes"]))
    assert yes.token_logprobs == pytest.approx((math.log(1 / 16),) * 2)
    first = model.calls[0]
    assert first["input_ids"].tolist() == [[1, 2, 3, 5, 6]]
    assert first["pixel_values"].dtype == torch.float32
    assert first["image_grid_thw"].tolist() == [[1, 2, 2]]
    assert first["mm_token_type_ids"].tolist() == [[0, 1, 0, 0, 0]]


def test_omni_models_load_their_thinker_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the thinker moves to the device; the talker never reaches it."""
    moved: list[str] = []

    class _Module:
        def __init__(self, name: str) -> None:
            self.name = name

        def to(self, device: object) -> "_Module":
            moved.append(self.name)
            return self

        def eval(self) -> "_Module":
            return self

    thinker = _Module("thinker")
    omni = _Module("omni")
    omni.thinker = thinker  # type: ignore[attr-defined]

    class _Auto:
        def __init__(self, result: Any) -> None:
            self._result = result

        def from_pretrained(self, model_id: str, **kwargs: Any) -> Any:
            return self._result

    fake = SimpleNamespace(
        AutoConfig=_Auto(SimpleNamespace(architectures=["Omni"])),
        MODEL_FOR_CAUSAL_LM_MAPPING={},
        AutoProcessor=_Auto(_VisionProcessor()),
        Omni=_Auto(omni),
    )
    monkeypatch.setattr(transformers_text, "_import_transformers", lambda: fake)
    monkeypatch.setattr(
        transformers_text,
        "import_torch",
        lambda: SimpleNamespace(
            float32="float32",
            device=lambda name: name,
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        ),
    )
    backend = transformers_text.TransformersTextBackend(
        backend_context(BackendConfig(kind="transformers", model_id="org/omni"))
    )
    backend.set_kv_cache_enabled(True, 8)
    asyncio.run(backend._ensure_loaded())
    assert backend._model is thinker
    assert moved == ["thinker"]
    assert backend._prefix_cache is None
