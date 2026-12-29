"""Generation and runtime settings shared by backends, runtime and pipeline.

@domain domain
@see [[knowledge/architecture/domain]]
"""

from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

ContentOrder = Literal["legacy", "in_order"]
"""Order of a message's parts in a backend request. ``legacy`` is the 0.10.0 order
(transformers sends media before the text, the API after it, text parts joined);
``in_order`` keeps each part where it stands."""


OutputKind = Literal["text", "audio", "image"]
"""What a backend answers with; audio and images come beside the text."""


class AudioOutput(BaseModel):
    """Settings of spoken answers; unset ones keep the model's defaults."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    speaker: str | None = None
    """Voice of the answer."""

    temperature: float | None = Field(default=None, ge=0.0)
    """Sampling temperature of the audio tokens."""

    top_k: int | None = Field(default=None, ge=0)
    """Top-k sampling cutoff of the audio tokens."""

    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    """Nucleus sampling mass of the audio tokens."""


class ImageOutput(BaseModel):
    """Settings of generated images; unset ones keep the model's defaults."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    size: tuple[int, int] | None = None
    """Width and height in pixels."""

    steps: int | None = Field(default=None, ge=1)
    """Denoising steps."""

    guidance: float | None = Field(default=None, ge=0.0)
    """Guidance scale."""


class GenerationConfig(BaseModel):
    """Generation parameters for the base and coalition evaluations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_new_tokens: int = 128
    """Maximum tokens generated per coalition evaluation."""

    temperature: float = 0.0
    """Sampling temperature for model generation."""

    top_k: int = 1
    """Top-k sampling cutoff for model generation."""

    compute_embeddings: bool = False
    """Ask backends that can (transformers) to attach model embeddings to records.

    The pipeline turns it on when the value function declares
    ``needs_embeddings``; it costs extra forward passes per coalition.
    """

    num_samples: int = Field(default=1, ge=1)
    """Independent draws per coalition; the value of a coalition is the mean of
    its draws' values, and every draw is archived under its own key."""

    content_order: ContentOrder = "legacy"
    """Order of a message's text and media parts in the backend request; any value
    but ``legacy`` is hashed into the coalition key."""

    output: OutputKind = "text"
    """Medium of the answers; the backend must be able to return it. Any value but
    ``text`` is hashed into the coalition key with the settings of its block."""

    audio: AudioOutput = AudioOutput()
    """Settings of ``output: audio``."""

    image: ImageOutput = ImageOutput()
    """Settings of ``output: image``."""

    seed: int | None = None
    """Random seed of one audio or image answer. The pipeline derives it from the
    coalition key, which numbers the draw, so runs refuse a value set here."""

    @model_validator(mode="after")
    def _draws_need_sampling(self) -> "GenerationConfig":
        greedy_medium = self.output == "text" or self.audio.temperature == 0.0
        if self.num_samples > 1 and self.temperature == 0.0 and greedy_medium:
            msg = "num_samples above 1 needs temperature above 0: greedy draws repeat"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _settings_need_their_output(self) -> "GenerationConfig":
        for kind, unset in (("audio", AudioOutput()), ("image", ImageOutput())):
            if self.output != kind and getattr(self, kind) != unset:
                msg = f"generation.{kind} settings need generation.output: {kind}"
                raise ValueError(msg)
        return self

    @model_serializer(mode="wrap")
    def _drop_unset_output(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        """Leave unset output settings out, so text runs keep their run ids."""
        dumped: dict[str, Any] = handler(self)
        for name in ("output", "audio", "image", "seed"):
            if getattr(self, name) == type(self).model_fields[name].default:
                dumped.pop(name, None)
        return dumped


class DedupConfig(BaseModel):
    """Coalition deduplication options."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: Literal["auto", "on", "off"] = "auto"
    """Deduplication mode for repeated coalition evaluations."""


class KvCacheConfig(BaseModel):
    """Prefix cache options for supported backends."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    """Whether prefix/KV cache reuse is enabled when supported."""

    max_entries: int = Field(default=8, ge=1)
    """Maximum prefix KV states a backend keeps; the oldest is evicted first."""
