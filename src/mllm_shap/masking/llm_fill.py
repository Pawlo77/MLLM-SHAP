"""LLM fill absence policy: a causal language model fills the gaps of the prompt.

Each absent word becomes a ``[BLANK]``; the model lists one word per blank and the words
are written in, so kept words are never retyped. A misfit reply is retried once when
sampled, then replaced by the masked-LM fill at temperature 0, counted and logged.
Option ``self`` loads the explained model a second time. Sampling, seeds, draws and
media rendering follow ``infill``.

@domain masking
@see [[knowledge/architecture/masking]]
@tested-by [[tests/masking/test_llm_fill.py]]
"""

import logging
import re
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

from pydantic import Field

from ..errors import BackendUnavailableError, ConfigError
from ..protocols.plugin import PluginOptions
from .image import ImageFill
from .infill import HfMaskedLmFiller, InfillOptions, InfillPolicy, MaskFiller

if TYPE_CHECKING:
    from ..plugins.context import PluginContext

logger = logging.getLogger(__name__)

BLANK = "[BLANK]"
"""Marker of one absent word in the text the language model completes."""

FILL_INSTRUCTION = (
    "The text between <text> tags has {blanks} blanks marked [BLANK]. Give exactly one "
    "word for each blank, in order, one word per line, and nothing else."
    "\n\n<text>\n{text}\n</text>"
)
"""Prompt of each message; models asked to copy the text back rewrote kept words."""


class LlmFillOptions(PluginOptions):
    """Options of the ``llm_fill`` absence policy."""

    model: str = "Qwen/Qwen3-4B-Instruct-2507"
    """Hugging Face causal language model of the fills; ignored with ``self``."""

    revision: str | None = None
    """Hub revision of the model; with ``self`` the backend's revision is used."""

    temperature: float = Field(default=0.0, ge=0.0)
    """Sampling temperature of the fills; 0 decodes greedily."""

    seed: int = 0
    """Seed of the sampled fills, mixed with the masked text and the draw."""

    self: bool = False
    """Fill with the explained model (``backend.model_id``; ``transformers`` only)."""

    image_fill: ImageFill = "grey"
    """What absent image regions show (``image`` extra)."""


class TextCompleter(Protocol):
    """Complete a text with blanks into the full text."""

    def complete(self, text: str, seed: int) -> str:
        """Return ``text`` with every :data:`BLANK` written out."""


def insert_words(template: str, reply: str) -> str:
    """Write the reply's words, one per line, into the blanks of ``template``.

    A reply with another number of words, or a line of several words, is returned
    unchanged, so :func:`kept_word_fills` rejects it. Trailing periods and commas are
    dropped, since models often punctuate the list; "U.S." loses its last period.
    """
    words = [line.strip().strip(".,") for line in reply.splitlines() if line.strip()]
    if len(words) != template.count(BLANK) or any(len(w.split()) != 1 for w in words):
        return reply
    for word in words:
        template = template.replace(BLANK, word, 1)
    return template


def kept_word_fills(template: str, completed: str) -> list[str] | None:
    """Return the word written into each blank, or ``None`` if the reply does not fit.

    Whitespace may differ; every other character outside the blanks must match, and
    no blank may be left in the reply.
    """
    pattern = r"(\S+)".join(
        "".join(
            r"\s+" if part.isspace() else re.escape(part)
            for part in re.split(r"(\s+)", piece)
            if part
        )
        for piece in template.strip().split(BLANK)
    )
    match = re.fullmatch(pattern, completed.strip())
    if match is None or any(BLANK in word for word in match.groups()):
        return None
    return list(match.groups())


class KeptWordsFiller:
    """Fill blanks with a language model's words; never change a kept word."""

    mask_token = BLANK
    """Marker the policy writes for each absent word."""

    def __init__(
        self, completer: TextCompleter, fallback: MaskFiller, retry: bool = True
    ) -> None:
        """Ask ``completer`` (twice with ``retry``), then fall back to ``fallback``."""
        self._completer = completer
        self._fallback = fallback
        self._attempts = 2 if retry else 1
        self.fallbacks = 0
        """Messages filled by the fallback so far."""

    def fill(self, text: str, seed: int = 0) -> list[str]:
        """Return one word per blank; retry, then take the fallback's words."""
        for attempt in range(self._attempts):
            words = kept_word_fills(
                text, self._completer.complete(text, seed + attempt)
            )
            if words is not None:
                return words
        self.fallbacks += 1
        logger.warning(
            "llm_fill reply did not fit the blanks; masked-LM fill used (%d so far)",
            self.fallbacks,
        )
        return self._fallback.fill(text.replace(BLANK, self._fallback.mask_token))


class HfCausalLmFiller:
    """Complete blanked texts with a Hugging Face causal language model."""

    def __init__(
        self, model_id: str, revision: str | None = None, temperature: float = 0.0
    ) -> None:
        """Remember the model and the temperature; the model loads on first use."""
        self._model_id = model_id
        self._revision = revision
        self._temperature = temperature
        self._tokenizer: object | None = None
        self._model: object | None = None
        self._torch: Any = None

    def _load(self) -> tuple[Any, Any]:
        if self._tokenizer is None:  # pragma: no branch - only a real load skips it
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as error:
                msg = (
                    "absence policy 'llm_fill' needs transformers; install it with "
                    "'mllm-shap[infill]'"
                )
                raise BackendUnavailableError(msg) from error
            self._torch = torch  # pragma: no cover
            try:  # pragma: no cover
                model: Any = AutoModelForCausalLM.from_pretrained(
                    self._model_id, revision=self._revision, dtype="auto"
                )
            except ValueError as error:  # pragma: no cover
                msg = (
                    f"llm_fill needs a text causal language model; {self._model_id!r} "
                    f"does not load as one: {error}"
                )
                raise ConfigError(msg) from error
            device = (  # pragma: no cover
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
            self._model = model.to(device).eval()  # pragma: no cover
            self._tokenizer = AutoTokenizer.from_pretrained(  # pragma: no cover
                self._model_id, revision=self._revision
            )
        return self._tokenizer, self._model  # pragma: no cover

    def complete(self, text: str, seed: int) -> str:  # pragma: no cover
        """Return the model's completion of ``text``; seeded without global effect."""
        tokenizer, model = self._load()
        torch = self._torch
        prompt = FILL_INSTRUCTION.format(blanks=text.count(BLANK), text=text)
        if tokenizer.chat_template:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        ids = ids["input_ids"].to(model.device)
        # Override the model's generation_config: plain softmax temperature, and no
        # repetition penalty that would punish copying the kept words.
        settings: dict[str, Any] = {"repetition_penalty": 1.0, "top_p": 1.0}
        if self._temperature > 0:
            settings |= {
                "do_sample": True,
                "temperature": self._temperature,
                "top_k": 0,
            }
        else:
            settings |= {"do_sample": False}
        # fork_rng always restores the CPU state; device_type adds the accelerator's.
        accelerator = "mps" if model.device.type == "mps" else "cuda"
        with torch.random.fork_rng(device_type=accelerator), torch.no_grad():
            torch.manual_seed(seed)
            output = model.generate(
                ids,
                max_new_tokens=2 * len(tokenizer(text)["input_ids"]) + 16,
                pad_token_id=tokenizer.eos_token_id,
                **settings,
            )
        reply = tokenizer.decode(output[0, ids.shape[-1] :], skip_special_tokens=True)
        return insert_words(text, str(reply))


class LlmFillPolicy(InfillPolicy):
    """Replace absent players with the fills of a causal language model."""

    options_model: ClassVar[type[PluginOptions]] = LlmFillOptions
    """Options accepted from ``explanation.plugin_options``."""

    def __init__(
        self,
        context: "PluginContext | None" = None,
        filler: MaskFiller | None = None,
    ) -> None:
        """Use ``filler`` or the language model the options name.

        Raises:
            ConfigError: If ``self`` is set with ``model``, ``revision`` or a
                backend other than ``transformers``.
        """
        options = LlmFillOptions.model_validate(
            {} if context is None else dict(context.options)
        )
        if filler is None:
            model, revision = _fill_model(options, context)
            filler = KeptWordsFiller(
                HfCausalLmFiller(model, revision, options.temperature),
                HfMaskedLmFiller(InfillOptions().model),
                retry=options.temperature > 0,
            )
        self._init_fill(filler, options.seed, options.temperature, options.image_fill)

    @property
    def name(self) -> str:
        """Return the registered absence-policy identifier."""
        return "llm_fill"


def _fill_model(
    options: LlmFillOptions, context: "PluginContext | None"
) -> tuple[str, str | None]:
    """Return the model and revision that write the fills: options or the backend's."""
    if not options.self:
        return options.model, options.revision
    if {"model", "revision"} & options.model_fields_set:
        msg = (
            "absence policy 'llm_fill' with 'self: true' takes the backend's model "
            "and revision; drop options 'model' and 'revision'"
        )
        raise ConfigError(msg)
    if context is None or context.config.backend.kind != "transformers":
        msg = (
            "llm_fill 'self: true' loads the explained model, which needs the "
            "transformers backend; set option 'model' instead"
        )
        raise ConfigError(msg)
    revision = context.config.backend.options.get("revision")
    return context.config.backend.model_id, (
        revision if isinstance(revision, str) else None
    )
