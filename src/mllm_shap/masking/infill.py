"""Infill absence policy: absent words are replaced by a masked language model's fill.

Each absent player becomes one mask token per word. At temperature 0 the model fills
every mask of a message in one forward pass with its most probable word, so the same
coalition always renders the same text. Above 0 the masks are sampled left to right,
each conditioned on the words drawn before, with a generator seeded by option ``seed``,
the masked text and the coalition's draw. Fills are cached per masked text and draw.

@domain masking
@see [[knowledge/architecture/masking]]
@tested-by [[tests/masking/test_infill.py]]
"""

import hashlib
import re
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

from pydantic import Field

from ..domain.coalition import CoalitionMask
from ..domain.conversation import ConversationSnapshot, Message, TextPart, Turn
from ..domain.players import PlayerSet
from ..errors import BackendUnavailableError
from ..protocols.masking import Fills
from ..protocols.plugin import PluginOptions
from .image import ImageFill
from .policies import _render_media, _require_spans
from .tokens import render_spans

if TYPE_CHECKING:
    from ..plugins.context import PluginContext


class MaskFiller(Protocol):
    """Fill the mask tokens of a text with words."""

    @property
    def mask_token(self) -> str:
        """Return the token that marks a word to fill."""

    def fill(self, text: str, seed: int = 0) -> list[str]:
        """Return one word per occurrence of :attr:`mask_token`, in order.

        ``seed`` is passed only above temperature 0, so a filler that never samples
        may omit it.
        """


class InfillOptions(PluginOptions):
    """Options of the ``infill`` absence policy."""

    model: str = "roberta-base"
    """Hugging Face masked language model that supplies the fills."""

    revision: str | None = None
    """Hub revision of the model; pin a commit hash for reproducible fills."""

    temperature: float = Field(default=0.0, ge=0.0)
    """Sampling temperature of the fills; 0 takes the most probable word."""

    seed: int = 0
    """Seed of the sampled fills, mixed with the masked text and the draw."""

    image_fill: ImageFill = "grey"
    """What absent image regions show (``image`` extra)."""


def fill_in_order(
    text: str, mask_token: str, fill_first: Callable[[str], str]
) -> list[str]:
    """Fill the masks of ``text`` left to right; each step sees the words drawn before.

    ``fill_first`` returns the word for the first mask of the text it is given.
    """
    words: list[str] = []
    for _ in range(text.count(mask_token)):
        word = fill_first(text)
        words.append(word)
        text = text.replace(mask_token, word, 1)
    return words


class HfMaskedLmFiller:
    """Fill masks with the words of a Hugging Face masked language model."""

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

    @property
    def mask_token(self) -> str:
        """Return the model tokenizer's mask token."""
        return str(self._load()[0].mask_token)

    def _load(self) -> tuple[Any, Any]:
        if self._tokenizer is None:
            try:
                import torch
                from transformers import AutoModelForMaskedLM, AutoTokenizer
            except ImportError as error:
                msg = (
                    "absence policy 'infill' needs transformers; install it with "
                    "'mllm-shap[infill]'"
                )
                raise BackendUnavailableError(msg) from error
            self._torch = torch  # pragma: no cover
            self._tokenizer = AutoTokenizer.from_pretrained(  # pragma: no cover
                self._model_id, revision=self._revision
            )
            self._model = AutoModelForMaskedLM.from_pretrained(  # pragma: no cover
                self._model_id, revision=self._revision
            ).eval()
        return self._tokenizer, self._model

    def fill(self, text: str, seed: int = 0) -> list[str]:  # pragma: no cover
        """Return the top word at each mask in one pass, or sample them in order."""
        if self._temperature == 0:
            return [self._decode(scores.argmax()) for scores in self._mask_scores(text)]
        self._load()
        generator = self._torch.Generator().manual_seed(seed)
        return fill_in_order(
            text, self.mask_token, lambda masked: self._sample(masked, generator)
        )

    def _mask_scores(self, text: str) -> list[Any]:  # pragma: no cover
        """Return the logits at each mask, with special tokens ruled out."""
        tokenizer, model = self._load()
        torch = self._torch
        encoded = tokenizer(text, return_tensors="pt", truncation=True)
        positions = (encoded["input_ids"][0] == tokenizer.mask_token_id).nonzero()
        with torch.no_grad():
            logits = model(**encoded).logits[0]
        banned = torch.tensor(tokenizer.all_special_ids)
        rows = []
        for position in positions[:, 0].tolist():
            scores = logits[position].clone()
            scores[banned] = float("-inf")
            rows.append(scores)
        return rows

    def _sample(self, text: str, generator: Any) -> str:  # pragma: no cover
        scores = self._mask_scores(text)[0] / self._temperature
        probabilities = self._torch.softmax(scores, dim=-1)
        return self._decode(
            self._torch.multinomial(probabilities, 1, generator=generator)
        )

    def _decode(self, token_id: Any) -> str:  # pragma: no cover
        return str(self._load()[0].decode([int(token_id)]).strip())


def _fill_seed(seed: int, text: str, draw: int) -> int:
    """Return the seed of one fill; 56 bits leave room for the retry offsets."""
    digest = hashlib.sha256(f"{seed}\x1f{draw}\x1f{text}".encode()).digest()
    return int.from_bytes(digest[:7], "little")


class InfillPolicy:
    """Replace absent players with the fills of a masked language model."""

    options_model: ClassVar[type[PluginOptions]] = InfillOptions
    """Options accepted from ``explanation.plugin_options``."""

    def __init__(
        self,
        context: "PluginContext | None" = None,
        filler: MaskFiller | None = None,
    ) -> None:
        """Use ``filler`` or the model of options ``model`` and ``revision``."""
        options = InfillOptions.model_validate(
            {} if context is None else dict(context.options)
        )
        self._init_fill(
            filler
            or HfMaskedLmFiller(options.model, options.revision, options.temperature),
            options.seed,
            options.temperature,
            options.image_fill,
        )

    def _init_fill(
        self, filler: MaskFiller, seed: int, temperature: float, image_fill: ImageFill
    ) -> None:
        self._filler = filler
        self._seed = seed
        self._sampled = temperature > 0
        self._image_fill: ImageFill = image_fill
        # Keyed by masked text and draw; every draw shares draw 0 at temperature 0.
        self._cache: dict[tuple[str, int], list[str]] = {}

    @property
    def name(self) -> str:
        """Return the registered absence-policy identifier."""
        return "infill"

    def apply(
        self,
        snapshot: ConversationSnapshot,
        players: PlayerSet,
        mask: CoalitionMask,
    ) -> ConversationSnapshot:
        """Fill absent words with the model's choice; silence audio, paint images."""
        return self.apply_draw(snapshot, players, mask, 0)[0]

    def apply_draw(
        self,
        snapshot: ConversationSnapshot,
        players: PlayerSet,
        mask: CoalitionMask,
        draw: int,
        fills: Sequence[Sequence[str]] | None = None,
    ) -> tuple[ConversationSnapshot, Fills]:
        """Render draw ``draw`` and return it with the words of each filled message.

        Archived ``fills`` (as returned here) replace the filler.
        """
        spans = _require_spans(players, mask)
        token = self._filler.mask_token
        rendered = render_spans(
            snapshot,
            spans,
            [
                span.text
                if present
                else " ".join([token] * max(1, len(span.text.split())))
                for span, present in zip(spans, mask.present, strict=True)
            ],
        )
        archived = None if fills is None else iter(fills)
        written: list[tuple[str, ...]] = []
        filled = ConversationSnapshot.from_turns(
            tuple(
                Turn(
                    messages=tuple(
                        self._fill_message(m, token, draw, archived, written)
                        for m in turn.messages
                    )
                )
                for turn in rendered.turns
            )
        )
        if archived is not None and next(archived, None) is not None:
            msg = "archived fills do not match the masked text of this coalition"
            raise ValueError(msg)
        return _render_media(filled, players, mask, self._image_fill), tuple(written)

    def _fill_message(
        self,
        message: Message,
        token: str,
        draw: int,
        archived: Iterator[Sequence[str]] | None,
        written: list[tuple[str, ...]],
    ) -> Message:
        text = message.text
        if token not in text:
            return message
        if archived is None:
            words = tuple(self._fill(text, draw))
        else:
            words = tuple(next(archived, ()))
            if len(words) != text.count(token):
                msg = "archived fills do not match the masked text of this coalition"
                raise ValueError(msg)
        written.append(words)
        remaining = iter(words)
        return message.with_text_parts([
            re.sub(re.escape(token), lambda _match: next(remaining), part.text)
            for part in message.content
            if isinstance(part, TextPart)
        ])

    def _fill(self, text: str, draw: int) -> list[str]:
        key = (text, draw if self._sampled else 0)
        if key not in self._cache:
            self._cache[key] = (
                self._filler.fill(text, _fill_seed(self._seed, text, draw))
                if self._sampled
                else self._filler.fill(text)
            )
        return self._cache[key]
