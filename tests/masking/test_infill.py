"""Infill absence policy with a stand-in filler.

@see [[src/mllm_shap/masking/infill.py]]
"""

import pytest

from mllm_shap import ExplainConfig
from mllm_shap.domain.coalition import CoalitionMask
from mllm_shap.domain.conversation import ConversationSnapshot
from mllm_shap.errors import BackendUnavailableError
from mllm_shap.masking.infill import HfMaskedLmFiller, InfillPolicy, fill_in_order
from mllm_shap.masking.partitions import TokenPartitioner
from mllm_shap.plugins import PluginContext


class FakeFiller:
    """Fills every mask with ``fill<n>`` where ``n`` counts calls to ``fill``."""

    mask_token = "<mask>"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def fill(self, text: str, seed: int = 0) -> list[str]:
        self.calls.append(text)
        return [f"fill{i}" for i in range(text.count(self.mask_token))]


class SeedFiller(FakeFiller):
    """Fills every mask with ``s<seed>``, so each seed gives its own fill."""

    def fill(self, text: str, seed: int = 0) -> list[str]:
        self.calls.append(text)
        return [f"s{seed}"] * text.count(self.mask_token)


def test_absent_words_are_replaced_by_the_fillers_words(
    sample_snapshot: ConversationSnapshot,
) -> None:
    players = TokenPartitioner().partition(sample_snapshot)
    mask = CoalitionMask.from_sequence((True, False, True, True, True, True))
    filler = FakeFiller()
    rendered = InfillPolicy(filler=filler).apply(sample_snapshot, players, mask)
    assert rendered.turns[0].messages[0].text == "Who fill0 you?"
    assert rendered.turns[0].messages[1].text == "I am helpful."
    assert filler.calls == ["Who <mask> you?"]


def test_several_absent_words_are_filled_in_one_call_in_order(
    sample_snapshot: ConversationSnapshot,
) -> None:
    players = TokenPartitioner().partition(sample_snapshot)
    mask = CoalitionMask.from_sequence((False, False, True, True, True, True))
    filler = FakeFiller()
    rendered = InfillPolicy(filler=filler).apply(sample_snapshot, players, mask)
    assert rendered.turns[0].messages[0].text == "fill0 fill1 you?"
    assert len(filler.calls) == 1


def test_the_same_coalition_renders_the_same_text_and_is_cached(
    sample_snapshot: ConversationSnapshot,
) -> None:
    players = TokenPartitioner().partition(sample_snapshot)
    mask = CoalitionMask.from_sequence((True, False, True, True, True, True))
    filler = FakeFiller()
    policy = InfillPolicy(filler=filler)
    first = policy.apply(sample_snapshot, players, mask)
    second = policy.apply(sample_snapshot, players, mask)
    assert first == second
    assert len(filler.calls) == 1


def test_the_empty_coalition_has_no_mask_token_left(
    sample_snapshot: ConversationSnapshot,
) -> None:
    players = TokenPartitioner().partition(sample_snapshot)
    mask = CoalitionMask.from_sequence((False,) * players.num_players)
    rendered = InfillPolicy(filler=FakeFiller()).apply(sample_snapshot, players, mask)
    assert all("<mask>" not in m.text for t in rendered.turns for m in t.messages)


def test_a_missing_transformers_install_names_the_extra() -> None:
    filler = HfMaskedLmFiller("model-that-does-not-exist-locally")
    try:
        import transformers  # noqa: F401
    except ImportError:
        with pytest.raises(BackendUnavailableError, match=r"mllm-shap\[infill\]"):
            _ = filler.mask_token


@pytest.mark.gpu
def test_a_real_masked_model_fills_deterministically() -> None:
    """Needs the infill extra and downloads a tiny public checkpoint."""
    pytest.importorskip("transformers")
    filler = HfMaskedLmFiller("hf-internal-testing/tiny-random-RobertaForMaskedLM")
    text = f"The capital of {filler.mask_token} is {filler.mask_token}."
    first = filler.fill(text)
    assert len(first) == 2
    assert all(word for word in first)
    assert filler.fill(text) == first


def test_filled_words_stay_in_their_own_text_part() -> None:
    from mllm_shap.domain.conversation import ImagePart, Message, TextPart, Turn
    from mllm_shap.domain.enums import Role

    image = ImagePart(b"picture")
    message = Message(role=Role.USER, content=(TextPart("a b"), image, TextPart("c d")))
    snapshot = ConversationSnapshot.from_turns((Turn(messages=(message,)),))
    players = TokenPartitioner().partition(snapshot)
    mask = CoalitionMask.from_sequence((True, False, False, True))
    filler = FakeFiller()
    rendered = InfillPolicy(filler=filler).apply(snapshot, players, mask)
    assert rendered.messages()[0].content == (
        TextPart("a fill0"),
        image,
        TextPart("fill1 d"),
    )
    assert filler.calls == ["a <mask> <mask> d"]


def _sampled(filler: FakeFiller, temperature: float = 0.7) -> InfillPolicy:
    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock", "model_id": "m"}
    })
    options = {"temperature": temperature, "seed": 3}
    return InfillPolicy(PluginContext(config=config, options=options), filler=filler)


def test_draws_get_their_own_seeded_fill_and_repeat_on_rerun(
    sample_snapshot: ConversationSnapshot,
) -> None:
    players = TokenPartitioner().partition(sample_snapshot)
    mask = CoalitionMask.from_sequence((True, False, True, True, True, True))

    def render(policy: InfillPolicy, draw: int) -> str:
        rendered, _ = policy.apply_draw(sample_snapshot, players, mask, draw)
        return rendered.messages()[0].text

    policy = _sampled(SeedFiller())
    first, second = render(policy, 0), render(policy, 1)
    assert first != second
    assert [render(_sampled(SeedFiller()), d) for d in (0, 1)] == [first, second]
    deterministic = SeedFiller()
    unsampled = _sampled(deterministic, temperature=0.0)
    assert render(unsampled, 0) == render(unsampled, 1) == "Who s0 you?"
    assert len(deterministic.calls) == 1


def test_archived_fills_replace_the_filler(
    sample_snapshot: ConversationSnapshot,
) -> None:
    players = TokenPartitioner().partition(sample_snapshot)
    mask = CoalitionMask.from_sequence((False, False, True, True, False, True))
    live, fills = _sampled(SeedFiller()).apply_draw(sample_snapshot, players, mask, 1)
    assert [len(words) for words in fills] == [2, 1]
    filler = SeedFiller()
    replayed, again = _sampled(filler).apply_draw(
        sample_snapshot, players, mask, 1, fills
    )
    assert (replayed, again, filler.calls) == (live, fills, [])
    for wrong in ([["one"]], [*fills, ("extra",)]):
        with pytest.raises(ValueError, match="archived fills do not match"):
            _sampled(filler).apply_draw(sample_snapshot, players, mask, 1, wrong)


def test_masks_are_filled_left_to_right_each_seeing_earlier_words() -> None:
    seen: list[str] = []

    def fill_first(text: str) -> str:
        seen.append(text)
        return f"w{len(seen)}"

    assert fill_in_order("<m> and <m> or <m>", "<m>", fill_first) == ["w1", "w2", "w3"]
    assert seen == ["<m> and <m> or <m>", "w1 and <m> or <m>", "w1 and w2 or <m>"]
