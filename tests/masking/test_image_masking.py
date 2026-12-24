"""Image players rendered by the absence policies.

@see [[src/mllm_shap/masking/image.py]]
@see [[src/mllm_shap/masking/policies.py]]
"""

import numpy as np
import pytest

pytest.importorskip("PIL")

from mllm_shap import ExplainConfig
from mllm_shap.domain.coalition import CoalitionMask
from mllm_shap.domain.conversation import (
    ConversationSnapshot,
    ImagePart,
    Message,
    TextPart,
    Turn,
)
from mllm_shap.domain.enums import Role
from mllm_shap.domain.players import PlayerSet, PlayerSpan
from mllm_shap.masking.image import _fill_pixels, decode_image, encode_png
from mllm_shap.masking.partitions import ImageGridPartitioner
from mllm_shap.masking.policies import DeletePolicy, NeutralPolicy, PadPolicy
from mllm_shap.plugins import PluginGroup, default_registry
from mllm_shap.plugins.context import PluginContext
from mllm_shap.plugins.options import plugin_option_values

PIXELS = np.arange(20 * 30 * 3, dtype=np.uint8).reshape(20, 30, 3)
"""A 30 by 20 test image whose pixels all differ from their neighbours."""

NOISE = np.random.default_rng(0).integers(0, 256, (56, 84, 3), dtype=np.uint8)
"""An 84 by 56 image of noise, so a pixel that escapes any fill shows."""

GAME_POLICIES = [
    *(
        pytest.param(kind(image_fill=fill), id=f"{kind.__name__}-{fill}")
        for kind in (PadPolicy, NeutralPolicy)
        for fill in ("grey", "mean", "blur", "noise")
    ),
    pytest.param(DeletePolicy(), id="DeletePolicy"),
]
"""Every absence policy and fill that renders image players without a model."""


def _snapshot() -> ConversationSnapshot:
    content = (TextPart("what is it?"), ImagePart(encode_png(PIXELS)))
    message = Message(role=Role.USER, content=content)
    return ConversationSnapshot.from_turns((Turn(messages=(message,)),))


def _players(*regions: tuple[tuple[int, int, int, int], ...]) -> PlayerSet:
    spans = tuple(
        PlayerSpan(message_index=0, start=0, end=0, text="", region=region)
        for region in regions
    )
    return PlayerSet(player_ids=tuple(f"p{i}" for i in range(len(spans))), spans=spans)


def _rendered(policy: object, present: tuple[bool, ...]) -> np.ndarray:
    players = _players(((0, 0, 10, 20),), ((10, 0, 30, 20),))
    snapshot = policy.apply(_snapshot(), players, CoalitionMask.from_sequence(present))  # type: ignore[attr-defined]
    image = snapshot.messages()[0].content[1]
    assert isinstance(image, ImagePart)
    return decode_image(image.data())


@pytest.mark.parametrize("fill", ["grey", "mean", "blur", "noise"])
def test_each_fill_paints_only_absent_regions_the_same_way_every_time(
    fill: str,
) -> None:
    policy = PadPolicy(image_fill=fill)
    first = _rendered(policy, (False, True))
    assert np.array_equal(first, _rendered(policy, (False, True)))
    assert np.array_equal(first[:, 10:], PIXELS[:, 10:])
    assert not np.array_equal(first[:, :10], PIXELS[:, :10])
    if fill == "grey":
        assert (first[:, :10] == 128).all()
    if fill == "mean":
        assert (first[:, :10] == np.round(PIXELS.mean(axis=(0, 1)))).all()


def test_untouched_images_keep_their_bytes() -> None:
    snapshot = _snapshot()
    players = _players(((0, 0, 10, 20),), ((10, 0, 30, 20),))
    rendered = NeutralPolicy().apply(
        snapshot, players, CoalitionMask.from_sequence((True, True))
    )
    assert rendered.messages()[0].content[1] == snapshot.messages()[0].content[1]


def test_delete_drops_an_absent_whole_image_and_refuses_partial_regions() -> None:
    whole = _players(((0, 0, 30, 20),))
    rendered = DeletePolicy().apply(
        _snapshot(), whole, CoalitionMask.from_sequence((False,))
    )
    assert rendered.messages()[0].content == (TextPart("what is it?"),)
    halves = _players(((0, 0, 10, 20),), ((10, 0, 30, 20),))
    with pytest.raises(ValueError, match="use pad or neutral"):
        DeletePolicy().apply(
            _snapshot(), halves, CoalitionMask.from_sequence((True, True))
        )


def test_a_non_default_image_fill_reaches_the_coalition_key() -> None:
    registry = default_registry()
    group = PluginGroup.ABSENCE_POLICIES
    for policy in ("pad", "neutral", "infill"):
        options = {policy: {"image_fill": "blur"}}
        assert plugin_option_values(
            registry, options, group, policy, exclude_defaults=True
        ) == {"image_fill": "blur"}
        grey = {policy: {"image_fill": "grey"}}
        assert (
            plugin_option_values(registry, grey, group, policy, exclude_defaults=True)
            == {}
        )


def _game(policy: object, present: bool) -> tuple[ImagePart, ImagePart | None]:
    """Render the full or empty coalition of grid players over :data:`NOISE`."""
    image = ImagePart(encode_png(NOISE))
    message = Message(role=Role.USER, content=(TextPart("what is it?"), image))
    snapshot = ConversationSnapshot.from_turns((Turn(messages=(message,)),))
    rows, cols = (1, 1) if isinstance(policy, DeletePolicy) else (2, 3)
    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock", "model_id": "stub"},
        "explanation": {"players": "image_grid"},
    })
    context = PluginContext(config=config, options={"rows": rows, "cols": cols})
    players = ImageGridPartitioner(context).partition(snapshot)
    mask = CoalitionMask.from_sequence((present,) * players.num_players)
    rendered = policy.apply(snapshot, players, mask)  # type: ignore[attr-defined]
    parts = [p for p in rendered.messages()[0].content if isinstance(p, ImagePart)]
    return image, parts[0] if parts else None


@pytest.mark.parametrize("policy", GAME_POLICIES)
def test_the_full_coalition_renders_the_image_unchanged(policy: object) -> None:
    image, rendered = _game(policy, present=True)
    assert rendered == image


@pytest.mark.parametrize("policy", GAME_POLICIES)
def test_the_empty_coalition_leaves_no_pixel_of_the_image(policy: object) -> None:
    image, rendered = _game(policy, present=False)
    if isinstance(policy, DeletePolicy):
        assert rendered is None
        return
    assert rendered is not None
    fill = _fill_pixels(image.data(), NOISE, policy.image_fill)  # type: ignore[attr-defined]
    assert np.array_equal(decode_image(rendered.data()), fill)
