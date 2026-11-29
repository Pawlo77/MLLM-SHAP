"""Removal metrics of image players against area-matched random regions.

Grid cells and boxes differ in area, so random player sets of equal count are no
fair control. The evaluation game cuts each image into ``snap_px`` patches: the
top-``k`` players remove the patches they own, and each control removes as many
random patches, so the areas match within one patch.

@domain pipeline
@see [[knowledge/architecture/pipeline]]
@tested-by [[tests/pipeline/test_image_faithfulness.py]]
"""

from collections.abc import Sequence
from typing import ClassVar

import numpy as np

from ..alignment.io import decode_image
from ..alignment.partitions import snapped_edges
from ..domain.conversation import ConversationSnapshot, ImagePart
from ..domain.players import PlayerSet, PlayerSpan
from ..plugins import PluginGroup, PluginRegistry, default_registry
from ..protocols.backend import GenerativeBackend
from ..protocols.plugin import PluginOptions
from .config import BudgetConfig, ExplainConfig
from .faithfulness import PlanSampler, RemovalMetrics, metrics_from_sets
from .runner import ExplainRunner

_PATCHES = "_image_patches"
"""Private partition name of the patch game."""


def patch_players(
    snapshot: ConversationSnapshot, player_set: PlayerSet, snap_px: int
) -> tuple[PlayerSet, list[set[int]]]:
    """Cut every image the region players sit in into ``snap_px`` patches.

    Returns the patch players and, per player of ``player_set``, the patches whose
    largest share it covers.

    Raises:
        ValueError: If a player of ``player_set`` has no ``region``.
    """
    if any(span.region is None for span in player_set.spans):
        msg = "area-matched regions need image players only (no question words)"
        raise ValueError(msg)
    messages = snapshot.messages()
    ids: list[str] = []
    spans: list[PlayerSpan] = []
    owned: list[set[int]] = [set() for _ in player_set.spans]
    for index, part in sorted({(s.message_index, s.part) for s in player_set.spans}):
        images = [p for p in messages[index].content if isinstance(p, ImagePart)]
        height, width = decode_image(images[part].data()).shape[:2]
        owner = np.full((height, width), -1)
        for player, span in enumerate(player_set.spans):
            if (span.message_index, span.part) == (index, part):
                for left, top, right, bottom in span.region or ():
                    owner[top:bottom, left:right] = player
        xs = snapped_edges(width, width // snap_px, snap_px, "patches", "steps")
        ys = snapped_edges(height, height // snap_px, snap_px, "patches", "steps")
        for row in range(len(ys) - 1):
            for col in range(len(xs) - 1):
                box = (xs[col], ys[row], xs[col + 1], ys[row + 1])
                cell = owner[box[1] : box[3], box[0] : box[2]].ravel()
                counts = np.bincount(cell[cell >= 0], minlength=len(owned))
                if counts.any():
                    owned[int(counts.argmax())].add(len(ids))
                ids.append(f"{index}:{part}:{row}:{col}")
                spans.append(PlayerSpan(index, 0, 0, "", region=(box,), part=part))
    return PlayerSet(player_ids=tuple(ids), spans=tuple(spans)), owned


def area_matched_sets(
    owned: Sequence[set[int]],
    attributions: Sequence[float],
    ks: Sequence[int],
    count: int,
    seed: int,
) -> tuple[dict[int, set[int]], dict[int, list[set[int]]]]:
    """Return the patches the top-``k`` players own and ``count`` seeded controls.

    Each control is a random set of as many patches, drawn from every patch.
    """
    total = len(set().union(*owned)) if owned else 0
    patches = sorted(set().union(*owned)) if owned else []
    order = sorted(range(len(owned)), key=lambda i: -attributions[i])
    top = {k: set().union(*(owned[i] for i in order[:k])) for k in ks}
    rng = np.random.default_rng(seed)
    random = {
        k: [
            {
                patches[int(i)]
                for i in rng.choice(total, size=len(top[k]), replace=False)
            }
            for _ in range(count)
        ]
        for k in ks
    }
    return top, random


class _FixedPartition:
    """Private partition that returns one prepared player set."""

    options_model: ClassVar[type[PluginOptions]] = PluginOptions
    """Accepts no options."""

    def __init__(self, players: PlayerSet) -> None:
        self._players = players

    @property
    def name(self) -> str:
        return _PATCHES

    def partition(self, snapshot: ConversationSnapshot) -> PlayerSet:
        _ = snapshot
        return self._players


async def image_removal_metrics(
    config: ExplainConfig,
    snapshot: ConversationSnapshot,
    player_set: PlayerSet,
    attributions: Sequence[float],
    random_sets: int = 20,
    threshold: float | None = None,
    explained_with: ExplainConfig | None = None,
    snap_px: int = 28,
    registry: PluginRegistry | None = None,
    backend: GenerativeBackend | None = None,
) -> RemovalMetrics:
    """Score removal metrics of image players against area-matched random regions.

    ``config`` sets the evaluation game; give its absence policy an ``image_fill``
    other than the explanation's (``explained_with``), else the metrics are
    flagged circular. ``ks`` count ranked players, ``0`` to all of them.
    """
    patches, owned = patch_players(snapshot, player_set, snap_px)
    ks = tuple(range(len(owned) + 1))
    seed = config.explanation.seed
    top, random = area_matched_sets(owned, attributions, ks, random_sets, seed)
    n = patches.num_players
    plan = {(True,) * n, (False,) * n}
    for sets in ([top[k]] + random[k] for k in ks):
        for members in sets:
            plan.add(tuple(i not in members for i in range(n)))
            plan.add(tuple(i in members for i in range(n)))
    sampler = PlanSampler(lambda _n: sorted(plan))
    plugins = (registry or default_registry()).copy()
    plugins.register(PluginGroup.ESTIMATORS, sampler.name, lambda _context: sampler)
    plugins.register(
        PluginGroup.PARTITIONS, _PATCHES, lambda _context: _FixedPartition(patches)
    )
    explanation = config.explanation.model_copy(
        update={
            "estimator": sampler.name,
            "players": _PATCHES,
            "budget": BudgetConfig(evaluations=1),
        }
    )
    run_config = config.model_copy(update={"explanation": explanation})
    await ExplainRunner(run_config, registry=plugins, backend=backend).explain(snapshot)
    return metrics_from_sets(
        n,
        top,
        random,
        sampler.payoffs.__getitem__,
        threshold,
        None if explained_with is None else _game(explained_with),
        _game(config),
    )


def _game(config: ExplainConfig) -> tuple[str, str]:
    """Return the value function and the absence policy with its image fill."""
    explanation = config.explanation
    policy = explanation.absence_policy
    options = explanation.plugin_options.get(
        policy, {}
    ) or explanation.plugin_options.get(f"absence_policies/{policy}", {})
    fill = options.get("image_fill", "grey") if policy != "delete" else "cut"
    return explanation.value_fn, f"{policy}/{fill}"
