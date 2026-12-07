"""Owen value over a nested grouping of the players.

The grouping (``explanation.groups``) is a tree of nested lists of player indices. A
player's value averages its marginal contributions over the orders that keep every
group contiguous: siblings' coalitions get Shapley weights at each level and a sibling
enters whole (Owen 1977; Winter 1989). The prefixes of every grouped order, far fewer
than ``2^n``, give exact values; ``permutation`` samples the orders.

@domain estimation
@see [[knowledge/architecture/estimation]]
@tested-by [[tests/estimation/estimands/test_owen.py]]
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from ...domain.estimands import Estimand
from ...domain.players import GroupTree
from ...errors import ConfigError
from ...protocols.plugin import PluginOptions
from ._weights import shapley_weight

if TYPE_CHECKING:
    from ...plugins.context import PluginContext


def group_tree(groups: Sequence[object] | None, num_players: int) -> GroupTree:
    """Return ``groups`` as nested tuples after checking it holds each player once.

    Raises:
        ConfigError: If ``groups`` is missing, holds an empty group or a value that
            is neither an index nor a list, or does not hold each of the
            ``num_players`` indices exactly once.
    """
    if groups is None:
        msg = (
            "estimand 'owen' needs explanation.groups or a partition that groups "
            "its players, such as 'phrases'"
        )
        raise ConfigError(msg)
    leaves: list[int] = []

    def build(node: object) -> GroupTree:
        if isinstance(node, int) and not isinstance(node, bool):
            leaves.append(node)
            return node
        if not isinstance(node, list | tuple) or not node:
            msg = f"explanation.groups: a group must be a non-empty list, got {node!r}"
            raise ConfigError(msg)
        return tuple(build(child) for child in node)

    tree = build(list(groups))
    if sorted(leaves) != list(range(num_players)):
        msg = (
            f"explanation.groups must hold each player index 0..{num_players - 1} "
            f"exactly once; got {sorted(leaves)}"
        )
        raise ConfigError(msg)
    return tree


def group_lists(tree: GroupTree) -> list[object]:
    """Return ``tree`` as the nested lists of ``explanation.groups``."""
    if isinstance(tree, int):
        return [tree]
    return [c if isinstance(c, int) else group_lists(c) for c in tree]


def leaves(node: GroupTree) -> list[int]:
    """Return the player indices under ``node`` in tree order."""
    if isinstance(node, int):
        return [node]
    return [player for child in node for player in leaves(child)]


def _path(tree: GroupTree, player: int) -> list[tuple[tuple[GroupTree, ...], int]]:
    """Return each group above ``player`` with the position of the child holding it."""
    path: list[tuple[tuple[GroupTree, ...], int]] = []
    node = tree
    while not isinstance(node, int):
        position = next(i for i, child in enumerate(node) if player in leaves(child))
        path.append((node, position))
        node = node[position]
    return path


def owen_values_exact(
    masks: Sequence[Sequence[bool]], payoffs: Sequence[float], tree: GroupTree
) -> list[float]:
    """Return exact Owen values from a table that holds every grouped coalition.

    For each player, a coalition without it gets weight zero unless every sibling
    on its path is wholly in or wholly out; otherwise the weight is the product over
    the levels of the Shapley weight ``r!(m-r-1)!/m!`` of the ``r`` siblings in, out
    of ``m`` children. Only those coalitions and the same with the player are read,
    so the full table or the prefixes of every grouped order suffice.

    Raises:
        ValueError: If the table lacks a coalition with nonzero weight.
    """
    array = np.asarray(masks, dtype=np.bool_)
    num_players = int(array.shape[1])
    pay = np.asarray(payoffs, dtype=np.float64)
    keys = array.astype(np.int64) @ (np.int64(1) << np.arange(num_players))
    order = np.argsort(keys)
    sorted_keys = keys[order]
    values = np.zeros(num_players)
    for player in range(num_players):
        without = ~array[:, player]
        rows = array[without]
        weight = np.ones(len(rows))
        for node, position in _path(tree, player):
            inside = np.zeros(len(rows), dtype=np.int64)
            for index, sibling in enumerate(node):
                if index == position:
                    continue
                members = leaves(sibling)
                count = rows[:, members].sum(axis=1)
                weight *= (count == 0) | (count == len(members))
                inside += count == len(members)
            level = np.array([shapley_weight(r, len(node)) for r in range(len(node))])
            weight *= level[inside]
        used = weight > 0
        joined = keys[without][used] + (1 << player)
        found = np.minimum(np.searchsorted(sorted_keys, joined), len(keys) - 1)
        if not np.array_equal(sorted_keys[found], joined):
            msg = "the coalition table lacks coalitions the owen value needs"
            raise ValueError(msg)
        values[player] = weight[used] @ (pay[order[found]] - pay[without][used])
    return values.tolist()


class OwenAggregator:
    """Aggregate a full coalition table into Owen values of ``explanation.groups``."""

    options_model: ClassVar[type[PluginOptions]] = PluginOptions
    """Accepts no ``explanation.plugin_options``; the grouping is a config field."""

    def __init__(self, context: "PluginContext | None" = None) -> None:
        """Read ``explanation.groups`` from the run config in ``context``."""
        self.groups = None if context is None else context.config.explanation.groups

    @property
    def estimand(self) -> Estimand:
        """Return the Owen estimand label."""
        return Estimand.OWEN

    def coalition_weight(self, coalition_size: int, num_players: int) -> float:
        """Raise: Owen weights depend on the grouping, not only on the size."""
        _ = coalition_size, num_players
        msg = "owen weights depend on the grouping, not only on the coalition size"
        raise ValueError(msg)

    def aggregate(
        self,
        masks: Sequence[Sequence[bool]],
        payoffs: Sequence[float],
    ) -> list[float]:
        """Return exact Owen values from the full table or every grouped prefix.

        Raises:
            ValueError: If the table lacks a coalition the value needs.
        """
        return owen_values_exact(masks, payoffs, group_tree(self.groups, len(masks[0])))
