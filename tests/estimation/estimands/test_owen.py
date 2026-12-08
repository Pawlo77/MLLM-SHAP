"""Exact Owen values: order enumeration, reductions, quotient game and toy games.

@see [[src/mllm_shap/estimation/estimands/owen.py]]
"""

import itertools
from collections.abc import Callable, Iterator

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mllm_shap.domain.players import GroupTree
from mllm_shap.errors import ConfigError
from mllm_shap.estimation.estimands import OwenAggregator
from mllm_shap.estimation.estimands._weights import aggregate_shapley_exact
from mllm_shap.estimation.estimands.owen import (
    group_tree,
    leaves,
    owen_values_exact,
)
from mllm_shap.pipeline.config import ExplainConfig
from mllm_shap.plugins.context import PluginContext
from tests.estimation._games import full_table, random_game

Payoff = Callable[[tuple[bool, ...]], float]


def _orders(node: GroupTree) -> Iterator[list[int]]:
    """Yield every order that keeps every group contiguous."""
    if isinstance(node, int):
        yield [node]
        return
    for arrangement in itertools.permutations(node):
        for parts in itertools.product(*(list(_orders(c)) for c in arrangement)):
            yield [player for part in parts for player in part]


def _owen_by_orders(payoff: Payoff, tree: GroupTree, num_players: int) -> np.ndarray:
    """Average marginal contributions over every grouped order."""
    orders = list(_orders(tree))
    values = np.zeros(num_players)
    for order in orders:
        present = [False] * num_players
        before = payoff(tuple(present))
        for player in order:
            present[player] = True
            after = payoff(tuple(present))
            values[player] += after - before
            before = after
    return values / len(orders)


@st.composite
def groupings(draw: st.DrawFn, num_players: int) -> list[object]:
    """Draw a random nested grouping of ``num_players`` shuffled players."""
    players = draw(st.permutations(range(num_players)))

    def split(members: list[int], depth: int) -> list[object]:
        if len(members) == 1 or depth == 0 or not draw(st.booleans()):
            return list(members)
        cut = draw(st.integers(1, len(members) - 1))
        left, right = members[:cut], members[cut:]
        return [split(left, depth - 1), split(right, depth - 1)]

    return split(list(players), 3)


def _table(
    num_players: int, payoff: Payoff
) -> tuple[list[tuple[bool, ...]], list[float]]:
    masks = full_table(num_players)
    return masks, [payoff(mask) for mask in masks]


@settings(max_examples=60, deadline=None)
@given(data=st.data(), game=random_game(min_players=1, max_players=6))
def test_full_table_matches_order_enumeration(data: st.DataObject, game) -> None:
    num_players, masks, payoffs = game
    tree = group_tree(data.draw(groupings(num_players)), num_players)
    lookup = dict(zip(masks, payoffs, strict=True))
    values = owen_values_exact(masks, payoffs, tree)
    expected = _owen_by_orders(lookup.__getitem__, tree, num_players)
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)
    assert sum(values) == pytest.approx(payoffs[-1] - payoffs[0], abs=1e-12)


@settings(max_examples=40, deadline=None)
@given(game=random_game(min_players=1, max_players=6))
def test_trivial_groupings_give_shapley(game) -> None:
    num_players, masks, payoffs = game
    shapley = aggregate_shapley_exact(masks, payoffs)
    for groups in (
        list(range(num_players)),
        [list(range(num_players))],
        [[player] for player in range(num_players)],
    ):
        values = owen_values_exact(masks, payoffs, group_tree(groups, num_players))
        np.testing.assert_allclose(values, shapley, rtol=0, atol=1e-12)


@settings(max_examples=40, deadline=None)
@given(data=st.data(), game=random_game(min_players=2, max_players=6))
def test_group_sums_are_shapley_values_of_the_quotient_game(
    data: st.DataObject, game
) -> None:
    num_players, masks, payoffs = game
    tree = group_tree(data.draw(groupings(num_players)), num_players)
    assert isinstance(tree, tuple)
    groups = [leaves(child) for child in tree]
    group_of = {player: g for g, group in enumerate(groups) for player in group}
    lookup = dict(zip(masks, payoffs, strict=True))
    quotient_masks = full_table(len(groups))
    quotient = [
        lookup[tuple(mask[group_of[player]] for player in range(num_players))]
        for mask in quotient_masks
    ]
    values = owen_values_exact(masks, payoffs, tree)
    sums = [sum(values[p] for p in group) for group in groups]
    np.testing.assert_allclose(
        sums, aggregate_shapley_exact(quotient_masks, quotient), rtol=0, atol=1e-12
    )


@settings(max_examples=40, deadline=None)
@given(data=st.data(), num_players=st.integers(2, 6))
def test_owen_equals_shapley_without_interactions_above_order_two(
    data: st.DataObject, num_players: int
) -> None:
    dividend = st.floats(-5.0, 5.0, allow_nan=False)
    singles = data.draw(st.lists(dividend, min_size=num_players, max_size=num_players))
    pairs = {
        pair: data.draw(dividend)
        for pair in itertools.combinations(range(num_players), 2)
    }

    def payoff(mask: tuple[bool, ...]) -> float:
        total = sum(s for s, m in zip(singles, mask, strict=True) if m)
        return total + sum(d for (i, j), d in pairs.items() if mask[i] and mask[j])

    masks, payoffs = _table(num_players, payoff)
    tree = group_tree(data.draw(groupings(num_players)), num_players)
    np.testing.assert_allclose(
        owen_values_exact(masks, payoffs, tree),
        aggregate_shapley_exact(masks, payoffs),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("groups", "expected"),
    [
        # A three-player dividend split two and one: the pair halves its half.
        ([[0, 1], 2], [0.25, 0.25, 0.5]),
        ([[0, 1], [2]], [0.25, 0.25, 0.5]),
        # Depth three over four players: halves, then quarters, then eighths.
        ([[[0, 1], 2], 3], [0.125, 0.125, 0.25, 0.5]),
    ],
)
def test_unanimity_game_by_hand(groups: list[object], expected: list[float]) -> None:
    num_players = len(expected)
    masks, payoffs = _table(num_players, lambda mask: float(all(mask)))
    values = owen_values_exact(masks, payoffs, group_tree(groups, num_players))
    assert values == pytest.approx(expected, abs=1e-15)


def test_glove_game_by_hand() -> None:
    # Left gloves 0 and 1, right glove 2; a pair is worth 1. Shapley gives
    # (1/6, 1/6, 2/3). Grouping the left gloves makes them one bargaining side:
    # the side and player 2 split 1/2 each, and the two left gloves 1/4 each.
    masks, payoffs = _table(3, lambda mask: float((mask[0] or mask[1]) and mask[2]))
    values = owen_values_exact(masks, payoffs, group_tree([[0, 1], 2], 3))
    assert values == pytest.approx([0.25, 0.25, 0.5], abs=1e-15)


def test_grouped_prefixes_are_enough() -> None:
    tree = group_tree([[0, 1], [2, 3]], 4)
    prefixes = {
        tuple(player in order[:size] for player in range(4))
        for order in _orders(tree)
        for size in range(5)
    }
    masks, payoffs = _table(4, lambda mask: float(sum(mask) ** 2))
    kept = [(m, p) for m, p in zip(masks, payoffs, strict=True) if m in prefixes]
    assert len(kept) < len(masks)
    partial = owen_values_exact([m for m, _ in kept], [p for _, p in kept], tree)
    assert partial == pytest.approx(owen_values_exact(masks, payoffs, tree), abs=1e-12)
    with pytest.raises(ValueError, match="lacks coalitions"):
        owen_values_exact([m for m, _ in kept[:-3]], [p for _, p in kept[:-3]], tree)


@pytest.mark.parametrize(
    ("groups", "match"),
    [
        (None, "needs explanation.groups"),
        ([[0, 1], [2]], "exactly once"),
        ([[0, 1], [1, 2, 3]], "exactly once"),
        ([[0, 1], [], [2, 3]], "non-empty list"),
        ([[0, 1], [True, 2, 3]], "non-empty list"),
    ],
)
def test_invalid_groupings_raise(groups: list[object] | None, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        group_tree(groups, 4)


def test_aggregator_reads_the_config_grouping() -> None:
    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock", "model_id": "mock"},
        "explanation": {
            "estimand": "owen",
            "estimator": "exact",
            "budget": {"fraction": 1.0},
            "groups": [[0, 1], 2],
        },
    })
    aggregator = OwenAggregator(PluginContext(config=config))
    masks, payoffs = _table(3, lambda mask: float(all(mask)))
    assert aggregator.aggregate(masks, payoffs) == pytest.approx([0.25, 0.25, 0.5])
    with pytest.raises(ValueError, match="grouping"):
        aggregator.coalition_weight(1, 3)
