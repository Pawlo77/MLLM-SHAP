"""Permutation sampling: budget, coverage of prefixes and convergence.

@see [[src/mllm_shap/estimation/permutation.py]]
"""

import logging

import numpy as np
import pytest

from mllm_shap.domain.players import PlayerSet
from mllm_shap.estimation.estimands import (
    BanzhafAggregator,
    OwenAggregator,
    ShapleyAggregator,
)
from mllm_shap.estimation.estimands.owen import group_tree, leaves, owen_values_exact
from mllm_shap.estimation.permutation import PermutationEstimator, owen_prefix_count
from mllm_shap.estimation.stopping import Z_95
from tests.estimation._games import (
    Game,
    full_table,
    recorded_teacher_forced_game,
    reference_games,
)


def _players(n: int) -> PlayerSet:
    return PlayerSet(player_ids=tuple(map(str, range(n))))


def _estimator(antithetic: bool = True) -> PermutationEstimator:
    estimator = PermutationEstimator()
    estimator.antithetic = antithetic
    return estimator


def _mean_squared_error(game: Game, antithetic: bool, seeds: int = 60) -> float:
    errors = []
    for seed in range(seeds):
        masks = list(
            _estimator(antithetic).sample_masks(_players(8), 0.35, False, seed)
        )
        payoffs = [game.payoff(mask.present) for mask in masks]
        values = ShapleyAggregator().aggregate([m.present for m in masks], payoffs)
        errors.append(np.mean((np.array(values) - game.shapley) ** 2))
    return float(np.mean(errors))


@pytest.mark.parametrize("fraction", [0.1, 0.5, 1.0])
def test_budget_is_honoured_and_masks_are_unique(fraction: float) -> None:
    masks = list(_estimator().sample_masks(_players(8), fraction, False, 3))
    assert len(masks) <= max(2, int(256 * fraction))
    assert len({mask.present for mask in masks}) == len(masks)
    assert masks[0].present == (True,) * 8
    assert masks[1].present == (False,) * 8


def test_antithetic_orderings_include_the_complement_chain() -> None:
    # 12 of 64 coalitions: the grand and empty ones and one ordering with its reverse.
    masks = {
        m.present for m in _estimator().sample_masks(_players(6), 12 / 64, False, 1)
    }
    assert len(masks) == 12
    assert {tuple(not v for v in present) for present in masks} == masks


def test_same_seed_gives_the_same_masks() -> None:
    first = [m.present for m in _estimator().sample_masks(_players(7), 0.3, False, 5)]
    again = [m.present for m in _estimator().sample_masks(_players(7), 0.3, False, 5)]
    assert first == again


@pytest.mark.parametrize("game", reference_games(8)[:2], ids=lambda game: game.name)
def test_values_converge_to_the_exact_shapley_values(game: Game) -> None:
    masks = list(_estimator().sample_masks(_players(8), 0.9, False, 0))
    payoffs = [game.payoff(mask.present) for mask in masks]
    values = PermutationEstimator().estimate_attributions(
        masks, payoffs, ShapleyAggregator()
    )
    assert values == pytest.approx(game.shapley, abs=0.15)


def test_banzhaf_estimand_is_served_from_the_same_prefixes() -> None:
    game = reference_games(8)[1]
    masks = list(_estimator().sample_masks(_players(8), 0.9, False, 0))
    payoffs = [game.payoff(mask.present) for mask in masks]
    values = BanzhafAggregator().aggregate([m.present for m in masks], payoffs)
    assert values == pytest.approx(game.banzhaf, abs=0.15)


def test_antithetic_orderings_do_not_increase_the_error() -> None:
    game = reference_games(8)[1]
    assert _mean_squared_error(game, True) <= 1.05 * _mean_squared_error(game, False)


GROUPS_12 = [list(range(10)), [10, [11]]]
"""Twelve players in two groups, one nested: 2052 grouped prefixes of 4096."""

GROUPS_10 = [list(range(8)), [8, [9]]]
"""The recorded game's ten players in two groups: 516 grouped prefixes."""


def _owen_estimator(groups: list[object], seed: int) -> PermutationEstimator:
    estimator = PermutationEstimator()
    estimator.groups = groups
    estimator.seed = seed
    return estimator


_EXACT: dict[tuple[str, str], tuple[dict, np.ndarray]] = {}
"""Payoff lookup and exact Owen values per game name and grouping."""


def _exact_owen(game: Game, groups: list[object]) -> tuple[dict, np.ndarray]:
    key = (game.name, repr(groups))
    if key not in _EXACT:
        table = full_table(game.num_players)
        payoffs = [game.payoff(mask) for mask in table]
        tree = group_tree(groups, game.num_players)
        exact = np.array(owen_values_exact(table, payoffs, tree))
        _EXACT[key] = dict(zip(table, payoffs, strict=True)), exact
    return _EXACT[key]


def _owen_run(
    game: Game, groups: list[object], evaluations: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sampled Owen values, their standard errors and the exact values."""
    lookup, exact = _exact_owen(game, groups)
    n = game.num_players
    estimator = _owen_estimator(groups, seed)
    masks = list(estimator.sample_masks(_players(n), evaluations / 2**n, False, seed))
    payoffs = [lookup[mask.present] for mask in masks]
    values = estimator.estimate_attributions(masks, payoffs, OwenAggregator())
    errors = estimator.standard_errors(masks, payoffs, OwenAggregator())
    return np.array(values), np.array(errors), exact


@pytest.mark.parametrize(
    "groups", [[[0, 1, 2], [3, [4, 5]]], [0, [1, 2], [3, [4], 5]], [[0, 1, 2, 3, 4, 5]]]
)
def test_grouped_orderings_keep_groups_together(groups: list[object]) -> None:
    tree = group_tree(groups, 6)
    masks = list(_owen_estimator(groups, 0).sample_masks(_players(6), 1.0, False, 0))
    assert len(masks) == len({m.present for m in masks}) == owen_prefix_count(tree)
    assert isinstance(tree, tuple)
    for mask in masks:
        counts = [
            (sum(mask.present[p] for p in leaves(child)), len(leaves(child)))
            for child in tree
        ]
        assert sum(0 < inside < size for inside, size in counts) <= 1


def test_every_grouped_prefix_gives_the_exact_values() -> None:
    game = reference_games(12)[2]
    values, errors, exact = _owen_run(game, GROUPS_12, 4096, 0)
    np.testing.assert_allclose(values, exact, rtol=0, atol=1e-12)
    assert not errors.any()


@pytest.mark.parametrize("name", ["airport", "voting", "unanimity", "mock_prompt"])
def test_owen_error_falls_with_the_budget(name: str) -> None:
    game = next(g for g in reference_games(12) if g.name == name)
    errors = []
    for evaluations in (150, 600, 1500):
        runs = [_owen_run(game, GROUPS_12, evaluations, seed) for seed in range(20)]
        errors.append(np.mean([np.linalg.norm(v - exact) for v, _, exact in runs]))
    assert errors[0] > errors[1] > errors[2]


def test_owen_intervals_cover_the_exact_values() -> None:
    """About 95% of the 95% intervals hold the exact value from ~100 evaluations
    per player, pooled over four 12-player toy games and the recorded game."""
    runs = [
        (game, GROUPS_12, 1200)
        for game in reference_games(12)
        if game.name in ("airport", "voting", "unanimity", "mock_prompt")
    ]
    runs.append((recorded_teacher_forced_game(), GROUPS_10, 400))
    covered = total = 0
    for game, groups, evaluations in runs:
        for seed in range(60):
            values, errors, exact = _owen_run(game, groups, evaluations, seed)
            covered += int(np.sum(np.abs(values - exact) <= Z_95 * errors + 1e-12))
            total += len(values)
    assert 0.92 <= covered / total <= 0.98


def test_owen_with_antithetic_orderings_is_exact_on_pairwise_games() -> None:
    # An ordering and its reverse average every pair's dividend to one half.
    game = next(g for g in reference_games(12) if g.name == "pairwise")
    values, errors, exact = _owen_run(game, GROUPS_12, 200, 3)
    np.testing.assert_allclose(values, exact, rtol=0, atol=1e-9)
    assert errors == pytest.approx(0.0, abs=1e-9)


def test_owen_estimate_needs_the_masks_of_its_seed() -> None:
    game = reference_games(12)[2]
    estimator = _owen_estimator(GROUPS_12, 1)
    masks = list(estimator.sample_masks(_players(12), 300 / 4096, False, 1))
    payoffs = [game.payoff(mask.present) for mask in masks]
    estimator.seed = 2
    with pytest.raises(ValueError, match="seed and grouping"):
        estimator.estimate_attributions(masks, payoffs, OwenAggregator())


def test_a_cut_ordering_is_left_out() -> None:
    game = reference_games(12)[2]
    estimator = _owen_estimator(GROUPS_12, 4)
    masks = list(estimator.sample_masks(_players(12), 300 / 4096, False, 4))
    payoffs = [game.payoff(mask.present) for mask in masks]
    full = estimator.estimate_attributions(masks, payoffs, OwenAggregator())
    cut = estimator.estimate_attributions(masks[:-5], payoffs[:-5], OwenAggregator())
    # Each complete unit sums to v(N) - v(empty), so the mean does too.
    assert sum(cut) == pytest.approx(payoffs[0] - payoffs[1], abs=1e-9)
    assert full != cut


def test_standard_errors_are_for_owen_only() -> None:
    masks = list(_estimator().sample_masks(_players(4), 1.0, False, 0))
    with pytest.raises(ValueError, match="owen only"):
        _estimator().standard_errors(masks, [0.0] * len(masks), ShapleyAggregator())


def test_one_player_gets_the_whole_gap() -> None:
    estimator = _owen_estimator([0], 0)
    masks = list(estimator.sample_masks(_players(1), 1.0, False, 0))
    values = estimator.estimate_attributions(masks, [3.0, 1.0], OwenAggregator())
    assert values == [2.0]


def test_no_complete_ordering_gives_zeros_without_intervals(
    caplog: pytest.LogCaptureFixture,
) -> None:
    estimator = _owen_estimator([[0, 1, 2], [3, 4, 5]], 0)
    masks = list(estimator.sample_masks(_players(6), 4 / 64, False, 0))
    payoffs = [float(sum(mask.present)) for mask in masks]
    with caplog.at_level(logging.WARNING, logger="mllm_shap"):
        values = estimator.estimate_attributions(masks, payoffs, OwenAggregator())
    errors = estimator.standard_errors(masks, payoffs, OwenAggregator())
    assert values == [0.0] * 6
    assert errors == [float("inf")] * 6
    assert "no complete ordering" in caplog.text


def test_one_ordering_has_no_interval() -> None:
    estimator = _owen_estimator([[0, 1, 2], [3, 4, 5]], 0)
    estimator.antithetic = False
    # The grand and empty coalitions plus the five proper prefixes of one ordering.
    masks = list(estimator.sample_masks(_players(6), 7 / 64, False, 0))
    payoffs = [float(sum(mask.present)) for mask in masks]
    values = estimator.estimate_attributions(masks, payoffs, OwenAggregator())
    assert values == pytest.approx([1.0] * 6)
    assert (
        estimator.standard_errors(masks, payoffs, OwenAggregator())
        == [float("inf")] * 6
    )
