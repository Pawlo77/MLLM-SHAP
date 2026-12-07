"""Permutation sampling with antithetic orderings.

Every prefix of random orderings is evaluated. An antithetic ordering is the reverse
of its partner, so its prefixes are the complements of the partner's, which cancels
part of the noise. Prefixes feed the estimand aggregator, so any estimand works; for
``owen`` orderings keep groups together and their mean marginals have standard errors.

@domain estimation
@see [[knowledge/architecture/estimation]]
@tested-by [[tests/estimation/test_permutation.py]]
"""

import logging
import math
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from ..domain.coalition import CoalitionMask
from ..domain.estimands import Estimand
from ..domain.players import GroupTree, PlayerSet
from ..protocols.estimand import EstimandAggregator
from ..protocols.plugin import PluginOptions
from ._shared import (
    _SnapshotEstimator,
    compute_mc_num_samples,
    mask_int_to_present,
    present_to_mask_int,
)
from .estimands.owen import group_tree, owen_values_exact

if TYPE_CHECKING:
    from ..plugins.context import PluginContext

logger = logging.getLogger(__name__)


class PermutationOptions(PluginOptions):
    """Permutation sampling options."""

    antithetic: bool = True
    """Pair every ordering with its reverse."""


def owen_order(tree: GroupTree, rng: np.random.Generator) -> list[int]:
    """Return one ordering that keeps every group contiguous, siblings shuffled."""
    if isinstance(tree, int):
        return [tree]
    return [p for i in rng.permutation(len(tree)) for p in owen_order(tree[i], rng)]


def owen_prefix_count(tree: GroupTree) -> int:
    """Return how many coalitions are prefixes of some grouped ordering.

    A prefix holds some children whole and at most one child's proper prefix.
    """
    if isinstance(tree, int):
        return 2
    whole = 1 << len(tree)
    return whole + sum((whole >> 1) * (owen_prefix_count(c) - 2) for c in tree)


def _owen_units(
    tree: GroupTree, num_players: int, budget: int, seed: int, antithetic: bool
) -> Iterator[tuple[list[list[int]], list[int]]]:
    """Walk grouped orderings as the sampler does, one unit at a time.

    A unit is an ordering and, with ``antithetic``, its reverse. Each step yields
    the unit and the prefixes it adds; prefixes seen before are skipped and the walk
    stops at ``budget`` coalitions, the empty and grand ones included.
    """
    seen = {0, (1 << num_players) - 1}
    rng = np.random.default_rng(seed)
    while len(seen) < budget:
        order = owen_order(tree, rng)
        orders = [order, order[::-1]] if antithetic else [order]
        new: list[int] = []
        for ordering in orders:
            key = 0
            for player in ordering[:-1]:
                key |= 1 << player
                if key not in seen and len(seen) < budget:
                    seen.add(key)
                    new.append(key)
        yield orders, new


class PermutationEstimator(_SnapshotEstimator):
    """Sample orderings, evaluate their prefixes and delegate to the estimand."""

    options_model: ClassVar[type[PluginOptions]] = PermutationOptions
    """Options accepted from ``explanation.plugin_options``."""

    def __init__(self, context: "PluginContext | None" = None) -> None:
        """Read ``antithetic`` and, for an ``owen`` run, the grouping and seed."""
        super().__init__(context)
        options = PermutationOptions.model_validate(context.options if context else {})
        self.antithetic = options.antithetic
        explanation = context.config.explanation if context else None
        owen = explanation is not None and explanation.estimand is Estimand.OWEN
        # None samples unrestricted orderings; the seed lets estimates replay them.
        self.groups = explanation.groups if owen and explanation else None
        self.seed = explanation.seed if explanation else 0

    @property
    def name(self) -> str:
        """Return the registered estimator identifier."""
        return "permutation"

    def sample_masks(
        self,
        player_set: PlayerSet,
        budget_fraction: float,
        include_minimal_masks: bool,
        seed: int,
    ) -> Iterator[CoalitionMask]:
        """Yield the grand and empty coalitions, then the prefixes of each ordering.

        Prefixes already yielded are skipped, so the count never exceeds the budget.
        """
        num_players = player_set.num_players
        budget = compute_mc_num_samples(
            num_players, budget_fraction, include_minimal_masks
        )
        grand = (True,) * num_players
        empty = (False,) * num_players
        yield CoalitionMask.from_sequence(grand)
        yield CoalitionMask.from_sequence(empty)
        if self.groups is not None:
            self.seed = seed
            tree = group_tree(self.groups, num_players)
            budget = min(budget, owen_prefix_count(tree))
            for _, new in _owen_units(tree, num_players, budget, seed, self.antithetic):
                for key in new:
                    yield CoalitionMask.from_sequence(
                        mask_int_to_present(key, num_players)
                    )
            return
        seen = {present_to_mask_int(grand), present_to_mask_int(empty)}
        rng = np.random.default_rng(seed)
        yielded = 2
        while yielded < budget:
            order = rng.permutation(num_players)
            orders = [order, order[::-1]] if self.antithetic else [order]
            for ordering in orders:
                present = [False] * num_players
                for player in ordering[:-1]:
                    present[int(player)] = True
                    key = present_to_mask_int(present)
                    if key in seen or yielded >= budget:
                        continue
                    seen.add(key)
                    yielded += 1
                    yield CoalitionMask.from_sequence(tuple(present))

    def estimate_attributions(
        self,
        masks: Sequence[CoalitionMask],
        payoffs: Sequence[float],
        aggregator: EstimandAggregator,
    ) -> list[float]:
        """Return Owen means over the sampled orderings, else the estimand's values."""
        if aggregator.estimand is not Estimand.OWEN:
            return super().estimate_attributions(masks, payoffs, aggregator)
        return self._owen_estimate(masks, payoffs)[0]

    def standard_errors(
        self,
        masks: Sequence[CoalitionMask],
        payoffs: Sequence[float],
        aggregator: EstimandAggregator,
    ) -> list[float]:
        """Return the standard error of each Owen mean over independent units.

        Raises:
            ValueError: For an estimand other than ``owen``, whose values come from
                correlated prefixes.
        """
        if aggregator.estimand is not Estimand.OWEN:
            msg = "estimator 'permutation' reports standard errors for owen only"
            raise ValueError(msg)
        return self._owen_estimate(masks, payoffs)[1]

    def _owen_estimate(
        self, masks: Sequence[CoalitionMask], payoffs: Sequence[float]
    ) -> tuple[list[float], list[float]]:
        """Replay the orderings behind ``masks`` and average their marginals.

        Once every grouped prefix is in, the values are exact. Otherwise the walk
        replays with the masks' count as its budget, so it adds the same prefixes
        in the same order; a unit cut off by the budget or the stopping rule is
        left out.

        Raises:
            ValueError: If the masks are not those this seed and grouping draw.
        """
        num_players = len(masks[0].present)
        tree = group_tree(self.groups, num_players)
        lookup = {
            present_to_mask_int(mask.present): payoff
            for mask, payoff in zip(masks, payoffs, strict=True)
        }
        if len(lookup) >= owen_prefix_count(tree):
            exact = owen_values_exact([m.present for m in masks], payoffs, tree)
            return exact, [0.0] * num_players
        mismatch = ValueError(
            "permutation masks were not drawn with this seed and grouping; "
            "reanalyze with the archived explanation.seed and groups"
        )
        units: list[np.ndarray] = []
        walked = {0, (1 << num_players) - 1}
        for orders, new in _owen_units(
            tree, num_players, len(lookup), self.seed, self.antithetic
        ):
            walked.update(new)
            if not lookup.keys() >= walked:
                raise mismatch
            prefixes = {
                sum(1 << p for p in ordering[:size])
                for ordering in orders
                for size in range(1, num_players)
            }
            if not walked >= prefixes:
                continue
            unit = np.zeros(num_players)
            for ordering in orders:
                key = 0
                for player in ordering:
                    previous = lookup[key]
                    key |= 1 << player
                    unit[player] += (lookup[key] - previous) / len(orders)
            units.append(unit)
        if walked != lookup.keys():
            raise mismatch
        if not units:
            logger.warning(
                "no complete ordering among %d coalitions; owen values are 0. "
                "Raise the budget.",
                len(lookup),
            )
            return [0.0] * num_players, [math.inf] * num_players
        stacked = np.stack(units)
        errors = (
            stacked.std(axis=0, ddof=1) / math.sqrt(len(units))
            if len(units) > 1
            else np.full(num_players, math.inf)
        )
        return stacked.mean(axis=0).tolist(), errors.tolist()
