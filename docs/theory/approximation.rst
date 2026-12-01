Approximate estimation
======================

:doc:`exact` costs :math:`2^n` model calls; the samplers ``mc``, ``complementary`` and
``neyman_cc`` score a budget of coalitions instead. Regression estimators:
:doc:`regression_estimators`.

Budget model
------------

``budget`` takes one key; counts include the empty and grand coalitions.

.. list-table::
   :header-rows: 1

   * - Key
     - Coalitions evaluated
   * - ``fraction`` in :math:`(0, 1]`
     - :math:`\lfloor f\,2^n \rfloor`
   * - ``evaluations``
     - the given count, at most :math:`2^n`
   * - ``per_player`` :math:`\alpha`
     - :math:`\lceil \alpha n \rceil`, as ``evaluations``

Past about 20 players a fraction of :math:`2^n` is meaningless, so the literature budgets
in multiples of :math:`n`. Floors: 2 for ``mc``, :math:`2n + 2` for the paired estimators,
which round down to whole pairs. :math:`v(N)` comes from the base generation at no extra call.

Example: "Cancel my old phone plan today" (:math:`n = 6`) with ``per_player: 4`` scores 24
of 64 coalitions. ``mc`` spends 14 on the empty, grand, six one-word and six five-word
coalitions, then draws 10. ``complementary`` spends 14 on :math:`(N, \emptyset)` and the six
singleton pairs, then draws 5 pairs.

Monte Carlo
-----------

``mc`` evaluates the empty, grand, singleton and :math:`(n-1)`-player coalitions. Then it
draws a size uniformly among sizes with unseen coalitions, and an unseen coalition of that
size (Stratified SVARM). The estimand plugin aggregates, so the same masks give Shapley or
Banzhaf values.

.. _theory-partial-samples:

What the aggregator computes from partial samples
-------------------------------------------------

A complete table gives the exact value. On a partial sample, let :math:`\bar v^{+}_{i,\ell}`
be the mean payoff of sampled size-:math:`(\ell + 1)` coalitions containing :math:`i`, and
:math:`\bar v^{-}_{i,\ell}` that of sampled size-:math:`\ell` coalitions without it. With
:math:`L_i` the strata having both means and :math:`p_\ell` the stratum probability
(:math:`1/n` for Shapley, :math:`\binom{n-1}{\ell} / 2^{n-1}` for Banzhaf):

.. math::

   \hat\phi_i = \frac{\sum_{\ell \in L_i} p_\ell\,
   (\bar v^{+}_{i,\ell} - \bar v^{-}_{i,\ell})}{\sum_{\ell \in L_i} p_\ell}

A player with no such stratum gets 0 and a warning. The estimate is consistent but biased at
low coverage, since missing strata inherit the observed mean difference. Efficiency holds
exactly only on the full table, for ``leverage`` and with ``explanation.efficiency: additive``.

Complementary contributions
---------------------------

``complementary`` evaluates pairs :math:`(S, N\setminus S)` and records
:math:`u = v(S) - v(N\setminus S)`. Players in :math:`S` add :math:`u` to cell
:math:`C_{i,|S|}`; the others subtract it from :math:`C_{i,n-|S|}`. :math:`M_{i,j}` counts
player :math:`i` in size-:math:`j` coalitions.

.. figure:: /_static/theory_complementary_pair.svg
   :alt: Coalition S keeps Cancel and plan, its complement the other four words; u is
         added to column 2 for Cancel and plan and subtracted from column 4 for the rest.
   :width: 100%

   Illustrative. One complementary pair over the running example.

.. math::

   \hat\phi_i = \frac{1}{n} \sum_{j=1}^{n} \frac{C_{i,j}}{M_{i,j}}

Column :math:`j = n` comes only from :math:`(N, \emptyset)`, sampled once, and gives every
player :math:`(v(N) - v(\emptyset))/n`, its :math:`S = N\setminus\{i\}` marginal. Masks pair
with complements by value, so order does not matter.

An empty cell (:math:`M_{i,j} = 0`) contributes zero and biases small budgets. So after
:math:`(N, \emptyset)` and the singleton pairs, for each size :math:`2 \le \ell \le n/2` the
sampler draws pairs over blocks of :math:`\ell` players that partition the players; every
player then sits on both sides at that size. That costs about :math:`n \ln n` pairs; below
it, random pairs follow and a warning names the empty sizes.

Neyman allocation
-----------------

``neyman_cc`` samples complementary pairs in two phases:

1. **Initial sampling.** After the boundary and singleton pairs, passes fill every cell
   :math:`M_{i,j}` up to :math:`m_{\text{init}}` times, capped by the
   :math:`\binom{n-1}{j-1}` size-:math:`j` coalitions containing :math:`i`. A pass draws once
   per player at one size, uniformly among that size's coalitions containing the player.
   Passes run size by size; the phase ends when every feasible cell is full, a pass adds
   nothing, or the next pass does not fit.
2. **Allocation.** The rest goes to sizes :math:`j \ge \lceil n/2 \rceil` in proportion to
   estimated standard deviations, capped by each size's unsampled pairs. If every variance
   is zero, pairs follow the unsampled counts.

With the cell variance of the :math:`u` values

.. math::

   \hat\sigma^2_{i,j} = \frac{1}{M_{i,j}-1}
   \left(\sum u^2 - \frac{(\sum u)^2}{M_{i,j}}\right),

pairs with larger side :math:`j` get the Neyman share

.. math::

   \hat M_j \propto
   \sqrt{
     \sum_{i} \frac{\hat\sigma^2_{i,j}}{j}
     + \sum_{i} \frac{\hat\sigma^2_{i,n-j}}{n-j}
   }

A pair puts :math:`i` on the size-:math:`j` side with probability :math:`j/n`, so the rule
minimises :math:`\sum \hat\sigma^2_{i,c} / M_{i,c}` for a fixed number of pairs. At
:math:`j = n/2` the two sides are one column, counted once as
:math:`\sum_i \hat\sigma^2_{i,j} / n`. If phase one uses the whole budget, ``neyman_cc``
behaves like ``complementary``.

Allocation needs phase-one payoffs:
:meth:`~mllm_shap.estimation.neyman.NeymanEstimator.sample_masks`,
:meth:`~mllm_shap.estimation.neyman.NeymanEstimator.begin_allocation`, then
:meth:`~mllm_shap.estimation.neyman.NeymanEstimator.sample_allocation_masks`.
:class:`~mllm_shap.ExplainRunner` runs both phases of any
:class:`~mllm_shap.protocols.estimator.TwoPhaseEstimator`.

Coalition sizes drawn
---------------------

At :math:`n = 10` and ``per_player: 8`` (80 of 1,024 coalitions); a toy game feeds Neyman's
second phase:

.. code-block:: python

   from collections import Counter

   import matplotlib.pyplot as plt
   import numpy as np

   from mllm_shap import (
       ComplementaryEstimator,
       MonteCarloEstimator,
       NeymanEstimator,
       PlayerSet,
   )

   n = 10
   players = PlayerSet(player_ids=tuple(f"p{i}" for i in range(n)))
   fraction = 8 * n / 2**n  # what budget.per_player: 8 passes to the samplers

   def payoff(mask):  # toy game: player weights plus a pair bonus
       present = mask.present
       return sum(i for i in range(n) if present[i]) / n + 2.0 * (present[0] and present[1])

   neyman = NeymanEstimator()
   phase_one = list(neyman.sample_masks(players, fraction, False, seed=42))
   neyman.begin_allocation(phase_one, [payoff(mask) for mask in phase_one])
   samples = {
       "mc": MonteCarloEstimator().sample_masks(players, fraction, False, seed=42),
       "complementary": ComplementaryEstimator().sample_masks(
           players, fraction, False, seed=42
       ),
       "neyman_cc": phase_one + list(neyman.sample_allocation_masks()),
   }
   fig, ax = plt.subplots(figsize=(6.4, 3.2))
   colors = ("#2a78d6", "#eb6834", "#1baf7a")
   for offset, (name, masks), color in zip((-0.27, 0, 0.27), samples.items(), colors):
       sizes = Counter(sum(mask.present) for mask in masks)
       counts = [sizes[size] for size in range(n + 1)]
       ax.bar(np.arange(n + 1) + offset, counts, 0.27, color=color, label=name)
   ax.set(xlabel="coalition size |S|", ylabel="coalitions drawn", xticks=range(n + 1))
   ax.yaxis.get_major_locator().set_params(integer=True)
   ax.spines[["top", "right"]].set_visible(False)
   ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1))

.. guide-result:: theory_approximation_sizes
   :figure:
   :caption: Coalition sizes drawn at 80 evaluations, n = 10
   :alt: Bars of coalitions drawn per size. mc and complementary cover sizes 0 to 10;
         neyman_cc skips sizes 4 to 6.

Seed 42, ``mllm-shap`` 0.11.1. All three take every one-word and nine-word coalition.
``neyman_cc`` spends phase one on sizes 2, 3, 7 and 8, so at this budget it never sees sizes
4 to 6.

.. _theory-choosing-a-budget:

Choosing a budget
-----------------

Convergence depends on the game. :doc:`../guides/estimator_benchmark` tabulates each
estimator's error at :math:`2n` to :math:`32n` coalitions on five reference games; repeat it
on a similar game, or on the prompt with a cheap backend and ``exact`` as reference. Target
errors and stopping: :doc:`uncertainty`.

References
----------

- Zhang, J., Sun, Q., Liu, J., Xiong, L., Pei, J., Ren, K. (2023). Efficient
  Sampling Approaches to Shapley Value Approximation. *Proc. ACM Manag. Data*
  1(1). https://doi.org/10.1145/3588728
- Neyman, J. (1934). On the Two Different Aspects of the Representative Method.
  *J. R. Stat. Soc.* 97(4). https://doi.org/10.2307/2342192
- Castro, J., Gómez, D., Tejada, J. (2009). Polynomial calculation of the Shapley
  value based on sampling. *Comput. Oper. Res.* 36(5).
  https://doi.org/10.1016/j.cor.2008.04.004
- Mitchell, R., Cooper, J., Frank, E., Holmes, G. (2022). Sampling Permutations
  for Shapley Value Estimation. *Journal of Machine Learning Research* 23(43).
- Goldshmidt, R., Horovicz, M. (2024). TokenSHAP: Interpreting Large Language
  Models with Monte Carlo Shapley Value Estimation. arXiv:2407.10114.
  https://arxiv.org/abs/2407.10114

Further reading
---------------

- Exact reference path: :doc:`exact`
- Estimand definitions: :doc:`estimands`
- Usage: :doc:`../guides/approximation`
- API: :doc:`../api/estimation`
