Choosing an estimator
=====================

Each requested coalition costs one model generation; cache hits are free. Pick the
estimator, then its budget; the table at the end is the reference. Code: :doc:`approximation`;
formulas: :doc:`../theory/approximation` and :doc:`../theory/regression_estimators`.

Picking an estimator
--------------------

.. figure:: /_static/estimator_flowchart.svg
   :alt: Flowchart. At most 10 players or 2 to the n generations affordable: exact.
         Otherwise, Banzhaf index: kernel_banzhaf. Otherwise, values must add up:
         leverage. Otherwise, scikit-learn and a longer prompt: proxy. Otherwise mc.
         A side box lists the baselines permutation, lime and loo.
   :width: 640px

   Illustrative, condensed from :ref:`the decision table <which-to-choose>`.

``base_value`` and ``grand_value`` are evaluated exactly. With ``identity``
normalization the values sum to ``grand_value - base_value`` under ``leverage`` and on
the full table; otherwise the gap shrinks as the budget grows. Errors against budget:
:doc:`estimator_benchmark`; adapting them to your prompts:
:ref:`theory-choosing-a-budget`.

What a budget costs
-------------------

``budget.fraction`` scales the :math:`2^n` coalitions of the full table. The snippet
plots what each estimator requests at 10 %:

.. code-block:: python

   import matplotlib.pyplot as plt

   from mllm_shap import (
       ComplementaryEstimator,
       ExactEstimator,
       MonteCarloEstimator,
       NeymanEstimator,
       PlayerSet,
   )

   sizes = range(4, 15)
   estimators = {  # label: (estimator, budget.fraction, marker)
       "exact (full table)": (ExactEstimator(), 1.0, "o"),
       "complementary, leverage, kernel_banzhaf, proxy": (ComplementaryEstimator(), 0.1, "s"),
       "mc": (MonteCarloEstimator(), 0.1, "."),
       "neyman_cc, phase one": (NeymanEstimator(), 0.1, "^"),
   }
   figure, axis = plt.subplots(figsize=(6.5, 3.5), layout="constrained")
   for label, (estimator, fraction, marker) in estimators.items():
       counts = [
           sum(1 for _ in estimator.sample_masks(
               PlayerSet(player_ids=tuple(f"p{i}" for i in range(n))), fraction, False, 0
           ))
           for n in sizes
       ]
       axis.plot(sizes, counts, marker=marker, label=label)
   axis.set(yscale="log", xlabel="players n", ylabel="coalitions requested")
   axis.legend(fontsize="small")

.. guide-result:: choosing_budget_counts
   :figure:
   :caption: Coalitions requested at budget.fraction 0.1 (seed 0)
   :alt: Log-scale line plot of coalitions requested against players n from 4 to 14.
         exact grows as 2 to the n; mc stays at a tenth of it; the paired estimators
         follow mc above their 2n + 2 floor; neyman_cc phase one grows more slowly.

Up to :math:`n = 7` the paired estimators sit on their :math:`2n + 2` floor, which
keeps every singleton pair, and they round odd counts down to whole pairs; ``mc``'s
floor is 2. ``neyman_cc`` shows phase one; the runner adds phase two up to the same
budget. ``output.metrics.executed`` counts the backend calls left after deduplication
and the base generation.

Past about 25 players any fraction of :math:`2^n` is more coalitions than a backend
can serve. Set the count instead (one budget key per run):

- ``budget.evaluations: 2000``: 2000 coalitions, empty and grand included.
- ``budget.per_player: 4``: :math:`\lceil 4n \rceil` coalitions.

Floors and the :math:`2^n` ceiling still apply; ``exact`` accepts only
``fraction: 1.0``.

.. code-block:: yaml

   explanation:
     estimator: leverage
     budget:
       per_player: 4

A run that plans more than :math:`2^{\text{max\_players}}` coalitions
(``explanation.max_players``, default 24), so any full-table run on more players,
raises :exc:`~mllm_shap.errors.ConfigError` before any model call. Lower the budget,
coarsen the players or raise the limit.

Standard errors
---------------

``explanation.stderr: true`` adds a standard error per value (``stderr`` in the
JSON); ``value ± 1.96 * stderr`` is a 95% interval (1.96: the normal 97.5%
quantile). Only ``mc`` (size-strata variance, finite-population correction) and
``exact`` (zero) have one. On the test suite's reference games, ``mc`` intervals
covered the exact value in 92 to 97% of seeds at 10 to 25% budget. It needs
``efficiency: none`` and the ``identity`` normalizer; ``reanalyze`` recomputes it.
``permutation`` has none: the prefixes of one ordering are correlated, and the same
formula covered only 60 to 82%.

Stopping early
--------------

``budget.stop`` ends sampling early; the budget stays the cap. Every
``check_every`` coalitions (default 16), after ``min_evaluations`` (default
:math:`2(n + 1)`), it stops when:

- every 95% interval is at most ``max_ci_width`` wide (``mc`` only);
- or the ``top_k_stable`` largest players match the previous check (``mc``,
  ``permutation``).

On the reference games it saved only 0 to 7% of evaluations at equal error; use it
to reach a target width. :doc:`../notebooks/estimators_semivalues_uncertainty` runs it, the
standard errors and the budget planner on a toy game.

.. code-block:: yaml

   explanation:
     estimator: mc
     budget: {fraction: 0.5, stop: {max_ci_width: 0.2, check_every: 16}}

Pairwise interactions
---------------------

:func:`~mllm_shap.explain_interactions` (extra ``interactions``) returns the order-2
``k-SII`` matrix via ``shapiq``; a positive entry means two players are worth more
together than apart. It scores all :math:`2^n` coalitions, so keep inputs short; an
archive or the ``replay`` backend serves repeats without the model. ``index`` picks
other indices such as ``FSII`` (Faith-SHAP). The result has player ids, their words
in ``labels`` and ``top(k)`` for the largest pairs.

.. _which-to-choose:

Which to choose
---------------

1. Count players: ``len(TokenPartitioner().partition(snapshot).player_ids)``.
2. If :math:`2^n` generations are affordable, use ``exact``.
3. Otherwise start with ``proxy`` or ``leverage`` (``kernel_banzhaf`` for Banzhaf)
   at ``per_player: 8`` and run two seeds.
4. Raise the budget while the top players still change between seeds.
5. Record estimator and budget with the results; the run manifest does
   (:doc:`pipeline`).

.. list-table::
   :header-rows: 1
   :widths: 24 22 18 36

   * - Situation
     - ``estimator``
     - ``budget.fraction``
     - Why
   * - Up to about 10 players, or a reference to validate other runs
     - ``exact``
     - ``1.0`` (required)
     - Exact values; efficiency holds; :math:`2^n` generations
   * - You report the Banzhaf index
     - ``kernel_banzhaf``
     - ``per_player: 8`` or more
     - Regression on paired uniform samples; lowest Banzhaf error from
       :math:`4n` coalitions; ``mc`` is the sampler alternative
   * - Shapley on a longer prompt, scikit-learn available
     - ``proxy``
     - ``per_player: 8`` or more
     - Lowest Shapley error from :math:`8n` coalitions on the benchmark games;
       also computes Banzhaf; fits trees on every aggregation
   * - Shapley, values must add up to :math:`v(N) - v(\emptyset)`
     - ``leverage``
     - ``per_player: 4`` or more
     - Efficient at every budget by construction; second-lowest error from
       :math:`8n`; Shapley only
   * - Shapley, no extra dependency, payoffs cheap
     - ``mc``
     - ``per_player: 8`` or more
     - Every sample updates every player; no extra dependency
   * - Shapley, generous budget, payoff variance differs by coalition size
     - ``neyman_cc``
     - ``per_player: 16`` or more
     - Spends phase two where variance is high; better than ``complementary``
       from :math:`16n`
   * - Shapley and you want every coalition paired with its complement
     - ``complementary``
     - ``per_player: 16`` or more
     - Each pair :math:`(S, N \setminus S)` informs every player; pairs that
       cover every size cost about :math:`n \ln n` pairs
   * - The classic baseline of attribution papers, any estimand
     - ``permutation``
     - ``per_player: 8`` or more
     - Random orderings and their reverses, every prefix evaluated;
       ``plugin_options: {permutation: {antithetic: false}}`` draws plain orderings
   * - The surrogate baseline of faithfulness comparisons
     - ``lime``
     - ``per_player: 8`` or more
     - Weighted ridge on random subsets with the reference kernel; coefficients, not
       Shapley values; ignores the estimand and needs ``efficiency: none``
   * - A baseline any attribution method must beat
     - ``loo``
     - ``budget.evaluations: n + 2`` past ``max_players``
     - Leave-one-out, :math:`v(N) - v(N \setminus \{i\})`; :math:`n + 2`
       generations; not Shapley, so values need not add up
   * - Expensive backend (paid API, large model)
     - ``mc``
     - smallest that is stable
     - Re-run with two seeds; if the top players change, raise the budget
