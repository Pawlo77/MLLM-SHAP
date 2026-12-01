Using approximate estimators
============================

Approximate estimators sample coalitions under a budget and aggregate the payoffs.
Each sampler below runs on a toy game with a known answer; a plot then compares them.
Theory: :doc:`../theory/approximation`.

All take ``estimate_attributions(masks, payoffs, aggregator)``. Monte Carlo uses the
estimand's aggregator; complementary and Neyman use complementary-contribution (CC)
aggregation, Shapley only.

A toy game with a known answer
------------------------------

Five players add their weights; ``p0`` and ``p1`` together earn a bonus of 2. Exact
Shapley values: the weights, plus half the bonus each for ``p0`` and ``p1``:

.. code-block:: python

   from mllm_shap import (
       CoalitionMask,
       ComplementaryEstimator,
       ExactEstimator,
       MonteCarloEstimator,
       NeymanEstimator,
       PlayerSet,
       ShapleyAggregator,
   )

   player_set = PlayerSet(player_ids=("p0", "p1", "p2", "p3", "p4"))
   weights = (1.0, 0.5, 2.0, -1.0, 0.25)

   def payoff(mask: CoalitionMask) -> float:
       additive = sum(w for w, present in zip(weights, mask.present) if present)
       bonus = 2.0 if mask.present[0] and mask.present[1] else 0.0
       return additive + bonus

   exact = ExactEstimator()
   all_masks = list(exact.sample_masks(player_set, 1.0, False, seed=0))
   reference = exact.estimate_attributions(
       all_masks, [payoff(mask) for mask in all_masks], ShapleyAggregator()
   )
   print("coalitions:", len(all_masks))
   print("exact:", tuple(round(value, 4) for value in reference))

.. guide-result:: approximation_reference

Monte Carlo
-----------

.. code-block:: python

   estimator = MonteCarloEstimator()
   masks = list(estimator.sample_masks(
       player_set,
       budget_fraction=0.5,
       include_minimal_masks=True,
       seed=42,
   ))
   mc_values = estimator.estimate_attributions(
       masks,
       [payoff(mask) for mask in masks],
       ShapleyAggregator(),
   )
   print("samples:", len(masks))
   print("mc:", tuple(round(value, 4) for value in mc_values))

.. guide-result:: approximation_monte_carlo

The same masks with :class:`~mllm_shap.BanzhafAggregator` give the Banzhaf estimate.
``mc`` and ``proxy`` support both estimands, ``kernel_banzhaf`` Banzhaf only.

Complementary pairs
-------------------

.. code-block:: python

   estimator = ComplementaryEstimator()
   masks = list(estimator.sample_masks(
       player_set,
       budget_fraction=0.5,
       include_minimal_masks=True,
       seed=7,
   ))
   # The (N, empty) pair comes first, then the singleton pairs ({i}, N\{i}),
   # then pairs S, N\S. Order does not matter for aggregation: masks are
   # matched to their complements by value.
   cc_values = estimator.estimate_attributions(
       masks,
       [payoff(mask) for mask in masks],
       ShapleyAggregator(),
   )
   print("samples:", len(masks))
   print("complementary:", tuple(round(value, 4) for value in cc_values))

.. guide-result:: approximation_complementary

Neyman two-phase sampling
-------------------------

Phase two is drawn from the phase-one payoffs:

.. code-block:: python

   estimator = NeymanEstimator(initial_num_samples=2, use_standard_method=False)
   phase_one = list(estimator.sample_masks(
       player_set,
       budget_fraction=0.8,
       include_minimal_masks=False,
       seed=11,
   ))
   payoffs_one = [payoff(mask) for mask in phase_one]
   estimator.begin_allocation(phase_one, payoffs_one)

   phase_two = list(estimator.sample_allocation_masks())
   payoffs_two = [payoff(mask) for mask in phase_two]

   neyman_values = estimator.estimate_attributions(
       phase_one + phase_two,
       payoffs_one + payoffs_two,
       ShapleyAggregator(),
   )
   print("phase one:", len(phase_one), "phase two:", len(phase_two))
   print("neyman:", tuple(round(value, 4) for value in neyman_values))

.. guide-result:: approximation_neyman

:class:`~mllm_shap.ExplainRunner` runs both phases for ``neyman_cc``; the ``neyman``
config section sizes phase one.

Comparing the estimates
-----------------------

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np

   estimates = {
       "exact": reference,
       "mc": mc_values,
       "complementary": cc_values,
       "neyman": neyman_values,
   }
   positions = np.arange(len(player_set.player_ids))
   figure, axis = plt.subplots(figsize=(6.5, 3), layout="constrained")
   for offset, (label, values) in enumerate(estimates.items()):
       axis.bar(positions + 0.2 * (offset - 1.5), values, width=0.2, label=label)
   axis.axhline(0, color="black", linewidth=0.8)
   axis.set(xticks=positions, xticklabels=player_set.player_ids, ylabel="Shapley value")
   figure.legend(ncols=4, loc="outside upper center")

.. guide-result:: approximation_comparison
   :figure:
   :caption: Toy game: exact values and the three estimates above
   :alt: Grouped bars per player p0 to p4 for exact, mc, complementary and neyman.
         mc and complementary get the sign of p4 wrong, complementary gives p1 far
         less than its exact 1.5, and neyman stays closest to exact.

At 16 of 32 coalitions ``mc`` and ``complementary`` flip the sign of ``p4``, and
``complementary`` misses most of the bonus of ``p1``. ``neyman`` (24 coalitions) is
closest.

Configuration
-------------

Set the estimator and budget in :class:`~mllm_shap.ExplainConfig`:

.. code-block:: yaml

   explanation:
     estimator: neyman_cc
     budget:
       fraction: 0.8
     include_minimal_masks: false
     neyman:
       initial_num_samples: 2
       use_standard_method: false

Phase one size: ``neyman.initial_num_samples``, else ``neyman.initial_fraction``,
else a default from the player count. If phase one takes the whole budget, Neyman
aggregates it alone: up to :math:`2 + 2n` masks it scores what complementary scores,
and above that its error is often close (``examples/estimator_comparison.ipynb``
shows a game where it is larger). Every key: :doc:`config`.

Plugin resolution
-----------------

``explanation.estimator`` accepts the names registered under the
``mllm_shap.estimators`` entry-point group:

.. code-block:: python

   from mllm_shap import PluginGroup, PluginRegistry
   from mllm_shap.plugins import register_builtin_plugins

   registry = PluginRegistry()
   register_builtin_plugins(registry)
   print(registry.names(PluginGroup.ESTIMATORS))

.. guide-result:: approximation_plugins

Regression estimators and long prompts
--------------------------------------

``leverage`` (Shapley), ``kernel_banzhaf`` (Banzhaf) and ``proxy`` (both; extra
``mllm-shap[proxy]``) fit a regression, so a few multiples of :math:`n` coalitions suffice
(:doc:`../theory/regression_estimators`); set ``budget.per_player``. For long
prompts, ``players: sentences`` with ``explain_hierarchical`` scores paragraphs
first, then the sentences of the top ones:

.. code-block:: python

   from mllm_shap import (
       ConversationSnapshot, ExplainConfig, ExplainRunner, Message, Role, Turn,
   )

   text = "\n\n".join(
       " ".join(f"Point {p}.{k} is made here." for k in range(8)) for p in range(10)
   )
   snapshot = ConversationSnapshot.from_turns(
       (Turn(messages=(Message(role=Role.USER, text=text),)),)
   )
   config = ExplainConfig.model_validate({
       "backend": {"kind": "mock", "model_id": "mock"},
       "generation": {"max_new_tokens": 8},
       "explanation": {
           "estimator": "leverage",
           "players": "sentences",
           "budget": {"per_player": 4},
           "hierarchical": {"keep_fraction": 0.2},
       },
   })
   output = ExplainRunner(config).explain_hierarchical_sync(snapshot)
   print("groups kept:", output.kept_groups)
   print("coarse calls:", output.coarse.metrics.requested)
   print("fine calls:", output.fine.metrics.requested, "(flat game: 320)")

.. guide-result:: approximation_hierarchical

Choosing an estimator
---------------------

.. list-table::
   :header-rows: 1

   * - Estimator
     - Best when
     - Estimand support
     - Accuracy at low budget
     - Partial-sample caveat
   * - Monte Carlo (``mc``)
     - You need Banzhaf, or Shapley at low and medium budgets
     - Shapley, Banzhaf
     - Next to the regression estimators in :doc:`estimator_benchmark`
     - Not efficient below the full table; strata without both means are skipped
   * - Complementary (``complementary``)
     - Every coalition should be scored together with its complement
     - Shapley only
     - Converges more slowly than Monte Carlo from a budget of :math:`8n`
     - Not efficient below the full table
   * - Neyman (``neyman_cc``)
     - Generous budgets where payoff variance differs by coalition size
     - Shapley only (two-phase)
     - Close to complementary while phase one uses the whole budget
     - Phase-two allocation needs enough phase-one samples per size
   * - ``leverage``, ``kernel_banzhaf``, ``proxy``
     - Budgets of :math:`8n` and more
     - Shapley; Banzhaf; both
     - Lowest error in :doc:`estimator_benchmark`
     - ``leverage`` is efficient at every budget; ``proxy`` needs scikit-learn

:doc:`choosing_an_estimator` turns this into a flowchart and a decision table;
:doc:`estimator_benchmark` plots the measured errors.
