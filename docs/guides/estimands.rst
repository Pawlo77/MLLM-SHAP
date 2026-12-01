Using estimand aggregators
==========================

Estimand aggregators (:mod:`mllm_shap.estimation.estimands`) turn coalition masks and
payoffs :math:`v(S)` into attributions. Each run records the estimand's label, so
Banzhaf output is never reported as Shapley. Below: coalition weights, the run label,
partial samples and semivalues. :doc:`getting_started` shows the two disagreeing on a
majority game.

Coalition weights
-----------------

The weight each estimand gives a marginal contribution
:math:`v(S \cup \{i\}) - v(S)` with :math:`|S| = k`:

.. code-block:: python

   from mllm_shap import BanzhafAggregator, ShapleyAggregator

   shapley = ShapleyAggregator()
   banzhaf = BanzhafAggregator()

   n = 4
   for k in range(n):
       print(
           f"k={k}",
           round(shapley.coalition_weight(k, n), 6),
           round(banzhaf.coalition_weight(k, n), 6),
       )

.. guide-result:: estimands_coalition_weights

Shapley weights sum to one over each player's coalitions, which makes the values
efficient. Banzhaf weights are uniform, :math:`1/2^{n-1}`.

Choosing the estimand of a run
------------------------------

``explanation.estimand`` picks the aggregator over the same coalitions and payoffs.
The result and the manifest carry the label:

.. code-block:: python

   from mllm_shap import (
       ConversationSnapshot,
       ExplainConfig,
       ExplainRunner,
       Message,
       Role,
       Turn,
   )

   snapshot = ConversationSnapshot.from_turns((
       Turn(messages=(Message(role=Role.USER, text="cancel my old plan"),)),
   ))
   for estimand in ("shapley", "banzhaf"):
       config = ExplainConfig.model_validate({
           "backend": {"kind": "mock", "model_id": "stub"},
           "explanation": {
               "estimator": "exact",
               "estimand": estimand,
               "absence_policy": "pad",
               "archive": {"path": ""},
           },
       })
       output = ExplainRunner(config).explain_sync(snapshot)
       print(
           output.result.estimand.value,
           output.manifest.estimand.value,
           tuple(round(value, 4) for value in output.result.values),
       )

.. guide-result:: estimands_run_label

JSON manifests use :data:`~mllm_shap.domain.estimands.EstimandWire`: ``"shapley"``,
``"banzhaf"``, ``"beta_shapley"`` or ``"weighted_banzhaf"``.

Partial samples
---------------

Below the full table, both are estimated per coalition size: mean payoff with a
player minus mean without it. Shapley weights sizes equally, Banzhaf by their binomial
probabilities, each renormalized over sizes that have both means. Both converge as
coverage grows; efficiency holds exactly only on the full table and for ``leverage``.
Formulas: :ref:`theory-partial-samples`; consequences: :doc:`choosing_an_estimator`.

Semivalues
----------

``beta_shapley`` and ``weighted_banzhaf`` change only the weight per coalition size
(:doc:`../theory/estimands`). Options go under ``plugin_options``; they run with
``mc``, ``exact``, ``permutation``, ``lime`` or ``loo``:

.. code-block:: yaml

   explanation:
     estimand: beta_shapley
     estimator: mc
     plugin_options:
       beta_shapley: {alpha: 4.0, beta: 1.0}     # alpha = beta = 1 is Shapley

``weighted_banzhaf`` takes ``p`` (default 0.3; 0.5 is Banzhaf). Both read the same
sampled coalitions as Shapley, so an archived run can be reanalyzed or replayed for
another estimand if the estimator matches.

Notebooks: :doc:`../notebooks/estimands_toy_game` (majority and additive games) and
:doc:`../notebooks/estimators_semivalues_uncertainty`. Theory:
:doc:`../theory/shapley_values`, :doc:`../theory/estimands`,
:doc:`../theory/cooperative_games`. API: :doc:`../api/estimation`.
