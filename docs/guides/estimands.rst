Using estimand aggregators
==========================

Estimand aggregators (:mod:`mllm_shap.estimation.estimands`) turn coalition masks and
payoffs :math:`v(S)` into attributions. Each run records the estimand, so Banzhaf output
is never reported as Shapley. :doc:`getting_started` shows Shapley and Banzhaf disagreeing
on a majority game.

Coalition weights
-----------------

Weight of a marginal contribution :math:`v(S \cup \{i\}) - v(S)` with :math:`|S| = k`:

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

Shapley weights sum to one over each player's coalitions, so values add up. Banzhaf
weights are uniform, :math:`1/2^{n-1}`.

Choosing the estimand of a run
------------------------------

``explanation.estimand`` picks the aggregator for the same coalitions and payoffs. Result
and manifest carry the label:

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
       Turn(messages=(Message(role=Role.USER, text="Cancel my old phone plan today"),)),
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
``"banzhaf"``, ``"beta_shapley"``, ``"weighted_banzhaf"`` or ``"owen"``.

Below the full table both are estimated per coalition size:
:ref:`theory-partial-samples`.

Semivalues
----------

``beta_shapley`` and ``weighted_banzhaf`` change only the weight per coalition size
(:doc:`../theory/estimands`). They run with ``mc``, ``exact``, ``permutation``, ``lime`` or
``loo``; options go under ``plugin_options``:

.. code-block:: yaml

   explanation:
     estimand: beta_shapley
     estimator: mc
     plugin_options:
       beta_shapley: {alpha: 4.0, beta: 1.0}     # alpha = beta = 1 is Shapley

``weighted_banzhaf`` takes ``p`` (default 0.3; 0.5 is Banzhaf). Both read the coalitions
Shapley reads, so an archived run can be reanalyzed or replayed for another estimand with
the same estimator.

Owen values
-----------

``owen`` gives values that respect a nested grouping of the players
(:doc:`../theory/estimands`). ``explanation.groups`` lists player indices in nested
lists, each player once; it runs with ``exact`` or ``permutation``:

.. code-block:: yaml

   explanation:
     estimand: owen
     estimator: permutation
     groups: [[0, 1, 2], [3, [4, 5]], [6, 7]]   # [0, 1, ..., 7] is Shapley
     stderr: true
     budget: {evaluations: 400, stop: {max_ci_width: 0.05}}

Without ``groups``, the ``phrases`` partition supplies them: its players are the words of
``tokens`` or ``sgpa_segments`` (option ``words``, their options in ``words_options``),
nested by message, sentence and phrase from a spaCy dependency parse (extra ``syntax``,
pipeline ``model``, default ``en_core_web_sm``). A phrase is a subtree ``depth`` levels
below the sentence root (default 1); the same text typed or spoken gets the same groups.

.. code-block:: yaml

   explanation:
     estimand: owen
     estimator: exact
     players: phrases
     plugin_options:
       phrases: {words: sgpa_segments, words_options: {transcript: align_only}}

Plots number each label with its top-level group, as in ``[2] France``. With
``permutation`` it reports standard errors and stops on ``max_ci_width``. Reanalysis
needs the archived seed and grouping; an ``exact`` archive can be reanalyzed under any
grouping.

Notebooks: :doc:`../notebooks/estimands_toy_game` (majority and additive games) and
:doc:`../notebooks/estimators_semivalues_uncertainty`. Theory:
:doc:`../theory/shapley_values`, :doc:`../theory/estimands`,
:doc:`../theory/cooperative_games`. API: :doc:`../api/estimation`.
