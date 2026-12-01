Getting started
===============

Install the package, aggregate a toy game, explain a short prompt and check the two
numbers every Shapley explanation is checked against.

Installation
------------

Python 3.12 or newer:

.. code-block:: bash

   pip install mllm-shap

From a clone (development uses `uv <https://docs.astral.sh/uv/>`_):

.. code-block:: bash

   git clone https://github.com/Pawlo77/MLLM-SHAP
   cd MLLM-SHAP
   make install

Your first aggregation
----------------------

A coalition mask says which players are present; the payoff :math:`v(S)` scores
that coalition. Estimand aggregators turn masks and payoffs into attributions. On a
three-player majority game Shapley and Banzhaf disagree:

.. code-block:: python

   from itertools import product

   from mllm_shap import BanzhafAggregator, ShapleyAggregator

   num_players = 3
   masks = [tuple(bits) for bits in product([False, True], repeat=num_players)]

   def majority_payoff(mask: tuple[bool, ...]) -> float:
       return 1.0 if sum(mask) >= 2 else 0.0

   payoffs = [majority_payoff(mask) for mask in masks]

   shapley = ShapleyAggregator().aggregate(masks, payoffs)
   banzhaf = BanzhafAggregator().aggregate(masks, payoffs)

   print("Shapley:", shapley)
   print("Banzhaf:", banzhaf)

.. guide-result:: getting_started_majority

Why they differ: :doc:`estimands`.

Explain a short prompt
----------------------

Build a :class:`~mllm_shap.ConversationSnapshot`, validate an
:class:`~mllm_shap.ExplainConfig` and call :class:`~mllm_shap.ExplainRunner`. The
``mock`` backend needs no model, GPU or extra:

.. code-block:: python

   import math

   from mllm_shap import (
       ConversationSnapshot,
       ExplainConfig,
       ExplainRunner,
       Message,
       Role,
       Turn,
   )

   snapshot = ConversationSnapshot.from_turns((
       Turn(messages=(Message(role=Role.USER, text="refund my order"),)),
   ))
   config = ExplainConfig.model_validate({
       "backend": {"kind": "mock", "model_id": "stub"},
       "explanation": {
           "estimator": "exact",
           "value_fn": "tfidf_cosine",
           "absence_policy": "pad",
           "archive": {"path": ""},  # keep this demo off disk
       },
   })
   output = ExplainRunner(config).explain_sync(snapshot)
   result = output.result

   print("values:", tuple(round(value, 4) for value in result.values))
   print("base_value v(empty):", round(result.base_value, 4))
   print("grand_value v(N):", round(result.grand_value, 4))
   # Efficiency: Shapley values sum to v(N) - v(empty).
   print(
       "efficient:",
       math.isclose(sum(result.values), result.grand_value - result.base_value),
   )

.. guide-result:: getting_started_explain

Each token of ``"refund my order"`` is a player. ``base_value`` is the payoff of the
fully masked prompt, ``grand_value`` of the full prompt, and Shapley values split the
difference. With the default ``identity`` normalizer this efficiency check holds for
every exact run; verify it first when an attribution looks wrong.

Without ``archive.path: ""`` the run is archived under ``./runs/{run_id}``, and a
re-run raises :exc:`~mllm_shap.errors.ArchiveExistsError` unless ``on_exists`` is
``overwrite`` (:doc:`config`).

Label results for archives
--------------------------

Each run carries a :class:`~mllm_shap.RunManifest` with the estimand, estimator,
value function and players. It round-trips through JSON:

.. code-block:: python

   from mllm_shap import parse_manifest

   restored = parse_manifest(output.manifest.to_dict())
   print("schema_version:", restored.schema_version)
   print("estimand:", restored.estimand.value)
   print("estimator:", restored.estimator)
   print("players:", restored.player_ids)

.. guide-result:: getting_started_manifest

Which estimator?
----------------

``exact`` scores all :math:`2^n` coalitions, so it suits short prompts only. For longer
inputs pick ``leverage``, ``proxy`` (extra ``proxy``), ``kernel_banzhaf``, ``mc``,
``complementary`` or ``neyman_cc`` with ``budget.per_player`` a few times the player
count. Decision table: :doc:`choosing_an_estimator`; code: :doc:`approximation`.

Next: :doc:`pipeline` (inside a run), :doc:`cli`, :doc:`config`, :doc:`backends`,
logging (:doc:`runtime`) and the notebooks in :doc:`../examples`.
