Exact estimation
================

:class:`~mllm_shap.estimation.exact.ExactEstimator` scores every coalition and hands the
payoffs to an estimand plugin: ground truth for sampling estimators on short prompts.

Enumeration scope
-----------------

:math:`n` players need all :math:`2^n` coalitions: 64 for "Cancel my old phone plan
today", over a million at :math:`n = 20`. :class:`~mllm_shap.ExplainRunner` scores
:math:`v(N)` from the base generation (the unmasked prompt's output) at no extra call. With
the full table Shapley values add up exactly (:doc:`shapley_values`).

Estimand delegation
-------------------

.. math::

   \text{ExactEstimator} \rightarrow \{v(S)\}_{S}
   \xrightarrow{\text{EstimandAggregator}}
   (\phi_1, \ldots, \phi_n)

The plugin (Shapley, Banzhaf or a semivalue) weights the marginal contributions. Samplers
use the same plugins, so ``exact`` is their reference.

Legacy parity
-------------

Shapley values match ``PreciseShapExplainer`` of
`legacy MLLM-Shap <https://github.com/Pawlo77/MLLM-Shap-legacy>`_ on additive games; both
use the full :math:`2^n` table. Other differences: :doc:`../guides/migrating_from_mllm_shap`.

Further reading
---------------

- Estimand definitions: :doc:`estimands`
- Cooperative-game foundations: :doc:`cooperative_games`
- Usage: :doc:`../guides/exact`
- API: :class:`~mllm_shap.estimation.exact.ExactEstimator`
