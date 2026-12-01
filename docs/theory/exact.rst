Exact estimation
================

:class:`~mllm_shap.estimation.exact.ExactEstimator` enumerates every coalition, from empty to
grand, and hands the payoffs to an estimand plugin. It is the ground truth for checking
sampling estimators on short prompts.

Enumeration scope
-----------------

For :math:`n` players it evaluates all :math:`2^n` coalitions: 64 for the six words of
"Cancel my old phone plan today", over a million at :math:`n = 20`. Inside
:class:`~mllm_shap.ExplainRunner`, :math:`v(N)` is scored from the base generation, the
output for the unmasked prompt, so it needs no second backend call. With
:math:`v(\emptyset)` and :math:`v(N)` both present, Shapley values are efficient,
:math:`\sum_i \phi_i = v(N) - v(\emptyset)`; the result reports both as
:attr:`~mllm_shap.pipeline.result.ExplainResult.base_value` and
:attr:`~mllm_shap.pipeline.result.ExplainResult.grand_value`.

Estimand delegation
-------------------

.. math::

   \text{ExactEstimator} \rightarrow \{v(S)\}_{S}
   \xrightarrow{\text{EstimandAggregator}}
   (\phi_1, \ldots, \phi_n)

The plugin (Shapley, Banzhaf or a semivalue) applies its weights to the marginal
contributions. The sampling estimators use the same boundary, so ``exact`` is their
reference.

Legacy parity
-------------

The Shapley values match ``PreciseShapExplainer`` of
`legacy MLLM-Shap <https://github.com/Pawlo77/MLLM-Shap-legacy>`_ on additive games; both
aggregate the full :math:`2^n` table. Other differences:
:doc:`../guides/migrating_from_mllm_shap`.

Further reading
---------------

- Estimand definitions: :doc:`estimands`
- Cooperative-game foundations: :doc:`cooperative_games`
- Usage: :doc:`../guides/exact`
- API: :class:`~mllm_shap.estimation.exact.ExactEstimator`
