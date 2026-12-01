Shapley values and axioms
=========================

The Shapley value splits :math:`v(N) - v(\emptyset)` among the players of a cooperative game
(:doc:`cooperative_games`). Below: its definition, the four axioms that make it unique, its
link to SHAP and when to use it.

Definition
----------

For :math:`n` players and characteristic function :math:`v`, player :math:`i` gets

.. math::

   \phi_i(v) = \sum_{S \subseteq N \setminus \{i\}}
   \frac{|S|!\,(n-|S|-1)!}{n!}
   \bigl(v(S \cup \{i\}) - v(S)\bigr)

Let players join in a uniformly random order, one of :math:`n!`. Then :math:`\phi_i` is the
expected marginal contribution of :math:`i` when it joins. The size weights are compared
with other estimands in :doc:`estimands`;
:class:`~mllm_shap.estimation.estimands.shapley.ShapleyAggregator` implements them.

The four axioms
---------------

Shapley (1953) proved that :math:`\phi` is the only allocation rule with these four
properties.

Efficiency
~~~~~~~~~~

The allocation distributes the whole worth: :math:`\sum_i \phi_i(v) = v(N)` when
:math:`v(\emptyset) = 0`. Payoffs in ``mllm-shap`` are scores of the output, so the empty
prompt usually scores above zero. The library applies the axiom to the normalised game
:math:`v'(S) = v(S) - v(\emptyset)`:

.. math::

   \sum_{i \in N} \phi_i(v) = v(N) - v(\emptyset)

Subtracting a constant leaves every marginal contribution, and so every :math:`\phi_i`,
unchanged. Each result reports :attr:`~mllm_shap.ExplainResult.grand_value`
(:math:`v(N)`) and :attr:`~mllm_shap.ExplainResult.base_value` (:math:`v(\emptyset)`).

On the full coalition table (``exact``, or any estimator at ``budget.fraction: 1.0``) the
identity holds to floating-point precision; check it first in an audit. Sampled estimates
approach it as the budget grows. An exact run of the running example with the ``mock``
backend and ``tf_logprob`` payoffs:

.. code-block:: python

   import math

   import matplotlib.pyplot as plt

   from mllm_shap import (
       ConversationSnapshot,
       ExplainConfig,
       ExplainRunner,
       Message,
       Role,
       Turn,
   )

   prompt = "Cancel my old phone plan today"
   snapshot = ConversationSnapshot.from_turns((
       Turn(messages=(Message(role=Role.USER, text=prompt),)),
   ))
   config = ExplainConfig.model_validate({
       "backend": {"kind": "mock", "model_id": "stub"},
       "explanation": {
           "estimator": "exact",
           "value_fn": "tf_logprob",
           "archive": {"path": ""},
       },
   })
   result = ExplainRunner(config).explain_sync(snapshot).result
   phi = result.values
   print("v(empty):", round(result.base_value, 3), " v(N):", round(result.grand_value, 3))
   print("phi:", tuple(round(value, 3) for value in phi))
   print("efficient:", math.isclose(sum(phi), result.grand_value - result.base_value))

   fig, ax = plt.subplots(figsize=(6.4, 3.2))
   level = 0.0
   for i, value in enumerate(phi):
       ax.bar(i, value, bottom=level, color="#2a78d6" if value >= 0 else "#eb6834")
       ax.text(i, level + max(value, 0) + 0.01, f"{value:+.3f}", ha="center", fontsize=9)
       level += value
   ax.bar(len(phi), level, color="#8a8984")
   ax.set_xticks(range(len(phi) + 1), [*prompt.split(), "v(N) -\nv(empty)"])
   ax.set(ylabel="payoff minus v(empty)", ylim=(0, level * 1.12))
   ax.spines[["top", "right"]].set_visible(False)

.. guide-result:: theory_shapley_waterfall
   :figure:
   :caption: Efficiency on the running example
   :alt: Waterfall chart. Six bars for the words of the prompt stack up from zero; five rise
         and "plan" dips slightly. Their sum equals the grey bar v(N) minus v(empty), 0.765.

Mock backend, seed 42, ``mllm-shap`` 0.11.1. The six values stack exactly to
:math:`v(N) - v(\emptyset) = 0.765`; "plan" lowers the payoff.

Symmetry
~~~~~~~~

If :math:`v(S \cup \{i\}) = v(S \cup \{j\})` for every :math:`S \subseteq N \setminus
\{i, j\}`, then :math:`\phi_i = \phi_j`. Interchangeable tokens, such as duplicate padding,
get equal credit.

Dummy player
~~~~~~~~~~~~

If :math:`v(S \cup \{i\}) = v(S)` for every :math:`S \subseteq N \setminus \{i\}`, then
:math:`\phi_i = 0`. A token that never changes the scored output gets zero.

Additivity
~~~~~~~~~~

For games :math:`v` and :math:`w` on the same players, :math:`\phi_i(v + w) = \phi_i(v) +
\phi_i(w)`. A utility that sums independent scores, such as a multi-objective value
function, splits into the attributions of its parts.

Uniqueness and SHAP
-------------------

**Theorem (Shapley, 1953).** Exactly one allocation rule satisfies efficiency, symmetry,
the dummy-player axiom and additivity: the formula above.

Lundberg & Lee (2017) treat features as players and :math:`v(S)` as the model output when
only :math:`S` is observed. Under local accuracy (attributions sum to the change from a
baseline) and missingness (absent features get zero), the Shapley value is the unique
additive explanation, called SHAP.

SHAP names a family of methods; the **estimand** is the quantity a run actually targets.
Averaging sampled marginals uniformly targets the Banzhaf index. Averaging within each
coalition size first, then across sizes, targets the Shapley value. ``mllm-shap`` does the
latter for Shapley (:doc:`estimands`, :doc:`approximation`).

When to use Shapley values
--------------------------

Use them when attributions must reconcile with total utility (efficiency), treat symmetric
players alike, split additive utilities, or match the fairness axioms a regulator cites.
For pivotal-player (voting-power) questions, how often a token swings the outcome, the
Banzhaf index fits better (:doc:`estimands`).

References
----------

- Shapley, L. S. (1953). A value for *n*-person games. In H. W. Kuhn & A. W.
  Tucker (Eds.), *Contributions to the Theory of Games II* (pp. 307–317).
  Princeton University Press.
  `DOI:10.1515/9781400881970-018 <https://doi.org/10.1515/9781400881970-018>`__
- Shapley, L. S. (1952). A value for *n*-person games (RAND Paper P-295). RAND
  Corporation.
  `RAND P-295 <https://www.rand.org/pubs/papers/P295.html>`__
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model
  predictions. *Advances in Neural Information Processing Systems*, 30.
  `ML Anthology <https://mlanthology.org/neurips/2017/lundberg2017neurips-unified/>`__;
  `arXiv:1705.07874 <https://arxiv.org/abs/1705.07874>`__
- Roth, A. E. (Ed.). (1988). *The Shapley Value: Essays in Honor of Lloyd S.
  Shapley*. Cambridge University Press.
- Young, H. P. (1985). Monotonic solutions of cooperative games.
  *International Journal of Game Theory*, 14(2), 65–72.
  `DOI:10.1007/BF01769885 <https://doi.org/10.1007/BF01769885>`__
