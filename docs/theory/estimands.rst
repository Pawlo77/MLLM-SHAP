Estimands: Shapley vs Banzhaf
==============================

An estimand is the quantity a run targets; ``mllm-shap`` records it apart from the
estimator that samples coalitions. Shapley, Banzhaf and two semivalues differ only in their
coalition-size weights. How to choose comes last.

Shapley value
-------------

The Shapley value :math:`\phi_i` (:doc:`shapley_values`) weights a coalition :math:`S \not\ni
i` of size :math:`k` by

.. math::

   w_{\mathrm{Shapley}}(k, n) = \frac{k!\,(n-k-1)!}{n!}

Implemented in :class:`~mllm_shap.estimation.estimands.shapley.ShapleyAggregator`.

Banzhaf index
-------------

The Banzhaf index (Banzhaf–Coleman power index in voting) weights all coalitions equally,
:math:`w_{\mathrm{Banzhaf}}(k, n) = 2^{-(n-1)}`:

.. math::

   \beta_i(v) = \frac{1}{2^{n-1}}
   \sum_{S \subseteq N \setminus \{i\}}
   \bigl(v(S \cup \{i\}) - v(S)\bigr)

In a threshold game it is the chance that :math:`i` is pivotal when each other player joins
with probability :math:`1/2`. It need not add up. Banzhaf (1965) introduced it for weighted
voting; Dubey & Shapley (1979) studied it. Implemented in
:class:`~mllm_shap.estimation.estimands.banzhaf.BanzhafAggregator`.

Semivalues
----------

A semivalue mixes Banzhaf-type weights over an inclusion probability :math:`t`, so one
coalition sample serves all of them.

- Weighted Banzhaf: each other player joins with probability :math:`p \in (0, 1)`,
  :math:`w(k, n) = p^k (1-p)^{n-1-k}`; :math:`p = 1/2` is Banzhaf. Option ``p``, default 0.3.
- Beta Shapley (Kwon and Zou, 2022) draws :math:`t \sim \mathrm{Beta}(\beta, \alpha)`:
  :math:`w(k, n) = B(k + \beta,\, n - 1 - k + \alpha) / B(\alpha, \beta)`. :math:`\alpha >
  \beta` favours small coalitions; :math:`\alpha = \beta = 1` is Shapley. Options ``alpha``
  (default 4) and ``beta`` (default 1).

Implemented in :class:`~mllm_shap.estimation.estimands.semivalue.BetaShapleyAggregator`
and :class:`~mllm_shap.estimation.estimands.semivalue.WeightedBanzhafAggregator`; usage:
:doc:`../guides/estimands`.

Owen value
----------

The Owen value (Owen, 1977) takes a nested grouping of the players, a tree whose leaves
are the players, for example words in phrases in sentences (Winter, 1989, for any depth).
It averages each player's marginal contributions over the orders that keep every group
contiguous, with each order of siblings equally likely at every level. A coalition
:math:`S \not\ni i` counts only if every sibling on :math:`i`'s path is wholly in or
wholly out; at a level with :math:`m` children of which :math:`r` are in, it gets the
Shapley weight :math:`r!\,(m-r-1)!/m!`, and its weight is the product over the levels.

- Efficient: the values add up to :math:`v(N) - v(\varnothing)`.
- A top-level group's values add up to its Shapley value in the game whose players are
  the top-level groups.
- All players in their own groups, or in one flat group, give the Shapley value; so does
  every grouping when no Harsanyi dividend involves three or more players.

Only the prefixes of grouped orders enter, far fewer than :math:`2^n`: 2052 of 4096 for
twelve players split ten and two. ``exact`` reads them from the full table;
``permutation`` samples grouped orders and reports a standard error over independent
orderings, and gives exact values once every prefix is in. Implemented in
:class:`~mllm_shap.estimation.estimands.owen.OwenAggregator`.

Weight per coalition size
-------------------------

Size :math:`k` holds :math:`\binom{n-1}{k}` coalitions without :math:`i`, so its total
weight is :math:`\binom{n-1}{k}\,w(k, n)`. Each aggregator with default options:

.. dropdown:: Code for this figure

   .. code-block:: python

      from math import comb

      import matplotlib.pyplot as plt

      from mllm_shap import (
          BanzhafAggregator,
          BetaShapleyAggregator,
          ShapleyAggregator,
          WeightedBanzhafAggregator,
      )

      n = 10
      fig, ax = plt.subplots(figsize=(6.4, 3.2))
      for aggregator, label, color in (
          (ShapleyAggregator(), "Shapley", "#2a78d6"),
          (BanzhafAggregator(), "Banzhaf", "#eb6834"),
          (BetaShapleyAggregator(), "Beta Shapley (4, 1)", "#1baf7a"),
          (WeightedBanzhafAggregator(), "weighted Banzhaf (0.3)", "#6250d6"),
      ):
          total = [comb(n - 1, k) * aggregator.coalition_weight(k, n) for k in range(n)]
          ax.plot(range(n), total, marker="o", color=color, label=label)
      ax.set(xlabel="coalition size k", ylabel="total weight of size k", xticks=range(n))
      ax.spines[["top", "right"]].set_visible(False)
      ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))

.. guide-result:: theory_estimands_size_weights
   :figure:
   :caption: Total weight per coalition size, n = 10
   :alt: Shapley flat at 0.1; Banzhaf a bell at sizes 4 and 5; Beta Shapley falling from
         0.31 at size 0; weighted Banzhaf peaking at sizes 2 and 3.

Shapley weighs sizes evenly, Banzhaf favours half-size coalitions,
the semivalue defaults favour small ones.

When Shapley and Banzhaf diverge
--------------------------------

Additive games give :math:`a_i` under both. In the three-player majority game
(:ref:`lattice <theory-coalition-lattice>`) player 1's marginals are 0, 1, 1, 0 at sizes
0, 1, 1, 2:

+------------------+---------------------------------------------------------+
| Estimand         | Per-player value                                        |
+==================+=========================================================+
| Shapley          | :math:`\tfrac13 \cdot 0 + \tfrac16 + \tfrac16 +         |
|                  | \tfrac13 \cdot 0 = \tfrac13`                            |
+------------------+---------------------------------------------------------+
| Banzhaf          | :math:`\tfrac14 (0 + 1 + 1 + 0) = \tfrac12`             |
+------------------+---------------------------------------------------------+

The test suite locks this divergence on identical coalition samples.

Sampling and labels
-------------------

Averaging sampled marginals without Shapley weights targets a Banzhaf-type quantity, yet is
often labelled Shapley (Štrumbelj & Kononenko 2014; Fryer et al. 2021). Here every
:class:`~mllm_shap.pipeline.result.ExplainResult` carries an
:class:`~mllm_shap.domain.estimands.Estimand`, stored in the archive's
:class:`~mllm_shap.RunManifest`. Aggregators follow the
:class:`~mllm_shap.protocols.estimand.EstimandAggregator` protocol
(:mod:`mllm_shap.estimation.estimands`). On partial samples they use per-size means:
:ref:`theory-partial-samples`.

Choosing an estimand
--------------------

+--------------------------------------------------+-----------------------------------+
| Need                                             | Estimand                          |
+==================================================+===================================+
| Attributions sum to the utility change           | Shapley                           |
+--------------------------------------------------+-----------------------------------+
| Classical fairness axioms, SHAP-style reporting  | Shapley                           |
+--------------------------------------------------+-----------------------------------+
| Pivotal (swing) influence per token              | Banzhaf                           |
+--------------------------------------------------+-----------------------------------+
| Uniform coalition averaging, voting-power study  | Banzhaf                           |
+--------------------------------------------------+-----------------------------------+
| More weight on small or sparse coalitions        | Beta Shapley or weighted Banzhaf  |
+--------------------------------------------------+-----------------------------------+
| Values that respect a grouping of the players    | Owen                              |
+--------------------------------------------------+-----------------------------------+

References
----------

- Shapley, L. S. (1953). A value for *n*-person games. In H. W. Kuhn & A. W.
  Tucker (Eds.), *Contributions to the Theory of Games II* (pp. 307–317).
  Princeton University Press.
  `DOI:10.1515/9781400881970-018 <https://doi.org/10.1515/9781400881970-018>`__
- Banzhaf, J. F. (1965). Weighted voting doesn't work: A mathematical analysis.
  *Rutgers Law Review*, 19(2), 317–343.
- Dubey, P., & Shapley, L. S. (1979). Mathematical properties of the Banzhaf
  power index. *Mathematics of Operations Research*, 4(2), 99–131.
  `DOI:10.1287/moor.4.2.99 <https://doi.org/10.1287/moor.4.2.99>`__
- Owen, G. (1977). Values of games with a priori unions. In *Mathematical Economics and
  Game Theory*, Lecture Notes in Economics and Mathematical Systems. Springer.
  `DOI:10.1007/978-3-642-45494-3_7 <https://doi.org/10.1007/978-3-642-45494-3_7>`__
- Winter, E. (1989). A value for cooperative games with levels structure of cooperation.
  *International Journal of Game Theory*, 18(2).
  `DOI:10.1007/BF01268161 <https://doi.org/10.1007/BF01268161>`__
- Kwon, Y., & Zou, J. (2022). Beta Shapley: a unified and noise-reduced data valuation
  framework for machine learning. *AISTATS 2022*, PMLR 151.
  `arXiv:2110.14049 <https://arxiv.org/abs/2110.14049>`__
- Štrumbelj, E., & Kononenko, I. (2014). Explaining prediction models and
  individual predictions with feature contributions.
  *Knowledge and Information Systems*, 41(3), 647–665.
  `DOI:10.1007/s10115-013-0679-x <https://doi.org/10.1007/s10115-013-0679-x>`__
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model
  predictions. *Advances in Neural Information Processing Systems*, 30.
  `ML Anthology <https://mlanthology.org/neurips/2017/lundberg2017neurips-unified/>`__;
  `arXiv:1705.07874 <https://arxiv.org/abs/1705.07874>`__
- Fryer, D. V., Strümke, I., & Nguyen, H. D. (2021). Shapley values for feature
  selection: The good, the bad, and the axioms. *IEEE Access*, 9, 144352–144360.
  `arXiv:2102.10936 <https://arxiv.org/abs/2102.10936>`__
- Ethayarajh, K., & Jurafsky, D. (2021). Attention flows are Shapley value
  explanations. In *Proceedings of the 59th Annual Meeting of the Association for
  Computational Linguistics and the 11th International Joint Conference on Natural
  Language Processing (Volume 2: Short Papers)* (pp. 49–54).
  `ACL Anthology <https://aclanthology.org/2021.acl-short.8/>`__;
  `arXiv:2105.14652 <https://arxiv.org/abs/2105.14652>`__
