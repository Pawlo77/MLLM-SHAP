Regression estimators and hierarchical players
==============================================

``leverage``, ``kernel_banzhaf`` and ``proxy`` fit a model to the masks and payoffs instead of
averaging marginals, so every coalition informs every player and ``reanalyze`` can refit from
the archive. All keep the empty and grand coalitions and draw pairs :math:`(S, N\setminus
S)`; the floor is :math:`2n + 2` masks. Then: ``mc``'s efficiency option and hierarchical
players. Benchmarks: :doc:`../guides/estimator_benchmark`.

Leverage SHAP
-------------

Shapley values solve the constrained regression

.. math::

   \hat\phi = \arg\min_{\sum_i \phi_i = v(N) - v(\emptyset)}
   \sum_{0 < |S| < n} k(S)\,\big(v(S) - v(\emptyset) - \mathbf 1_S^\top \phi\big)^2,
   \qquad k(S) = \frac{n - 1}{\binom{n}{|S|}\,|S|\,(n - |S|)} .

Example, :math:`n = 6`: one word gets :math:`k = 5 / (6 \cdot 1 \cdot 5) = 1/6`, three words
:math:`5 / (20 \cdot 3 \cdot 3) = 1/36`. Per size the total is :math:`(n-1) / (s(n-s))`: 1
for size 1, 5/9 for size 3.

.. code-block:: python

   from math import comb

   import matplotlib.pyplot as plt

   n = 10
   sizes = range(1, n)
   kernel = [(n - 1) / (comb(n, s) * s * (n - s)) for s in sizes]
   fig, (one, total) = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
   one.semilogy(sizes, kernel, marker="o", color="#2a78d6")
   one.set(xlabel="coalition size s", ylabel="k(S) of one coalition", xticks=sizes)
   total.plot(sizes, [comb(n, s) * k for s, k in zip(sizes, kernel)], marker="o",
              color="#2a78d6")
   total.set(xlabel="coalition size s", ylabel="sum of k(S) over size s", xticks=sizes,
             ylim=(0, 1.1))
   for ax in (one, total):
       ax.spines[["top", "right"]].set_visible(False)

.. guide-result:: theory_kernel_weights
   :figure:
   :caption: Kernel SHAP weight at n = 10
   :alt: U-shaped curves over sizes 1 to 9: one coalition's weight falls from 0.1 to 0.0014
         at size 5; the size total falls from 1 to 0.36.

From the formula. A half-size coalition weighs 70 times less than a singleton, but there
are many of them, so each size keeps over a third of the singleton total.

A size-:math:`s` coalition has leverage score :math:`\binom{n}{s}^{-1}` (Musco and Witter
2025), so every size has equal total leverage and is sampled equally. ``leverage`` splits
pairs over size classes by that mass, enumerates a class its share covers, and samples the
rest without replacement. A sampled size with :math:`m_s` coalitions gets weight
:math:`k(S)\binom{n}{s} / m_s` (:math:`k(S)` if enumerated). Eliminating one player solves
the constraint, so values add up to :math:`v(N) - v(\emptyset)` at every budget and are
exact on the full table. Shapley only.

Kernel Banzhaf
--------------

Under uniform coalitions, player :math:`i`'s Banzhaf value is the slope of the best linear
fit of :math:`v` on presence (Liu et al. 2024; Wang and Jia 2023). ``kernel_banzhaf`` draws
distinct uniform pairs and fits :math:`v(S) \approx \beta_0 + \sum_i (\mathbf 1_{i \in S} -
\tfrac12)\beta_i` by least squares; the centred columns are orthogonal on the full table,
so it is exact there. Banzhaf only.

ProxySHAP
---------

``proxy`` (extra ``mllm-shap[proxy]``) is ProxySHAP of order 1 (Thies et al. 2026):
gradient-boosted trees (100 trees, depth 3, fixed seed) fit to leverage-sampled masks. A
leaf is the game :math:`c\,[P \subseteq S,\ A \cap S =
\emptyset]` for the players :math:`P` present and :math:`A` absent on its path, :math:`p =
|P|`, :math:`a = |A|`. Its Shapley values are :math:`c\,(p-1)!\,a!/(p+a)!` on :math:`P` and
:math:`-c\,p!\,(a-1)!/(p+a)!` on :math:`A`; its Banzhaf values are :math:`\pm c /
2^{p+a-1}`. Summing leaves gives the proxy's exact values. With under 30 players, or at least 16 masks
per player, the stratified-mean values of the residual :math:`v - \text{proxy}` are added
back (Witter et al. 2025), so the estimate is exact on the full table. Both estimands.

The efficiency option of ``mc``
-------------------------------

On a partial sample ``mc`` (Stratified SVARM, Kolpaczki et al. 2024) need not add up to
:math:`v(N) - v(\emptyset)`. ``explanation.efficiency: additive`` shifts every Shapley value
equally so it does: the orthogonal projection onto the efficiency hyperplane. The exact
values lie on it, so the :math:`\ell_2` error never grows.

.. figure:: /_static/theory_efficiency_projection.svg
   :alt: The estimate above the line phi 1 plus phi 2 equals v(N) minus v(empty) moves at 45
         degrees onto it, closer to the exact value on the line.
   :width: 70%

   Illustrative. Two players; the arrow is the equal shift.

Example: with :math:`v(N) - v(\emptyset) = 3`, :math:`\hat\phi = (2.0, 2.2)` drops by 0.6
each to :math:`(1.4, 1.6)`; against exact :math:`(1.0, 2.0)` the error falls from 1.02 to
0.57.

Hierarchical players
--------------------

With ``players: sentences``, :meth:`~mllm_shap.ExplainRunner.explain_hierarchical` runs two
games with the same estimator and budget rule. The coarse game has one player per paragraph
(or message, ``hierarchical.group_by``). The ``keep_fraction`` of groups with the largest
absolute values is refined: their sentences become players, other text stays present.
Paragraph scores approximate the sums of their sentence scores (Liu et al. 2025), so the
top sentences usually lie in kept groups, at a fraction of the flat game's calls. Fine
values belong to the second game, not the flat one; each game has its own run id.

References
----------

- Musco, C., Witter, R. T. (2025). Provably Accurate Shapley Value Estimation via
  Leverage Score Sampling. *ICLR 2025*. https://arxiv.org/abs/2410.01917
- Liu, Y., Witter, R. T., Korn, F., Alrashed, T., Paparas, D., Musco, C., Freire, J.
  (2024). Kernel Banzhaf: A Fast and Robust Estimator for Banzhaf Values.
  arXiv:2410.08336. https://arxiv.org/abs/2410.08336
- Wang, J. T., Jia, R. (2023). Data Banzhaf: A Robust Data Valuation Framework for
  Machine Learning. *AISTATS 2023*, PMLR 206. https://proceedings.mlr.press/v206/wang23e.html
- Thies, S. M. A. R., Baniecki, H., Witter, R. T., Hüllermeier, E., Muschalik, M.,
  Fumagalli, F. (2026). ProxySHAP. *NeurIPS 2026*. https://arxiv.org/abs/2605.22738
- Witter, R. T., Liu, Y., Musco, C. (2025). Regression-Adjusted Monte Carlo
  Estimators for Shapley Values and Probabilistic Values. *NeurIPS 2025*.
  https://arxiv.org/abs/2506.11849
- Kolpaczki, P., Bengs, V., Muschalik, M., Hüllermeier, E. (2024). Approximating the
  Shapley Value without Marginal Contributions. *AAAI 2024* 38(12).
  https://doi.org/10.1609/aaai.v38i12.29225
- Liu, F., Kandpal, N., Raffel, C. (2025). AttriBoT: A Bag of Tricks for Efficiently
  Approximating Leave-One-Out Context Attribution. *ICLR 2025*.
  https://arxiv.org/abs/2411.15102
