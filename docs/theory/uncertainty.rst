Permutation, LIME, standard errors and budgets
==============================================

Two more estimators, ``permutation`` and ``lime``; then standard errors, stopping and budget
planning. Other samplers: :doc:`approximation`.

.. _theory-permutation-lime:

Permutation sampling and the LIME surrogate
-------------------------------------------

``permutation`` evaluates every prefix of a random ordering of the players. With
``antithetic: true`` (default) it adds the reverse ordering, whose prefix of size :math:`n - k`
is the complement of the first prefix of size :math:`k`.

.. figure:: /_static/theory_antithetic_orderings.svg
   :alt: Ordering today, Cancel, plan, my, phone, old with prefix today, Cancel; its reverse
         has prefix old, phone, my, plan, the four other words.
   :width: 100%

   Illustrative. An ordering of the running example and its reverse.

A uniform ordering's size-:math:`k` prefix is a uniform size-:math:`k` subset, so prefixes
feed ``mc``'s size-stratified aggregation and any estimand works. Prefixes of one ordering
are correlated, which the standard errors below ignore.

``lime`` fits the surrogate of Ribeiro et al. (2016). Random subset :math:`S` gets weight
:math:`w(S) = \sqrt{\exp(-d(S)^2 / \sigma^2)}`, :math:`\sigma = 25`, where :math:`d(S) =
100\,(1 - \sqrt{|S|/n})` is 100 times the cosine distance to the all-present vector. The
fit is a ridge regression with an unpenalised intercept:

.. math::

   \min_{b,\beta}\; \sum_S w(S)\,\bigl(v(S) - b - \beta^\top x_S\bigr)^2 + \alpha \lVert\beta\rVert^2

Example, :math:`n = 6`: three words give :math:`d = 29.3`, :math:`w = 0.50`; five words
:math:`w = 0.94`; none :math:`w = 0.0003`.

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np

   from mllm_shap import LimeEstimator

   width = LimeEstimator().kernel_width
   share = np.linspace(0, 1, 201)
   distance = 100 * (1 - np.sqrt(share))
   fig, ax = plt.subplots(figsize=(6.4, 3.0))
   ax.plot(share, np.sqrt(np.exp(-distance**2 / width**2)), color="#2a78d6")
   ax.set(xlabel="share of players present, |S| / n", ylabel="LIME weight w(S)",
          ylim=(0, 1.05))
   ax.spines[["top", "right"]].set_visible(False)

.. guide-result:: theory_lime_kernel
   :figure:
   :caption: LIME kernel with the default width 25
   :alt: S-shaped curve from 0 with no players to 1 with all, 0.5 near half.

From the formula. Below a fifth of the players the weight is under 0.1, so the fit is local
to the full prompt. The coefficients are not Shapley values: they depend on kernel and
penalty, need not sum to :math:`v(N) - v(\emptyset)` and ignore the estimand.

.. _theory-standard-errors:

Standard errors
---------------

``mc`` estimates :math:`\hat\phi_i = \sum_l q_l\,(\bar v^{+}_{i,l} - \bar v^{-}_{i,l})`
with the stratum means of :ref:`theory-partial-samples` and :math:`q_l` the renormalised
stratum probabilities. One size is a simple random sample, so each mean has variance
:math:`(s^2 / n_s)(1 - n_s / N_l)`, :math:`N_l = \binom{n-1}{l}`, with a finite-population
correction. Strata are independent:

.. math::

   \operatorname{Var}(\hat\phi_i) = \sum_l q_l^2 \bigl(\operatorname{Var}\bar v^{+}_{i,l} + \operatorname{Var}\bar v^{-}_{i,l}\bigr).

A side with one observation uses the pooled payoff variance. Enumerated strata have no
error, so a full table gives zero.

Coverage of :math:`\hat\phi_i \pm 1.96\,\widehat{\mathrm{se}}_i` (1.96: the 97.5% normal
quantile) over 2,000 seeds of the test suite's seven reference games, 25% budget unless
stated:

+---------------------------------------------+------------------------------+--------------+
| Estimator and error                         | Coverage of the 95% interval | Reported     |
+=============================================+==============================+==============+
| ``mc``, formula above                       | 93.3–95.0%                   | yes          |
+---------------------------------------------+------------------------------+--------------+
| ``permutation``, same formula               | 60–82%                       | no           |
+---------------------------------------------+------------------------------+--------------+
| ``permutation``, jackknife over orderings   | 96–99%; 87–92% at 10%        | no           |
+---------------------------------------------+------------------------------+--------------+
| ``leverage``, ``kernel_banzhaf``, sandwich  | miscalibrated                | no           |
+---------------------------------------------+------------------------------+--------------+

The jackknife drops one ordering and its reverse at a time; it needs each coalition's
ordering, which the archive does not record.

Stopping
--------

Every ``check_every`` coalitions past a floor, sampling stops if the widest interval is at
most ``max_ci_width`` or the ``top_k_stable`` largest players match the last check. The
budget stays the cap. On the reference games it saved 0 to 7% against a fixed budget of the
same error: an accuracy control, not a saving.

Planning a budget
-----------------

For marginal contributions in a range of width :math:`r`, error :math:`\epsilon` at
confidence :math:`1 - \beta` needs, by Hoeffding's inequality and a union bound over the
:math:`n` players,

.. math::

   m \ge \frac{r^2 \ln(2n / \beta)}{2\,\epsilon^2}

random orderings (Maleki et al., 2013), each touching :math:`n - 1` new coalitions.
``mllm-shap plan`` evaluates the bound.

Example, :math:`n = 6`, :math:`r = 1`, :math:`\epsilon = \beta = 0.05`: :math:`m \ge \ln 240 /
0.005`, so 1,097 orderings or about 5,500 coalitions, against 64 for ``exact``; ``plan`` says
so. The bound is a worst case; a pilot run's range gives a tighter budget.

References
----------

- Maleki, S., Tran-Thanh, L., Hines, G., Rahwan, T., Rogers, A. (2013). Bounding the
  Estimation Error of Sampling-based Shapley Value Approximation. arXiv:1306.4265.
  https://arxiv.org/abs/1306.4265
- Ribeiro, M. T., Singh, S., Guestrin, C. (2016). "Why Should I Trust You?": Explaining the
  Predictions of Any Classifier. *KDD*. https://arxiv.org/abs/1602.04938

Further reading
---------------

- Sampling estimators: :doc:`approximation`
- Usage: :doc:`../guides/choosing_an_estimator`
- API: :doc:`../api/estimation`
