Estimator benchmark
===================

Every built-in estimator against exact values on five ten-player games, 50 seeds
each. The figure gives the trends, the tables every number;
``examples/estimator_comparison.ipynb`` (on :doc:`../examples`) regenerates both.

Setup
-----

.. list-table:: Reference games, 10 players, drawn with NumPy seed 0
   :header-rows: 1
   :widths: 18 82

   * - Game
     - :math:`v(S)`
   * - additive
     - :math:`\sum_{i \in S} w_i`, with :math:`w_i \sim U(-1, 2)`
   * - pairwise
     - additive plus :math:`\sum_{i < j;\, i, j \in S} a_{ij}`, with :math:`a_{ij} \sim U(-1, 1)`
   * - airport
     - :math:`\max_{i \in S} c_i`, with :math:`c_i \sim U(1, 10)`
   * - weighted voting
     - 1 if :math:`\sum_{i \in S} q_i > \tfrac{1}{2} \sum_i q_i`, else 0; votes
       :math:`q_i \in \{1, \dots, 5\}`
   * - unanimity
     - :math:`\sum_k b_k [T_k \subseteq S]` over 12 random sets :math:`T_k` of 1 to 4
       players, with :math:`b_k \sim U(-1, 2)`

- Reference: the exact value from all :math:`2^{10} = 1024` coalitions.
- Budget: :math:`\alpha n` coalitions (``budget.per_player: α``). The paired
  estimators (all but ``mc``) floor it at :math:`2n + 2 = 22`, so :math:`\alpha = 2`
  is their floor.
- rel. ℓ₂: :math:`\lVert \hat\phi - \phi \rVert_2 / \lVert \phi \rVert_2`.
- top-5: the share of the five players of largest :math:`|\phi_i|` that the
  estimate also ranks in its top five.
- gap: :math:`|\sum_i \hat\phi_i - (v(N) - v(\emptyset))| / |v(N) - v(\emptyset)|`,
  zero when the values add up. Banzhaf values need not add up, so under Banzhaf the
  gap is not an error.
- spread: the standard deviation of rel. ℓ₂ over the 50 seeds.
- Each cell is the mean over the five games and, except spread, the 50 seeds.

Results
-------

.. figure:: /_static/notebook_figures/estimator_benchmark.png
   :alt: Small multiples against the budget alpha from 2 to 32 on a log axis. Top row
         Shapley, bottom row Banzhaf. Relative l2 error falls and top-5 overlap rises
         for every estimator; the Shapley efficiency gap of mc and neyman_cc falls
         towards zero while leverage stays at zero.
   :width: 100%

   Mean over five games and 50 seeds per estimator and budget; band: error ±
   spread; dotted line: :math:`\alpha = 2`, the :math:`2n + 2` floor. The Banzhaf
   row has no gap panel. ``examples/estimator_comparison.ipynb``, mllm-shap 0.11.1,
   estimator seeds 0 to 49.

Shapley
-------

.. list-table:: Shapley estimand
   :header-rows: 1
   :widths: 24 8 16 16 16 16

   * - estimator
     - α
     - rel. ℓ₂
     - top-5
     - gap
     - spread
   * - mc
     - 2
     - 0.787
     - 0.84
     - 0.665
     - 0.000
   * - mc
     - 4
     - 0.562
     - 0.73
     - 0.234
     - 0.159
   * - mc
     - 8
     - 0.296
     - 0.83
     - 0.066
     - 0.079
   * - mc
     - 16
     - 0.170
     - 0.88
     - 0.027
     - 0.042
   * - mc
     - 32
     - 0.092
     - 0.93
     - 0.010
     - 0.024
   * - complementary
     - 2
     - 0.540
     - 0.76
     - 0.000
     - 0.000
   * - complementary
     - 4
     - 0.414
     - 0.70
     - 0.020
     - 0.059
   * - complementary
     - 8
     - 0.352
     - 0.80
     - 0.039
     - 0.089
   * - complementary
     - 16
     - 0.217
     - 0.85
     - 0.034
     - 0.052
   * - complementary
     - 32
     - 0.134
     - 0.90
     - 0.020
     - 0.035
   * - neyman_cc
     - 2
     - 0.540
     - 0.76
     - 0.000
     - 0.000
   * - neyman_cc
     - 4
     - 0.567
     - 0.70
     - 0.209
     - 0.095
   * - neyman_cc
     - 8
     - 0.426
     - 0.74
     - 0.065
     - 0.098
   * - neyman_cc
     - 16
     - 0.190
     - 0.86
     - 0.021
     - 0.048
   * - neyman_cc
     - 32
     - 0.109
     - 0.92
     - 0.009
     - 0.023
   * - leverage
     - 2
     - 1.249
     - 0.75
     - 0.000
     - 0.694
   * - leverage
     - 4
     - 0.537
     - 0.84
     - 0.000
     - 0.142
   * - leverage
     - 8
     - 0.270
     - 0.90
     - 0.000
     - 0.077
   * - leverage
     - 16
     - 0.150
     - 0.94
     - 0.000
     - 0.035
   * - leverage
     - 32
     - 0.081
     - 0.96
     - 0.000
     - 0.019
   * - proxy
     - 2
     - 0.746
     - 0.67
     - 0.012
     - 0.261
   * - proxy
     - 4
     - 0.465
     - 0.76
     - 0.024
     - 0.117
   * - proxy
     - 8
     - 0.222
     - 0.85
     - 0.009
     - 0.071
   * - proxy
     - 16
     - 0.107
     - 0.93
     - 0.004
     - 0.028
   * - proxy
     - 32
     - 0.054
     - 0.97
     - 0.001
     - 0.013

Banzhaf
-------

.. list-table:: Banzhaf estimand
   :header-rows: 1
   :widths: 24 8 16 16 16 16

   * - estimator
     - α
     - rel. ℓ₂
     - top-5
     - gap
     - spread
   * - mc
     - 2
     - 1.527
     - 0.84
     - 0.665
     - 0.000
   * - mc
     - 4
     - 0.980
     - 0.61
     - 0.708
     - 0.347
   * - mc
     - 8
     - 0.442
     - 0.74
     - 0.530
     - 0.121
   * - mc
     - 16
     - 0.258
     - 0.83
     - 0.471
     - 0.068
   * - mc
     - 32
     - 0.152
     - 0.89
     - 0.450
     - 0.037
   * - kernel_banzhaf
     - 2
     - 1.072
     - 0.75
     - 0.055
     - 0.713
   * - kernel_banzhaf
     - 4
     - 0.362
     - 0.86
     - 0.218
     - 0.098
   * - kernel_banzhaf
     - 8
     - 0.177
     - 0.92
     - 0.330
     - 0.047
   * - kernel_banzhaf
     - 16
     - 0.100
     - 0.95
     - 0.382
     - 0.027
   * - kernel_banzhaf
     - 32
     - 0.061
     - 0.97
     - 0.408
     - 0.017
   * - proxy
     - 2
     - 0.730
     - 0.67
     - 0.193
     - 0.192
   * - proxy
     - 4
     - 0.462
     - 0.75
     - 0.259
     - 0.123
   * - proxy
     - 8
     - 0.242
     - 0.85
     - 0.309
     - 0.068
   * - proxy
     - 16
     - 0.128
     - 0.92
     - 0.368
     - 0.033
   * - proxy
     - 32
     - 0.070
     - 0.95
     - 0.404
     - 0.018

Reading the results
-------------------

- At :math:`\alpha = 2` ``leverage`` is under-determined; start at :math:`\alpha \geq 4`.
- Shapley: ``proxy`` has the lowest error from :math:`\alpha = 8`, then ``leverage``,
  the only one whose values add up at every budget, then ``mc``, which needs no extra dependency.
  ``neyman_cc`` beats ``complementary`` from :math:`\alpha = 16`.
- Banzhaf: ``kernel_banzhaf`` has the lowest error from :math:`\alpha = 4` (``proxy``
  at :math:`\alpha = 2`); both clearly beat ``mc``.
- The ranking depends on the game. Rerun the notebook on a game like your prompts
  before fixing a budget.
