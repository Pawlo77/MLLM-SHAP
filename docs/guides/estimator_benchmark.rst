Estimator benchmark
===================

Every estimator of four estimands against exact values on five ten-player games, 50 seeds
each:

- Shapley: ``mc``, ``permutation``, ``complementary``, ``neyman_cc``, ``leverage``,
  ``proxy``.
- Banzhaf: ``mc``, ``permutation``, ``kernel_banzhaf``, ``proxy``.
- Beta Shapley with the default Beta(4, 1) weights and weighted Banzhaf with the default
  :math:`p = 0.3`: ``mc``, ``permutation``.

``examples/estimator_comparison.ipynb`` (:doc:`../examples`) regenerates the figure and
tables.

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

- Reference: exact values from all :math:`2^{10} = 1024` coalitions.
- Budget: :math:`\alpha n` coalitions (``budget.per_player: α``); all but ``mc`` and
  ``permutation`` floor it at :math:`2n + 2 = 22`, i.e. :math:`\alpha = 2`.
- rel. ℓ₂: :math:`\lVert \hat\phi - \phi \rVert_2 / \lVert \phi \rVert_2`.
- top-5: share of the true top five by :math:`|\phi_i|` that the estimate also ranks
  top five.
- gap: :math:`|\sum_i \hat\phi_i - (v(N) - v(\emptyset))| / |v(N) - v(\emptyset)|`.
  Shapley only: the other estimands need not add up.
- spread: standard deviation of rel. ℓ₂ over seeds.
- Cells average the five games and, except spread, the 50 seeds.

Results
-------

.. figure:: /_static/notebook_figures/estimator_benchmark.png
   :alt: Four panels, Shapley, Banzhaf, Beta Shapley (4, 1) and weighted Banzhaf (0.3),
         of relative l2 error against the budget alpha from 2 to 32, both axes log, one
         line per estimator with a band and error bars. Error falls with the budget,
         except neyman_cc for Shapley from alpha 2 to 4. permutation is highest in
         every panel; from alpha 8 proxy is lowest for Shapley and kernel_banzhaf for
         Banzhaf.
   :width: 100%

   Mean over five games and 50 seeds; band and error bars: error ± spread; dotted line:
   the :math:`2n + 2` floor. ``examples/estimator_comparison.ipynb``, mllm-shap 0.11.5,
   seeds 0 to 49.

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
   * - permutation
     - 2
     - 1.566
     - 0.58
     - 0.542
     - 0.488
   * - permutation
     - 4
     - 0.937
     - 0.63
     - 0.296
     - 0.347
   * - permutation
     - 8
     - 0.529
     - 0.72
     - 0.134
     - 0.145
   * - permutation
     - 16
     - 0.308
     - 0.80
     - 0.046
     - 0.078
   * - permutation
     - 32
     - 0.168
     - 0.87
     - 0.014
     - 0.041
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
     - 0.573
     - 0.70
     - 0.033
     - 0.123
   * - neyman_cc
     - 8
     - 0.378
     - 0.78
     - 0.025
     - 0.116
   * - neyman_cc
     - 16
     - 0.191
     - 0.85
     - 0.019
     - 0.041
   * - neyman_cc
     - 32
     - 0.113
     - 0.91
     - 0.008
     - 0.026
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
   :widths: 28 12 20 20 20

   * - estimator
     - α
     - rel. ℓ₂
     - top-5
     - spread
   * - mc
     - 2
     - 1.527
     - 0.84
     - 0.000
   * - mc
     - 4
     - 0.980
     - 0.61
     - 0.347
   * - mc
     - 8
     - 0.442
     - 0.74
     - 0.121
   * - mc
     - 16
     - 0.258
     - 0.83
     - 0.068
   * - mc
     - 32
     - 0.152
     - 0.89
     - 0.037
   * - permutation
     - 2
     - 1.543
     - 0.56
     - 0.613
   * - permutation
     - 4
     - 1.090
     - 0.58
     - 0.379
   * - permutation
     - 8
     - 0.706
     - 0.65
     - 0.179
   * - permutation
     - 16
     - 0.460
     - 0.73
     - 0.108
   * - permutation
     - 32
     - 0.267
     - 0.82
     - 0.061
   * - kernel_banzhaf
     - 2
     - 1.072
     - 0.75
     - 0.713
   * - kernel_banzhaf
     - 4
     - 0.362
     - 0.86
     - 0.098
   * - kernel_banzhaf
     - 8
     - 0.177
     - 0.92
     - 0.047
   * - kernel_banzhaf
     - 16
     - 0.100
     - 0.95
     - 0.027
   * - kernel_banzhaf
     - 32
     - 0.061
     - 0.97
     - 0.017
   * - proxy
     - 2
     - 0.730
     - 0.67
     - 0.192
   * - proxy
     - 4
     - 0.462
     - 0.75
     - 0.123
   * - proxy
     - 8
     - 0.242
     - 0.85
     - 0.068
   * - proxy
     - 16
     - 0.128
     - 0.92
     - 0.033
   * - proxy
     - 32
     - 0.070
     - 0.95
     - 0.018

Beta Shapley (4, 1)
-------------------

.. list-table:: Beta Shapley (4, 1) estimand
   :header-rows: 1
   :widths: 28 12 20 20 20

   * - estimator
     - α
     - rel. ℓ₂
     - top-5
     - spread
   * - mc
     - 2
     - 0.566
     - 0.84
     - 0.000
   * - mc
     - 4
     - 0.526
     - 0.75
     - 0.143
   * - mc
     - 8
     - 0.303
     - 0.82
     - 0.081
   * - mc
     - 16
     - 0.177
     - 0.89
     - 0.043
   * - mc
     - 32
     - 0.096
     - 0.94
     - 0.023
   * - permutation
     - 2
     - 1.928
     - 0.58
     - 0.531
   * - permutation
     - 4
     - 1.035
     - 0.66
     - 0.430
   * - permutation
     - 8
     - 0.548
     - 0.75
     - 0.169
   * - permutation
     - 16
     - 0.291
     - 0.83
     - 0.080
   * - permutation
     - 32
     - 0.150
     - 0.90
     - 0.035

Weighted Banzhaf (0.3)
----------------------

.. list-table:: Weighted Banzhaf (0.3) estimand
   :header-rows: 1
   :widths: 28 12 20 20 20

   * - estimator
     - α
     - rel. ℓ₂
     - top-5
     - spread
   * - mc
     - 2
     - 1.127
     - 0.80
     - 0.000
   * - mc
     - 4
     - 0.972
     - 0.63
     - 0.356
   * - mc
     - 8
     - 0.457
     - 0.75
     - 0.129
   * - mc
     - 16
     - 0.259
     - 0.84
     - 0.066
   * - mc
     - 32
     - 0.146
     - 0.90
     - 0.035
   * - permutation
     - 2
     - 1.561
     - 0.57
     - 0.581
   * - permutation
     - 4
     - 0.987
     - 0.62
     - 0.368
   * - permutation
     - 8
     - 0.627
     - 0.71
     - 0.168
   * - permutation
     - 16
     - 0.392
     - 0.78
     - 0.093
   * - permutation
     - 32
     - 0.224
     - 0.86
     - 0.052

Reading the results
-------------------

- ``leverage`` is under-determined at :math:`\alpha = 2`; use :math:`\alpha \geq 4`.
- Shapley, lowest error from :math:`\alpha = 8`: ``proxy``, then ``leverage`` (adds up
  at every budget), then ``mc`` (no extra dependency). ``neyman_cc`` beats
  ``complementary`` from :math:`\alpha = 16`.
- Banzhaf: ``kernel_banzhaf`` is best from :math:`\alpha = 4`, ``proxy`` at
  :math:`\alpha = 2`; both beat ``mc`` and ``permutation``.
- ``permutation`` has the highest error for every estimand; ``mc`` is lower at every
  budget, also for Beta Shapley and weighted Banzhaf.
- Rankings depend on the game: rerun the notebook on a game like your prompts before
  fixing a budget.
