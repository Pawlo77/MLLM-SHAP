Value functions and normalizers
===============================

A value function turns a coalition's model output into the payoff :math:`v(S)`; a
normalizer rescales finished attributions for display.

Contract and families
---------------------

Each built-in declares its range, whether it reads the full-prompt answer :math:`y_N`,
backend needs and any extra model with its per-coalition cost
(:class:`~mllm_shap.protocols.value.ValueInfo`):

.. value-table::

:doc:`../guides/value_functions` maps use cases to functions. Formulas, with :math:`x_S` the
prompt with players :math:`S` present and :math:`y_S` its answer:

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Plugin key
     - Utility
     - Reference
   * - ``tfidf_cosine``
     - Cosine of TF-IDF vectors of :math:`y_S` and :math:`y_N`, IDF frozen on the run
     - TokenSHAP
   * - ``embedding_cosine``
     - Cosine of sentence embeddings of :math:`y_S` and :math:`y_N` (default
       ``all-MiniLM-L6-v2``), or of the model's pooled states
     - Reimers and Gurevych 2019 (`arXiv:1908.10084 <https://arxiv.org/abs/1908.10084>`_)
   * - ``self_logprob``
     - :math:`\frac{1}{|y_S|}\sum_t \log p(y_{S,t} \mid x_S, y_{S,<t})`, the
       confidence in the coalition's own answer
     -
   * - ``tf_logprob``
     - :math:`\frac{1}{\ell}\sum_t \log p(y_{N,t} \mid y_{N,<t}, x_S)`, the
       teacher-forced log probability of :math:`y_N` (``sum`` omits :math:`1/\ell`)
     - MExGen (`arXiv:2403.14459 <https://arxiv.org/abs/2403.14459>`_), Captum
       (`arXiv:2312.05491 <https://arxiv.org/abs/2312.05491>`_)
   * - ``tf_jsd``
     - :math:`-\sum_t \mathrm{JSD}\big(P(\cdot \mid y_{N,<t}, x_N)\,\Vert\,
       P(\cdot \mid y_{N,<t}, x_S)\big)`
     - ARC-JSD (`arXiv:2505.16415 <https://arxiv.org/abs/2505.16415>`_)
   * - ``contrastive``
     - :math:`\log p(t \mid x_S) - \log p(f \mid x_S)` for a target :math:`t` and
       a foil :math:`f`
     - Yin and Neubig 2022 (`arXiv:2202.10419 <https://arxiv.org/abs/2202.10419>`_)
   * - ``label_margin``
     - :math:`\log p(t \mid x_S) - \log \sum_{l \ne t} p(l \mid x_S)` over the labels
       of a closed-answer task
     - Yin and Neubig 2022 (`arXiv:2202.10419 <https://arxiv.org/abs/2202.10419>`_)
   * - ``bertscore``
     - :math:`F_1` of greedy token matching of encoder states, :math:`R =
       \frac{1}{|y_N|}\sum_i \max_j \cos(e_i, \hat e_j)`
     - Zhang et al. 2020 (`arXiv:1904.09675 <https://arxiv.org/abs/1904.09675>`_)
   * - ``nli_logodds``
     - :math:`\log\frac{p}{1-p}` with :math:`p = \sqrt{p_{N\to S}\,p_{S\to N}}`,
       the entailment probabilities
     - Kuhn et al. 2023 (`arXiv:2302.09664 <https://arxiv.org/abs/2302.09664>`_),
       MExGen
   * - ``semascore``
     - :math:`\sum_i \alpha_i \cos(e_{g_i}, e_{h_i})(1-\mathrm{MER}_i) /
       \sum_i \alpha_i`, :math:`\alpha_i = \cos(e_{g_i}, e_y)`
     - Sasindran et al. 2024 (`arXiv:2401.07506 <https://arxiv.org/abs/2401.07506>`_)
   * - ``speech_bertscore``
     - :math:`\frac{1}{N_S}\sum_i \max_j \cos(\hat z_i, z_j)` over WavLM frames
     - Saeki et al. 2024 (`arXiv:2401.16812 <https://arxiv.org/abs/2401.16812>`_)
   * - ``transcribed``
     - A text value function on recogniser transcripts of :math:`y_S`, :math:`y_N`
     -
   * - ``media_agreement``
     - Number of audio samples voiced in both :math:`y_S` and :math:`y_N`
     - Closed-form checks with ``mock_media_out``
   * - ``judge_grade``
     - :math:`\sum_{g=1}^{5} g\,p(g \mid \text{judge prompt})`
     - G-Eval (`arXiv:2303.16634 <https://arxiv.org/abs/2303.16634>`_)
   * - ``reference_wer``
     - :math:`1 - \min(1, \mathrm{WER}(y_S, \text{reference}))`
     -

``tf_jsd`` is at most :math:`\log 2` per position. It keeps each distribution's ``top_k``
tokens plus one bucket for the rest: exact if ``top_k`` covers the vocabulary, else a lower
bound.

Fixed payoffs
~~~~~~~~~~~~~

Above temperature zero, two generations of one coalition differ and efficiency breaks. So
each distinct coalition is generated once per run and reused (``dedup.enabled: auto`` at any
temperature); exact estimators stay efficient. The manifest records temperature, top-k, seed
and dedup policy.

Frozen TF-IDF
~~~~~~~~~~~~~

``tfidf_cosine`` fits IDF once, on the base generation and all coalition outputs, so a
run's payoffs share one scale.

Normalizers
-----------

Normalizers run after aggregation.

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Key
     - Transform
     - Running example
   * - ``identity`` (default)
     - none
     - 0.117, 0.161, 0.213, 0.148, −0.020, 0.147
   * - ``abs_sum``
     - divide by the sum of absolute values
     - 0.145, 0.199, 0.264, 0.184, −0.025, 0.183
   * - ``power_shift``
     - shift to non-negative, raise to option ``power`` (default 1), scale to sum 1
     - same as ``min_max`` at power 1
   * - ``min_max``
     - scale to :math:`[0, 1]`, then to sum 1
     - 0.154, 0.204, 0.263, 0.190, 0.000, 0.189

Input: the efficiency example of :doc:`shapley_values` (absolute sum 0.805). ``min_max``
maps "plan" to 0, hiding its negative sign.

Archives keep generations and teacher-forced scores, not payoffs. ``reanalyze`` recomputes
payoffs and attributions with the runner's value function and normalizer, so both can change
without model calls. ``rescore`` adds forward passes for teacher-forced functions, never
generations.
