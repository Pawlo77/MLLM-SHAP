Examples
========

Runnable Jupyter notebooks from ``examples/``, rendered with their stored outputs.
Install with ``pip install mllm-shap`` (or ``make install`` in a clone).
``make notebooks`` re-executes them all; ``make kernel`` registers the project
environment as the ``mllm-shap (uv)`` kernel. Each row links to the rendered notebook
and its source; the catalog is also in
`examples/README.md <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/README.md>`_.

Notebooks
---------

.. list-table::
   :header-rows: 1
   :widths: 22 48 14 16

   * - Notebook
     - What it demonstrates
     - Extras
     - Source

   * - :doc:`notebooks/explain_pipeline`
     - :class:`~mllm_shap.ExplainRunner` end to end: snapshot JSON, player spans,
       YAML config and its guards, the efficiency check,
       :meth:`~mllm_shap.ExplainRunOutput.to_dict`, every estimator and estimand,
       progress, spans and logging
     - none
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/explain_pipeline.ipynb>`__

   * - :doc:`notebooks/archive_reanalyze`
     - Archives and ``on_exists``; :meth:`~mllm_shap.ExplainRunner.reanalyze`
       reproducing explain and rescoring with every value function and normalizer;
       archive errors and ``strict=True``
     - none
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/archive_reanalyze.ipynb>`__

   * - :doc:`notebooks/cli`
     - Every subcommand, JSON and PNG output, exit codes 0, 2 and 3
     - ``[viz]``
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/cli.ipynb>`__

   * - :doc:`notebooks/plugins_extending`
     - :func:`~mllm_shap.default_registry`, :class:`~mllm_shap.PluginContext`,
       ``plugin_options`` validation, a custom backend and value function, conflicts
       and entry points
     - none
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/plugins_extending.ipynb>`__

   * - :doc:`notebooks/estimands_toy_game`
     - Shapley and Banzhaf on majority and additive games; result labels and the
       :class:`~mllm_shap.RunManifest` wire format
     - none
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/estimands_toy_game.ipynb>`__

   * - :doc:`notebooks/masking_views`
     - Token partition, absence policies,
       :class:`~mllm_shap.masking.MaskedSnapshot`,
       :class:`~mllm_shap.masking.MaskCodec`, :class:`~mllm_shap.masking.MaskSpace`,
       image players
     - none
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/masking_views.ipynb>`__

   * - :doc:`notebooks/runtime_core`
     - Archives, dedup keys, the hot store and
       :class:`~mllm_shap.runtime.InferenceScheduler` metrics
     - none
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/runtime_core.ipynb>`__

   * - :doc:`notebooks/exact_estimation`
     - :class:`~mllm_shap.ExactEstimator` over all :math:`2^n` coalitions,
       estimand delegation and budget guards
     - none
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/exact_estimation.ipynb>`__

   * - :doc:`notebooks/estimator_comparison`
     - Every estimator of Shapley, Banzhaf, Beta Shapley and weighted Banzhaf (``mc``,
       ``permutation``, ``complementary``, ``neyman_cc``, ``leverage``,
       ``kernel_banzhaf``, ``proxy``) against exact values on five games, budgets
       ``2n`` to ``32n``
     - ``[viz]``, ``[proxy]``
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/estimator_comparison.ipynb>`__

   * - :doc:`notebooks/estimators_semivalues_uncertainty`
     - Beta Shapley, weighted Banzhaf, ``permutation`` and ``lime``;
       ``explanation.stderr`` coverage, ``budget.stop`` and ``mllm-shap plan``
     - none
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/estimators_semivalues_uncertainty.ipynb>`__

   * - :doc:`notebooks/replay_and_cost`
     - Replaying any estimator, budget and seed from an exact archive with no model
       calls; misses, fallback, ``perf`` counters, ``batch_size``
     - none
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/replay_and_cost.ipynb>`__

   * - :doc:`notebooks/faithfulness_and_interactions`
     - :func:`~mllm_shap.removal_metrics`, circularity, flip and restore sizes,
       ``label_margin`` and pairwise ``k-SII`` from
       :func:`~mllm_shap.explain_interactions`
     - ``[interactions]``
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/faithfulness_and_interactions.ipynb>`__

   * - :doc:`notebooks/attribution_viz`
     - Real-model attributions of a prompt, a multi-speaker conversation and a
       spoken sentence, in every renderer, HTML view and
       :func:`~mllm_shap.viz.plot_audio_segments`
     - ``[viz]``, ``[transformers]``, ``[audio]``
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/attribution_viz.ipynb>`__

   * - :doc:`notebooks/text_explain_e2e`
     - One refund question on the LM Studio, transformers (KV cache, ``dtype``,
       ``revision``) and HTTP API presets of ``config/``; LM Studio skipped when no
       server runs
     - ``[lmstudio]``, ``[transformers]``, ``[api]``, ``[viz]``
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/text_explain_e2e.ipynb>`__

   * - :doc:`notebooks/audio_alignment`
     - :class:`~mllm_shap.alignment.SpectrogramGuidedAligner` on a recorded
       sentence: segments, refined boundaries, weights, guards, a custom
       :class:`~mllm_shap.alignment.CtcModel`
     - ``[audio]``, ``[transformers]``
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/audio_alignment.ipynb>`__

   * - :doc:`notebooks/mock_audio_backend`
     - :class:`~mllm_shap.backends.mock.audio.MockAudioBackend` on a synthesised
       clip: tokens per voiced run, a silenced word, an explanation, the decode guard
     - *(core)*
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/mock_audio_backend.ipynb>`__

   * - :doc:`notebooks/audio_explain_transformers`
     - Granite Speech through ``transformers``; ``sgpa_segments`` attributes its
       answer to spoken words; the ``lmstudio`` refusal
     - ``[audio]``, ``[transformers]``
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/audio_explain_transformers.ipynb>`__

   * - :doc:`notebooks/audio_questions_transformers`
     - Qwen2-Audio-7B on spoken yes-no questions; which word decided each answer,
       one against the reference
     - ``[audio]``, ``[transformers]``, ``[viz]``
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/audio_questions_transformers.ipynb>`__

   * - :doc:`notebooks/image_explain_transformers`
     - Qwen2.5-VL-3B on yes-no questions about six photos; ``image_grid`` and
       ``image_boxes`` show which regions carry each answer
     - ``[transformers]``, ``[image]``, ``[viz]``
     - `GitHub <https://github.com/Pawlo77/MLLM-SHAP/blob/main/examples/image_explain_transformers.ipynb>`__

.. toctree::
   :hidden:
   :maxdepth: 1

   notebooks/explain_pipeline
   notebooks/archive_reanalyze
   notebooks/cli
   notebooks/plugins_extending
   notebooks/estimands_toy_game
   notebooks/masking_views
   notebooks/runtime_core
   notebooks/exact_estimation
   notebooks/estimator_comparison
   notebooks/estimators_semivalues_uncertainty
   notebooks/replay_and_cost
   notebooks/faithfulness_and_interactions
   notebooks/attribution_viz
   notebooks/text_explain_e2e
   notebooks/audio_alignment
   notebooks/mock_audio_backend
   notebooks/audio_explain_transformers
   notebooks/audio_questions_transformers
   notebooks/image_explain_transformers
