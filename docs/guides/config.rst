Configuration
=============

One :class:`~mllm_shap.ExplainConfig` has three sections: ``backend`` (which
model), ``generation`` (how it generates) and ``explanation`` (what is explained and
how). This page gives a skeleton, loading and saving, the generated key reference,
plugin options and the archive path. Unknown keys fail validation, so typos surface.

YAML skeleton
-------------

Only ``backend.kind`` and ``backend.model_id`` are required; omitted keys take the
defaults in the key reference. Less obvious keys:

- ``budget``: set one of ``fraction`` (share of the :math:`2^n` coalitions),
  ``evaluations`` (a count) or ``per_player`` (``4`` plans :math:`\lceil 4n \rceil`).
  ``budget.stop`` ends ``mc`` or ``permutation`` early (:doc:`choosing_an_estimator`).
- ``max_players``: refuses, before any model call, a budget above
  :math:`2^{\text{max\_players}}` coalitions, which rules out a full table on more
  players.
- ``kv_cache``: ``transformers`` only, off by default (:doc:`backends`).
- ``efficiency: additive`` shifts Shapley values to sum to ``grand_value -
  base_value``.
- ``hierarchical`` configures :meth:`~mllm_shap.ExplainRunner.explain_hierarchical`
  (needs ``players: sentences``).

.. code-block:: yaml

   backend:
     kind: lmstudio
     model_id: qwen2-500m-instruct

   generation:
     max_new_tokens: 128
     temperature: 0.0
     top_k: 1

   explanation:
     estimand: shapley
     estimator: neyman_cc
     value_fn: tfidf_cosine
     normalizer: identity
     players: tokens
     absence_policy: delete
     budget:
       fraction: 0.3
     include_minimal_masks: false
     neyman:
       use_standard_method: false
       initial_fraction: null
       initial_num_samples: null
     max_inflight: 2
     max_players: 24
     archive:
       path: ./runs/{run_id}
       flush_every: 50
       on_exists: error
     dedup:
       enabled: auto
     kv_cache:
       enabled: false
       max_entries: 8
     embedding_mode: static
     seed: 42
     plugin_options: {}

Load and save
-------------

:func:`~mllm_shap.explain_config_from_yaml` validates YAML text and
:func:`~mllm_shap.explain_config_to_yaml` writes every key back, defaults included:

.. code-block:: python

   from pathlib import Path

   from mllm_shap import ExplainConfig, explain_config_from_yaml, explain_config_to_yaml

   Path("config.yaml").write_text(
       "backend:\n"
       "  kind: mock\n"
       "  model_id: stub\n"
       "explanation:\n"
       "  estimator: exact\n",
       encoding="utf-8",
   )
   config = explain_config_from_yaml(Path("config.yaml").read_text(encoding="utf-8"))
   assert isinstance(config, ExplainConfig)

   text = explain_config_to_yaml(config)
   Path("config.roundtrip.yaml").write_text(text, encoding="utf-8")
   print("\n".join(text.splitlines()[:8]))

.. guide-result:: config_roundtrip

In Python, ``ExplainConfig.model_validate({...})`` builds the same object. Configs
are frozen; derive variants with ``model_copy(update=...)``.

Key reference
-------------

Generated from the pydantic models, so it matches the installed version.

``backend``
~~~~~~~~~~~

.. config-table:: mllm_shap.pipeline.config.BackendConfig
   :prefix: backend

``generation``
~~~~~~~~~~~~~~

.. config-table:: mllm_shap.pipeline.config.GenerationConfig
   :prefix: generation

``explanation``
~~~~~~~~~~~~~~~

.. config-table:: mllm_shap.pipeline.config.ExplanationConfig
   :prefix: explanation

Plugin options
--------------

``explanation.plugin_options`` passes settings to one plugin of the run, keyed by
``<group>/<name>`` or by the bare name when no other plugin of the run shares it.
Groups: ``estimators``, ``estimands``, ``value_fns``, ``normalizers``, ``backends``,
``partitions``, ``absence_policies``, ``renderers``. The plugin reads them as
:attr:`PluginContext.options <mllm_shap.plugins.context.PluginContext.options>`
(:doc:`extending`). Before a run starts, a key naming no plugin of the run, an unknown
option or a wrongly typed value raises :exc:`~mllm_shap.errors.ConfigError` naming the
group, plugin and key.

.. code-block:: yaml

   explanation:
     value_fn: my_metric
     plugin_options:
       value_fns/my_metric:
         threshold: 0.5

Each plugin's options are listed where it is described: absence policies in
:doc:`masking`, value functions in :doc:`value_functions`, semivalues in
:doc:`estimands`, estimators in :doc:`choosing_an_estimator`, audio and image players
in :doc:`alignment` and :doc:`image_backends`. ``backend.options`` (``replay``,
``lmstudio``, ``transformers``): :doc:`backends`.

Archive path and re-runs
------------------------

``explanation.archive.path`` is a template. ``{run_id}`` expands to the first 16
characters of the snapshot id plus a 12-character digest of the configuration
(archive settings excluded) and model id, so changing the estimator, policy, value
function, seed or model writes a new directory. A re-run of the same config on the
same snapshot raises :exc:`~mllm_shap.errors.ArchiveExistsError` under ``on_exists:
error`` (default); ``overwrite`` replaces the old archive. ``path: ""`` skips
archiving.

One runnable file per backend sits in ``config/``: :doc:`backends`. Legacy settings:
:doc:`migrating_from_mllm_shap`.
