How a run works
===============

:class:`~mllm_shap.ExplainRunner` runs eight stages from snapshot to attributions. Below:
stages, run output, archives, hooks, backend reuse.

Quick start
-----------

.. code-block:: python

   from mllm_shap import (
       ConversationSnapshot,
       ExplainConfig,
       ExplainRunner,
       Message,
       Role,
       Turn,
   )

   snapshot = ConversationSnapshot.from_turns((
       Turn(messages=(Message(role=Role.USER, text="Cancel my old phone plan today"),)),
   ))
   config = ExplainConfig.model_validate({
       "backend": {"kind": "mock", "model_id": "stub"},
       "explanation": {
           "estimator": "exact",
           "estimand": "shapley",
           "value_fn": "tfidf_cosine",
           "normalizer": "identity",
           "absence_policy": "pad",
           "archive": {"path": ""},
       },
   })

   output = ExplainRunner(config).explain_sync(snapshot)
   print("values:", tuple(round(value, 4) for value in output.result.values))
   print("metrics:", output.metrics)

.. guide-result:: pipeline_quick_start

The eight stages
----------------

.. figure:: /_static/guide_pipeline_stages.svg
   :alt: Eight boxes in a row from Partition to Aggregate. Base generation, Generate
         and Score write the base text, one row per coalition and the manifest to the
         run archive below. A dashed arrow runs from Score back to Render for
         neyman_cc.
   :width: 100%

   Illustrative. Stages of one run; the archive is a side branch. ``reanalyze``
   reads the archive and starts again at stage 7.

1. Partition: ``explanation.players`` splits the snapshot into a
   :class:`~mllm_shap.PlayerSet`; ``tokens`` makes one player per whitespace token.
2. Resolve: the registry builds every plugin the config names.
3. Base generation: the backend answers the full prompt once: the grand coalition's
   output, against which every other output is scored.
4. Sample: the estimator draws masks for the budget and ``seed``; the runner adds the
   empty and grand coalitions, so ``base_value`` and ``grand_value`` are always known.
5. Render and key: the absence policy builds each masked prompt (:doc:`masking`); each
   gets a dedup key and, for prefix-cache backends, a prefix hash.
6. Generate: :class:`~mllm_shap.runtime.InferenceScheduler` runs at most ``max_inflight``
   calls at once, serves repeats from the hot store and archives each output
   (:doc:`runtime`).
7. Score: the value function returns :math:`v(S)` per output; ``tfidf_cosine`` first fits
   on all outputs. ``neyman_cc`` then draws phase-two coalitions and repeats stages 5 to 7.
8. Aggregate: estimator and estimand turn payoffs into attributions, the normalizer
   rescales them, and the run returns an :class:`~mllm_shap.ExplainRunOutput`.

Run output
----------

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Field
     - Meaning
   * - ``result``
     - :class:`~mllm_shap.ExplainResult`: ``estimand``, per-player ``values``,
       ``base_value`` (:math:`v(\emptyset)`) and ``grand_value`` (:math:`v(N)`)
   * - ``metrics``
     - :class:`~mllm_shap.runtime.scheduler.SchedulerMetrics` counters (below)
   * - ``run_id``
     - Snapshot id prefix plus a digest of the configuration and model id
   * - ``manifest``
     - :class:`~mllm_shap.RunManifest` written to the archive
   * - ``perf``
     - :class:`~mllm_shap.runtime.metrics.PerfSummary`: wall-clock split between
       generation, scoring and aggregation, plus model work (``forward_sequences``,
       ``prompt_tokens``, ``generated_tokens``, ``device_seconds``) for ``mock`` and
       ``transformers``

The counters give a run's model calls:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Counter
     - Meaning
   * - ``requested``
     - Coalition jobs submitted, one per sampled coalition
   * - ``executed``
     - Jobs that called the backend
   * - ``deduplicated``
     - Jobs skipped because the same coalition key already ran
   * - ``cache_hits``
     - Jobs served from the in-memory hot store (always includes the grand coalition)
   * - ``kv_cache_hits``
     - Generations that reused a cached prompt prefix (``transformers`` with
       ``kv_cache.enabled: true``; off by default)
   * - ``kv_cache_reused_tokens``
     - Prompt tokens those hits took from the cache

Archives and reanalysis
-----------------------

With ``explanation.archive.path`` set (default ``./runs/{run_id}``) a run writes an
archive (:doc:`runtime`). :meth:`~mllm_shap.ExplainRunner.reanalyze` rescores it without
the model, here with another normalizer:

.. code-block:: python

   from pathlib import Path

   archived = config.model_copy(
       update={
           "explanation": config.explanation.model_copy(
               update={"archive": config.explanation.archive.model_copy(
                   update={"path": "runs/{run_id}"},
               )},
           ),
       },
   )
   first = ExplainRunner(archived).explain_sync(snapshot)
   root = Path("runs") / first.run_id
   print("archive files:", sorted(path.name for path in root.iterdir()))

   rescored = archived.model_copy(
       update={
           "explanation": archived.explanation.model_copy(
               update={"normalizer": "min_max"},
           ),
       },
   )
   again = ExplainRunner(rescored).reanalyze(root)
   print("explain:  ", tuple(round(value, 4) for value in first.result.values))
   print("min_max:  ", tuple(round(value, 4) for value in again.result.values))
   print("backend calls during reanalyze:", again.metrics.executed)

.. guide-result:: pipeline_reanalyze

It aggregates with the archived estimator and raises
:exc:`~mllm_shap.errors.ReanalyzeMismatchError` when the runner's estimator, absence
policy or players differ.

Optional hooks: ``progress=`` receives coalition counts, ``telemetry=`` times each stage
(:doc:`runtime`).

``explain`` and ``explain_sync``
--------------------------------

:meth:`~mllm_shap.ExplainRunner.explain` is a coroutine;
:meth:`~mllm_shap.ExplainRunner.explain_sync` runs it on a fresh event loop and raises
:exc:`RuntimeError` inside a running loop (Jupyter, async web handlers). Await it there:

.. code-block:: python

   output = await ExplainRunner(config).explain(snapshot)

Reusing a backend
-----------------

Each ``explain`` call builds and closes its backend. To keep one model or client across
prompts, pass ``backend=`` and close it yourself:

.. code-block:: python

   from mllm_shap.backends.mock import MockBackend

   runner = ExplainRunner(config, backend=MockBackend(model_id="stub"))
   prompts = ("Cancel my old phone plan today", "Cancel my plan")
   for text in prompts:
       prompt = ConversationSnapshot.from_turns((
           Turn(messages=(Message(role=Role.USER, text=text),)),
       ))
       values = runner.explain_sync(prompt).result.values
       print(text, "->", tuple(round(value, 4) for value in values))

.. guide-result:: pipeline_reuse_backend

In async code, ``await runner.aclose()`` closes an injected backend that holds
resources. Model servers: :doc:`backends`; every key: :doc:`config`.

Notebooks: :doc:`../notebooks/explain_pipeline` (one run from snapshot to JSON, every
estimator, estimand and hook) and :doc:`../notebooks/archive_reanalyze`.
