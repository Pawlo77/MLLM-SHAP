Runtime core
============

The runtime layer runs coalition evaluations: archive, dedup registry, hot store,
scheduler, failures and progress.

Run archive
-----------

:class:`~mllm_shap.runtime.archive.RunArchive` writes one
:class:`~mllm_shap.runtime.archive.CoalitionRecord` (packed mask, timing, cache-hit flag) per
coalition to ``archive.sqlite`` with the text beside it;
:meth:`~mllm_shap.runtime.archive.RunArchive.history_lazy` streams rows lazily. The
directory also holds ``manifest.json`` (:class:`~mllm_shap.RunManifest`) and the base
generation; ``reanalyze`` rescores the stored generations.
:meth:`~mllm_shap.runtime.archive.RunArchive.open` refuses an existing archive unless
``on_exists`` is ``"overwrite"``; :meth:`~mllm_shap.runtime.archive.RunArchive.load` checks
the schema version.

Coalition deduplication
-----------------------

:func:`~mllm_shap.runtime.dedup.build_coalition_key` hashes snapshot id, player order,
packed mask, absence policy, model id and generation settings with SHA-256, plus the
draw index, non-default policy options and, when set, the backend's ``processor_kwargs``
and the settings of an audio or image ``generation.output``.
:class:`~mllm_shap.runtime.dedup.CoalitionDedupRegistry` tracks keys already run;
:func:`~mllm_shap.runtime.dedup.dedup_enabled` resolves the dedup mode (``auto`` follows
``temperature == 0``).

Hot store
---------

:class:`~mllm_shap.runtime.store.HotResultStore`, an LRU from coalition key to text, holds
a run's outputs until scored. Capacity :math:`2^n` prevents early eviction; memory grows
with coalitions evaluated. The base generation seeds the grand coalition.

Scheduling
----------

:class:`~mllm_shap.runtime.scheduler.InferenceScheduler` checks the hot store, then the dedup
registry, then takes a ``max_inflight`` slot and calls the backend.
:class:`~mllm_shap.runtime.scheduler.SchedulerMetrics` counts ``requested``, ``executed``,
``deduplicated``, ``cache_hits`` and ``kv_cache_hits``. ``exact`` on "Cancel my old phone
plan today" (``mock`` backend) reports 64 requested, 63 executed and 1 cache hit (the grand
coalition).

Failure semantics
~~~~~~~~~~~~~~~~~

The first backend exception ends the run. The scheduler cancels pending jobs, collects
simultaneous failures (none is reported as "never retrieved") and re-raises the first. No
metrics or attributions come back; the archive keeps completed outputs.

Progress callbacks
~~~~~~~~~~~~~~~~~~

A :class:`~mllm_shap.runtime.progress.CoalitionProgress` passed to
:class:`~mllm_shap.runtime.scheduler.InferenceScheduler` or :class:`~mllm_shap.ExplainRunner`
gets synchronous ``on_coalitions_planned`` and ``on_coalition_finished`` calls. The default,
:class:`~mllm_shap.runtime.progress.NullCoalitionProgress`, costs almost nothing.

See also
--------

- :doc:`../guides/runtime`: usage examples
- :doc:`../guides/pipeline`: the stages of a run
- :doc:`../api/runtime`: module reference
- :doc:`../guides/config`: ``archive``, ``dedup`` and ``max_inflight`` settings
- `How a run works
  <https://github.com/Pawlo77/MLLM-SHAP/blob/main/knowledge/handbook/How%20a%20run%20works.md>`_
  in the knowledge vault
