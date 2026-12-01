Runtime core
============

The layer under :class:`~mllm_shap.ExplainRunner`: archives, dedup, the scheduler,
then logging, telemetry and benchmarks. Most users meet it only through
``explanation.archive``, ``dedup`` and ``max_inflight``. Snippets share one namespace.

Run archives
------------

An archive is a directory with ``manifest.json``, the base generation and one row per
coalition output in ``archive.sqlite``.
:meth:`~mllm_shap.runtime.archive.RunArchive.load` reads the rows back:

.. code-block:: python

   from pathlib import Path

   from mllm_shap import (
       ConversationSnapshot,
       ExplainConfig,
       ExplainRunner,
       Message,
       Role,
       Turn,
   )
   from mllm_shap.runtime import RunArchive

   snapshot = ConversationSnapshot.from_turns((
       Turn(messages=(Message(role=Role.USER, text="Who are you?"),)),
   ))
   config = ExplainConfig.model_validate({
       "backend": {"kind": "mock", "model_id": "mock"},
       "explanation": {
           "estimator": "exact",
           "absence_policy": "delete",
           "archive": {"path": "runs/{run_id}"},
       },
   })
   output = ExplainRunner(config).explain_sync(snapshot)
   root = Path("runs") / output.run_id

   print("files:", sorted(path.name for path in root.iterdir()))
   with RunArchive.load(root) as archive:
       print("base:", repr(archive.read_base_generation()[:19]))
       for record in list(archive.history_lazy())[:3]:
           print(record.record_id, repr(record.generation_text[:19]))

.. guide-result:: runtime_archive

A re-run of the same config and snapshot targets the same directory, and
:meth:`~mllm_shap.runtime.archive.RunArchive.open` never appends, so it raises
:exc:`~mllm_shap.errors.ArchiveExistsError`. ``on_exists: overwrite`` clears the old
archive first:

.. code-block:: python

   from mllm_shap.errors import ArchiveExistsError

   try:
       ExplainRunner(config).explain_sync(snapshot)
   except ArchiveExistsError as error:
       print(type(error).__name__)

   overwrite = config.model_copy(
       update={
           "explanation": config.explanation.model_copy(
               update={"archive": config.explanation.archive.model_copy(
                   update={"on_exists": "overwrite"},
               )},
           ),
       },
   )
   again = ExplainRunner(overwrite).explain_sync(snapshot)
   print("same run id:", again.run_id == output.run_id)

.. guide-result:: runtime_archive_exists

Run manifest
------------

Archive rows hold the generated text, token logprobs, teacher-forced scores and the
audio path of a spoken answer (SQLite, WAL journal). ``schema_version`` in the
manifest must equal :data:`~mllm_shap.runtime.archive.MANIFEST_SCHEMA_VERSION` and the
database's ``PRAGMA user_version``
:data:`~mllm_shap.runtime.archive.ARCHIVE_SCHEMA_VERSION`. Otherwise
:meth:`~mllm_shap.runtime.archive.RunArchive.load` raises
:exc:`~mllm_shap.errors.ManifestVersionError` (archives of 0.1.17 or earlier, for
example); re-run ``explain`` to rebuild them. The manifest records:

.. list-table::
   :header-rows: 1

   * - Field
     - Meaning
   * - ``schema_version``, ``mllm_shap_version``
     - Manifest format and the package version that wrote it
   * - ``run_id``, ``snapshot_id``
     - Run identifier and the explained snapshot
   * - ``estimand``, ``estimator``, ``value_fn``, ``normalizer``
     - How payoffs were sampled, scored and aggregated
   * - ``absence_policy``, ``players``, ``player_ids``
     - How the prompt was partitioned and masked; ``player_ids`` in mask-bit order
   * - ``backend_kind``, ``model_id``
     - Which backend and model generated the outputs
   * - ``value_info``
     - Value function settings: encoder, layer, model, library version
   * - ``decoding``
     - ``temperature``, ``top_k``, ``seed`` and the ``dedup`` policy
   * - ``config``
     - Full :class:`~mllm_shap.ExplainConfig` echo

:meth:`~mllm_shap.ExplainRunner.reanalyze` (:doc:`pipeline`) reproduces ``explain``
with the same value function. It raises :exc:`~mllm_shap.errors.ArchiveIncompleteError`
for a failed run's archive, one missing the grand or empty coalition or full-budget
rows, or one whose manifest :class:`~mllm_shap.ExplainRunner` did not write.

Coalition dedup keys
--------------------

A coalition key hashes everything that decides a generation: snapshot, player order,
mask, absence policy, model and generation settings. With ``dedup.enabled: auto``
(on at any temperature) a repeated coalition is generated once per run and repeats
share its payoff:

.. code-block:: python

   from mllm_shap.pipeline.config import DedupConfig, GenerationConfig
   from mllm_shap.runtime import build_coalition_key, dedup_enabled

   generation = GenerationConfig(temperature=0.0)
   key = build_coalition_key(
       snapshot_id="snap-1",
       player_ids=("snap-1:0:0:0", "snap-1:0:0:1"),
       mask_present=(True, False),
       absence_policy="delete",
       model_id="mock",
       generation=generation,
   )
   print(dedup_enabled(DedupConfig(enabled="auto"), generation), key[:12])

.. guide-result:: runtime_dedup

``generation.num_samples: 4`` (``temperature`` above 0) draws each coalition four
times, each with its own key and row (draw 0 keeps the single-draw key). A coalition's
value is the mean of its draws, so efficiency holds for the mean game. Such archives
cannot be reanalyzed.

The scheduler
-------------

.. figure:: /_static/guide_runtime_scheduler.svg
   :alt: A coalition job goes to the hot store; on a hit it is served from the store
         and archived as a cache hit. On a miss the dedup registry skips a seen key.
         A new key waits for a max_inflight slot, calls the backend and writes one
         archive row.
   :width: 100%

   Illustrative. One job's path through
   :class:`~mllm_shap.runtime.InferenceScheduler`; each grey box and the backend call
   increments the counter it names.

Nine jobs over three distinct keys cost three backend calls:

.. code-block:: python

   import asyncio

   from mllm_shap.masking.codec import MaskCodec
   from mllm_shap.runtime import (
       CoalitionDedupRegistry,
       CoalitionJob,
       HotResultStore,
       InferenceScheduler,
   )

   packed = MaskCodec.pack((True, False, True))

   async def generate(prompt: ConversationSnapshot) -> str:
       return prompt.turns[0].messages[0].text

   scheduler = InferenceScheduler(
       max_inflight=2,
       generation=GenerationConfig(temperature=0.0),
       store=HotResultStore(),
       dedup=CoalitionDedupRegistry(),
   )
   jobs = [
       CoalitionJob(
           coalition_key=f"key-{index % 3}",
           snapshot_id=snapshot.snapshot_id,
           snapshot=snapshot,
           absence_policy="delete",
           mask_words=packed.words,
           mask_n_bits=packed.n_bits,
           model_id="mock",
       )
       for index in range(9)
   ]
   metrics = asyncio.run(scheduler.run(jobs, generate))
   print(metrics)

.. guide-result:: runtime_scheduler

Counts passed to ``progress=`` add up over every run of one scheduler: Neyman's second
phase calls ``on_coalitions_planned`` again with the larger total.

:meth:`~mllm_shap.runtime.scheduler.InferenceScheduler.run_iter` takes any iterable
and creates coroutines only as slots free up, so an exact run never holds all
:math:`2^n` jobs in memory:

.. code-block:: python

   from mllm_shap import ExactEstimator
   from mllm_shap.masking import MaskBuilder, PadPolicy, TokenPartitioner

   players = TokenPartitioner().partition(snapshot)
   builder = MaskBuilder(PadPolicy())

   def job_stream():
       for mask in ExactEstimator.iter_masks(players):
           packed = MaskCodec.pack(mask.present)
           yield CoalitionJob(
               coalition_key=packed.words.hex(),
               snapshot_id=snapshot.snapshot_id,
               snapshot=builder.render(builder.view(snapshot, players, mask)),
               absence_policy="pad",
               mask_words=packed.words,
               mask_n_bits=packed.n_bits,
               model_id="mock",
           )

   streaming = InferenceScheduler(
       max_inflight=4,
       generation=GenerationConfig(temperature=0.0),
       store=HotResultStore(),
   )
   metrics = asyncio.run(streaming.run_iter(job_stream(), generate, total=8))
   print(metrics.requested, metrics.executed)

.. guide-result:: runtime_run_iter

Failures
~~~~~~~~

Jobs share one :class:`asyncio.TaskGroup`. When ``generate`` raises, the other jobs
are cancelled and the first exception is re-raised unwrapped (no
:class:`ExceptionGroup`), so ``except RuntimeError`` works; no partial result is
returned:

.. code-block:: python

   async def flaky(prompt: ConversationSnapshot) -> str:
       if "[MASK]" in prompt.turns[0].messages[0].text:
           msg = "backend refused a masked prompt"
           raise RuntimeError(msg)
       return "ok"

   failing = InferenceScheduler(
       max_inflight=2,
       generation=GenerationConfig(temperature=0.0),
       store=HotResultStore(),
   )
   try:
       asyncio.run(failing.run_iter(job_stream(), flaky, total=8))
   except RuntimeError as error:
       print("raised:", error)

.. guide-result:: runtime_failure

Logging
-------

Importing ``mllm_shap`` leaves the host's logging alone. Opt in with
:func:`~mllm_shap.configure_logging`:

.. code-block:: python

   import mllm_shap

   mllm_shap.configure_logging(level="INFO")              # plain lines on stderr
   mllm_shap.configure_logging(level="INFO", json=True)   # one JSON object per line
   mllm_shap.configure_logging("config/logging.example.toml")  # a [tool.logging] file

Without arguments it applies ``[tool.logging]`` of the nearest ``pyproject.toml``.
``MLLM_SHAP_LOGGING_CONFIG`` names a TOML file to apply on import;
``config/logging.example.toml`` is a starting point. At ``INFO`` the logger
``mllm_shap.pipeline.orchestrator`` reports each stage once:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Event
     - Message
   * - Run start
     - ``explain run <id> started: <n> players, estimator <name>, backend <kind>``
   * - Base generation
     - ``base generated in <ms> ms``
   * - Coalitions scheduled
     - ``<count> coalitions scheduled`` (once per sampling phase)
   * - Run end
     - ``explain run <id> done in <ms> ms (<n> coalitions, <calls> backend calls)``

``DEBUG`` adds HTTP retries and skipped plugin entry points.
``mllm_shap.backends.lmstudio.models`` logs LM Studio downloads at ``INFO``.

Telemetry and progress
----------------------

:class:`~mllm_shap.runtime.telemetry.InMemoryObservabilitySink` records one
:class:`~mllm_shap.runtime.telemetry.SpanRecord` (name, duration) per stage, and any
:class:`~mllm_shap.runtime.progress.CoalitionProgress` receives coalition counts:

.. code-block:: python

   from mllm_shap import InMemoryObservabilitySink


   class CountingProgress:
       def __init__(self) -> None:
           self.planned: list[int] = []
           self.finished = 0

       def on_coalitions_planned(self, total: int) -> None:
           self.planned.append(total)

       def on_coalition_finished(self, done: int, total: int) -> None:
           self.finished = done


   sink = InMemoryObservabilitySink()
   progress = CountingProgress()
   ExplainRunner(overwrite, telemetry=sink, progress=progress).explain_sync(snapshot)
   print("stages:", [span.name for span in sink.spans])
   print("planned:", progress.planned, "finished:", progress.finished)

.. guide-result:: runtime_telemetry

A ``tqdm`` progress bar:

.. code-block:: python

   from tqdm import tqdm


   class TqdmProgress:
       def __init__(self) -> None:
           self.bar = tqdm(total=0, unit="coalition")

       def on_coalitions_planned(self, total: int) -> None:
           self.bar.total = total
           self.bar.refresh()

       def on_coalition_finished(self, done: int, total: int) -> None:
           self.bar.update(done - self.bar.n)


   ExplainRunner(config, progress=TqdmProgress()).explain_sync(snapshot)

Callbacks run synchronously on the event loop; keep them cheap.

Benchmarks
----------

``tests/benchmarks/`` (``pytest-benchmark``) covers dedup keys, mask packing, 10k-row
archive round trips, prefix-cache lookups, exact, stratified and complementary
aggregation, a 1 000-job scheduler, TF-IDF scoring and an end-to-end mock run.

.. code-block:: bash

   make bench              # run them and write .pytest_benchmark/benchmark.json
   make bench-regression   # fail when a median is >25% slower than baseline.json

``tests/benchmarks/baseline.json`` was recorded on 2026-10-12 on an Apple M4 (10
cores, 16 GB RAM), macOS 26.5.1 (Darwin 25.5.0), CPython 3.12.12. On other hardware,
record a local baseline first. ``make check`` skips benchmarks; a weekly CI workflow
runs ``make bench`` and keeps the report. Run ``make bench-regression`` before
changing hot paths in ``runtime/``, ``masking/`` or ``estimation/``.

Notebook: :doc:`../notebooks/runtime_core`.
