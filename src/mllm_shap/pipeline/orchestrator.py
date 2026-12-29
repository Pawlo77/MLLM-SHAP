"""Explain pipeline orchestration.

@domain pipeline
@see [[knowledge/architecture/pipeline]]
@tested-by [[tests/pipeline/test_orchestrator.py]]
"""

import dataclasses
import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from typing import cast

from ..domain.coalition import CoalitionMask
from ..domain.config import GenerationConfig
from ..domain.conversation import ConversationSnapshot
from ..domain.enums import EmbeddingMode
from ..domain.generation import ForcedScore, GenerationRecord
from ..domain.players import PlayerSet
from ..errors import ConfigError, ReplayMissError
from ..estimation._shared import budget_fraction
from ..estimation.normalizers import apply_efficiency
from ..estimation.stopping import check_stop
from ..masking.builder import MaskBuilder
from ..masking.codec import MaskCodec
from ..plugins.groups import PluginGroup
from ..plugins.options import plugin_option_values
from ..protocols.backend import (
    GenerationResult,
    GenerativeBackend,
    ProducesMedia,
    ReplaySource,
    ReportsCost,
    SupportsKvCache,
    SupportsLogprobs,
    SupportsTeacherForcing,
)
from ..protocols.estimand import EstimandAggregator
from ..protocols.estimator import (
    EstimatorStrategy,
    ProvidesStandardErrors,
    TwoPhaseEstimator,
)
from ..protocols.masking import AbsencePolicy
from ..protocols.normalizer import Normalizer
from ..protocols.value import (
    DeclaresValueInfo,
    FittableValueFunction,
    PreparesScores,
    RequiresEmbeddings,
    RequiresLogprobs,
    RequiresTeacherForcing,
    ValueFunction,
)
from ..runtime.archive import BASE_GENERATION_FILE, RunArchive
from ..runtime.dedup import CoalitionDedupRegistry, build_coalition_key, dedup_enabled
from ..runtime.kv_cache import build_snapshot_prefix_hash
from ..runtime.metrics import CostCounters, PerfSummary
from ..runtime.scheduler import (
    CoalitionJob,
    GenerateFn,
    InferenceScheduler,
    SchedulerMetrics,
)
from ..runtime.store import HotResultStore
from ..value.generation_records import generation_record_from_text
from .config import StopConfig
from .context import ExplainContext
from .manifest import EmbeddingSource, RunManifest
from .result import ExplainResult, ExplainRunOutput

logger = logging.getLogger(__name__)

_Planned = tuple[CoalitionMask, str, str, int]
"""A scheduled coalition draw: mask, coalition key, prompt prefix hash and draw."""


class ExplainOrchestrator:
    """Wire partition, sampling, generation, scoring, and aggregation."""

    def __init__(
        self,
        context: ExplainContext,
        backend: GenerativeBackend,
    ) -> None:
        """Bind the run context and the backend that generates coalitions."""
        self._context = context
        self._backend = backend
        self._generation = context.config.generation
        self._kv_cache_baseline = (0, 0)
        # Backend records with model embeddings, by generated text; filled only
        # when the value function needs embeddings.
        self._embedded: dict[str, GenerationRecord] = {}
        # Set when the value function scores teacher-forced continuations; the
        # continuations are fixed once the base generation is known.
        self._forcing: RequiresTeacherForcing | None = None
        self._continuations: tuple[str, ...] = ()

    async def run(self) -> ExplainRunOutput:
        """Execute the configured explain pipeline and return attributions."""
        telemetry = self._context.resolved_telemetry()
        run_started = time.perf_counter()
        cost_before = self._backend_cost()
        generation_ms = 0.0
        scoring_ms = 0.0
        aggregation_ms = 0.0

        with telemetry.span("orchestrator.run"):
            config = self._context.config
            explanation = config.explanation
            registry = self._context.registry
            plugin_context = self._context.plugin_context()
            snapshot = self._context.snapshot
            player_set = self._context.player_set
            logger.info(
                "explain run %s started: %d players, estimator %s, backend %s",
                self._context.run_id,
                player_set.num_players,
                explanation.estimator,
                config.backend.kind,
            )

            estimator = cast(
                EstimatorStrategy,
                registry.resolve(
                    PluginGroup.ESTIMATORS, explanation.estimator, plugin_context
                ),
            )
            estimator.bind_snapshot(snapshot)

            aggregator = cast(
                EstimandAggregator,
                registry.resolve(
                    PluginGroup.ESTIMANDS,
                    explanation.estimand.value,
                    plugin_context,
                ),
            )

            value_fn = cast(
                ValueFunction,
                registry.resolve(
                    PluginGroup.VALUE_FNS, explanation.value_fn, plugin_context
                ),
            )

            self._check_output(value_fn)
            self._check_logprobs(value_fn)
            self._check_teacher_forcing(value_fn)
            if (
                isinstance(value_fn, RequiresEmbeddings)
                and value_fn.needs_embeddings
                and not self._generation.compute_embeddings
            ):
                self._generation = self._generation.model_copy(
                    update={"compute_embeddings": True}
                )

            normalizer = cast(
                Normalizer,
                registry.resolve(
                    PluginGroup.NORMALIZERS, explanation.normalizer, plugin_context
                ),
            )

            absence_policy = cast(
                AbsencePolicy,
                registry.resolve(
                    PluginGroup.ABSENCE_POLICIES,
                    explanation.absence_policy,
                    plugin_context,
                ),
            )
            mask_builder = MaskBuilder(
                absence_policy,
                plugin_option_values(
                    registry,
                    explanation.plugin_options,
                    PluginGroup.ABSENCE_POLICIES,
                    explanation.absence_policy,
                    exclude_defaults=True,
                ),
            )

            archive: RunArchive | None = None
            manifest = self._initial_manifest(value_fn)
            if self._context.archive_root is not None:
                archive = RunArchive.open(
                    self._context.archive_root,
                    manifest,
                    flush_every=explanation.archive.flush_every,
                    on_exists=explanation.archive.on_exists,
                )

            try:
                base_started = time.perf_counter()
                with telemetry.span("orchestrator.generate_base"):
                    base_record = await self._generate_base(mask_builder, player_set)
                generation_ms += (time.perf_counter() - base_started) * 1000.0
                logger.info("base generated in %.1f ms", generation_ms)

                if archive is not None:
                    archive.write_base_generation(base_record.text)
                    archive_root = self._context.archive_root
                    if archive_root is None:
                        msg = "archive root missing while archive is open"
                        raise RuntimeError(msg)
                    base_path = archive_root / BASE_GENERATION_FILE
                    if not base_path.is_file():
                        msg = "base generation was not persisted before coalition loop"
                        raise RuntimeError(msg)

                with telemetry.span("estimator.sample_masks"):
                    masks = self._ensure_boundary_masks(
                        list(
                            estimator.sample_masks(
                                player_set,
                                budget_fraction(
                                    player_set.num_players,
                                    explanation.budget.fraction,
                                    explanation.budget.evaluations_for(
                                        player_set.num_players
                                    ),
                                ),
                                explanation.include_minimal_masks,
                                explanation.seed,
                            )
                        ),
                        player_set.num_players,
                    )

                grand_mask = CoalitionMask.from_sequence(
                    (True,) * player_set.num_players
                )
                empty_mask = CoalitionMask.from_sequence(
                    (False,) * player_set.num_players
                )
                # Store is the scoring buffer for this run and must retain every
                # coalition output, including phase-two masks of two-phase
                # estimators (default LRU is 128).
                store = HotResultStore(
                    maxsize=(1 << player_set.num_players) * self._generation.num_samples
                )
                # The base generation is v(N): seed it so the grand job is a cache hit.
                store.put(
                    self._coalition_key(mask_builder, player_set, grand_mask),
                    base_record.text,
                    base_record.logprobs,
                    base_record.forced,
                    base_record.media,
                )
                dedup = (
                    CoalitionDedupRegistry()
                    if dedup_enabled(explanation.dedup, config.generation)
                    else None
                )
                scheduler = InferenceScheduler(
                    max_inflight=max(
                        explanation.max_inflight,
                        int(getattr(self._backend, "batch_size", 1)),
                    ),
                    generation=config.generation,
                    store=store,
                    dedup=dedup,
                    archive=archive,
                    progress=self._context.resolved_progress(),
                )

                if isinstance(self._backend, SupportsKvCache):
                    self._backend.set_kv_cache_enabled(
                        explanation.kv_cache.enabled, explanation.kv_cache.max_entries
                    )
                    # Backend counters are cumulative; metrics report this run only.
                    self._kv_cache_baseline = (
                        self._backend.kv_cache_hits,
                        self._backend.kv_cache_reused_tokens,
                    )

                schedule_started = time.perf_counter()
                if explanation.budget.stop is None:
                    coalition_records, metrics = await self._generate_records(
                        mask_builder,
                        player_set,
                        masks,
                        scheduler,
                        store,
                        self._generate_coalition,
                    )
                else:
                    (
                        masks,
                        coalition_records,
                        metrics,
                    ) = await self._generate_until_stable(
                        explanation.budget.stop,
                        (mask_builder, player_set, scheduler, store),
                        masks,
                        (value_fn, base_record, estimator, aggregator),
                    )
                generation_ms += (time.perf_counter() - schedule_started) * 1000.0

                scoring_started = time.perf_counter()
                payoffs = await self._score(value_fn, base_record, coalition_records)
                scoring_ms += (time.perf_counter() - scoring_started) * 1000.0

                if isinstance(estimator, TwoPhaseEstimator):
                    estimator.begin_allocation(masks, payoffs)
                    phase_two = list(estimator.sample_allocation_masks())
                    if phase_two:
                        schedule_started = time.perf_counter()
                        extra_records, extra_metrics = await self._generate_records(
                            mask_builder,
                            player_set,
                            phase_two,
                            scheduler,
                            store,
                            self._generate_coalition,
                        )
                        generation_ms += (
                            time.perf_counter() - schedule_started
                        ) * 1000.0
                        masks.extend(phase_two)
                        coalition_records.extend(extra_records)
                        metrics = _merge_metrics(metrics, extra_metrics)
                        # Rescore every coalition so corpus-fitted value functions
                        # (TF-IDF) score both phases against the same corpus.
                        scoring_started = time.perf_counter()
                        payoffs = await self._score(
                            value_fn, base_record, coalition_records
                        )
                        scoring_ms += (time.perf_counter() - scoring_started) * 1000.0

                manifest = self._with_embedding_source(manifest, value_fn)
                self._check_hash_embeddings(manifest, value_fn)
                if archive is not None:
                    archive.write_manifest(manifest)
                    archive.mark_complete()

                payoff_by_mask = dict(
                    zip((m.present for m in masks), payoffs, strict=True)
                )
                grand_value = payoff_by_mask[grand_mask.present]
                base_value = payoff_by_mask[empty_mask.present]

                aggregation_started = time.perf_counter()
                with telemetry.span("orchestrator.aggregate"):
                    raw_values = estimator.estimate_attributions(
                        masks, payoffs, aggregator
                    )
                    raw_values = apply_efficiency(
                        explanation.efficiency, raw_values, grand_value, base_value
                    )
                    normalized = normalizer.normalize(raw_values)
                    stderr = estimator_standard_errors(
                        estimator, explanation.stderr, masks, payoffs, aggregator
                    )
                aggregation_ms = (time.perf_counter() - aggregation_started) * 1000.0
            finally:
                if archive is not None:
                    archive.close()

        total_ms = (time.perf_counter() - run_started) * 1000.0
        cost = self._backend_cost() - cost_before
        logger.info(
            "explain run %s done in %.1f ms (%d coalitions, %d backend calls)",
            self._context.run_id,
            total_ms,
            metrics.requested,
            metrics.executed,
        )
        result = ExplainResult(
            estimand=explanation.estimand,
            values=tuple(normalized),
            base_value=base_value,
            grand_value=grand_value,
            stderr=stderr,
        )
        return ExplainRunOutput(
            result=result,
            metrics=metrics,
            run_id=self._context.run_id,
            manifest=manifest,
            player_set=self._context.player_set,
            perf=PerfSummary(
                total_ms=total_ms,
                generation_ms=generation_ms,
                scoring_ms=scoring_ms,
                aggregation_ms=aggregation_ms,
                forward_sequences=cost.forward_sequences,
                prompt_tokens=cost.prompt_tokens,
                generated_tokens=cost.generated_tokens,
                device_seconds=cost.device_seconds,
            ),
        )

    def _backend_cost(self) -> CostCounters:
        """Return the backend's cumulative model work; zero when it reports none."""
        if isinstance(self._backend, ReportsCost):
            return self._backend.cost_counters
        return CostCounters()

    async def _generate_coalition(
        self, snapshot: ConversationSnapshot, coalition_key: str
    ) -> str | GenerationRecord:
        """Generate (unless the value function skips it) and force one coalition."""
        forcing = self._forcing
        if forcing is not None and not forcing.reads_candidate_text:
            record: GenerationResult = GenerationRecord(text="")
        else:
            record = await self._backend.generate(
                snapshot, self._draw_settings(coalition_key)
            )
        self._keep_embeddings(record)
        forced = await self._force(snapshot)
        if forced:
            return dataclasses.replace(_as_record(record), forced=forced)
        return record if isinstance(record, GenerationRecord) else record.text

    def _draw_settings(self, coalition_key: str) -> GenerationConfig:
        """Return the backend's settings for one draw; audio and images are seeded."""
        if self._generation.output == "text":
            return self._generation
        # 60 bits of the key's digest: within the range of every seeding function.
        return self._generation.model_copy(update={"seed": int(coalition_key[:15], 16)})

    async def _generate_base(
        self,
        mask_builder: MaskBuilder,
        player_set: PlayerSet,
    ) -> GenerationRecord:
        grand_mask = CoalitionMask.from_sequence((True,) * player_set.num_players)
        masked = mask_builder.view(
            self._context.snapshot,
            player_set,
            grand_mask,
        )
        rendered = mask_builder.render(masked)
        key = self._coalition_key(mask_builder, player_set, grand_mask)
        archived = await self._archived_base(rendered, key)
        if archived is not None:
            return archived
        generated = await self._backend.generate(rendered, self._draw_settings(key))
        self._keep_embeddings(generated)
        generated_record = _as_record(generated)
        base_record = dataclasses.replace(
            self._scoring_record(generated.text),
            logprobs=generated_record.logprobs,
            media=generated_record.media,
        )
        if self._forcing is not None:
            self._continuations = self._forcing.forced_continuations(base_record)
            base_record = dataclasses.replace(
                base_record, forced=await self._force(rendered)
            )
        return base_record

    async def _archived_base(
        self, rendered: ConversationSnapshot, key: str
    ) -> GenerationRecord | None:
        """Return the base generation of a replay source's archive, if it has one.

        A text base is found by its prompt, a spoken or drawn one by the full input's
        ``key``: archives of one prompt may differ in voice, size or output.
        """
        backend = self._backend
        if not isinstance(backend, ReplaySource):
            return None
        if self._generation.output == "text":
            found = backend.archived_base(self._context.snapshot.snapshot_id)
        else:
            row = backend.archived_row(key)
            found = None if row is None else (row.generation_text, row)
        if found is None:
            return None
        text, grand = found
        base_record = dataclasses.replace(
            self._scoring_record(text),
            logprobs=None if grand is None else grand.logprobs,
            media=() if grand is None else grand.media,
        )
        if self._forcing is None:
            return base_record
        self._continuations = self._forcing.forced_continuations(base_record)
        archived = {} if grand is None else dict(grand.forced)
        if all(text in archived for text in self._continuations):
            return dataclasses.replace(base_record, forced=archived)
        if not backend.has_fallback:
            msg = (
                "the replay archives lack the teacher-forced scores of "
                f"{[t[:30] for t in self._continuations]} for the full input"
            )
            raise ReplayMissError(msg)
        return dataclasses.replace(base_record, forced=await self._force(rendered))

    async def _force(self, snapshot: ConversationSnapshot) -> dict[str, ForcedScore]:
        """Score the value function's continuations under ``snapshot``."""
        if self._forcing is None:
            return {}
        backend = cast(SupportsTeacherForcing, self._backend)
        scores = await backend.score_continuations(
            snapshot, self._continuations, self._forcing.forced_top_k
        )
        return dict(zip(self._continuations, scores, strict=True))

    def _check_teacher_forcing(self, value_fn: ValueFunction) -> None:
        """Refuse a teacher-forcing value function on a backend without it.

        Raises:
            ConfigError: Naming the backend, before any generation runs.
        """
        if not (
            isinstance(value_fn, RequiresTeacherForcing)
            and value_fn.needs_teacher_forcing
        ):
            return
        if isinstance(self._backend, SupportsTeacherForcing) and (
            self._backend.forces_continuations
        ):
            self._forcing = value_fn
            return
        msg = (
            f"value_fn {self._context.config.explanation.value_fn!r} scores "
            "teacher-forced continuations, which backend "
            f"{self._context.config.backend.kind!r} cannot do; use the "
            "transformers backend"
        )
        raise ConfigError(msg)

    def _check_output(self, value_fn: ValueFunction) -> None:
        """Refuse an output the backend cannot return or the value cannot score.

        Raises:
            ConfigError: Naming the medium, before any generation runs.
        """
        output = self._generation.output
        served = (
            self._backend.output_modalities
            if isinstance(self._backend, ProducesMedia)
            else {"text"}
        )
        if output not in served:
            msg = (
                f"backend {self._context.config.backend.kind!r} cannot serve "
                f"generation.output {output!r}, only {', '.join(sorted(served))}"
            )
            raise ConfigError(msg)
        needs = value_fn.info.needs if isinstance(value_fn, DeclaresValueInfo) else ()
        for medium in ("audio", "image"):
            if medium in needs and output != medium:
                msg = (
                    f"value_fn {self._context.config.explanation.value_fn!r} scores "
                    f"{medium}; set generation.output: {medium} on a backend that "
                    "returns it"
                )
                raise ConfigError(msg)

    def _check_logprobs(self, value_fn: ValueFunction) -> None:
        """Refuse a value function that needs logprobs on a backend without them.

        Raises:
            ConfigError: Naming the backend, before any generation runs.
        """
        if not (isinstance(value_fn, RequiresLogprobs) and value_fn.needs_logprobs):
            return
        if self._generation.output != "text":
            msg = (
                f"value_fn {self._context.config.explanation.value_fn!r} needs token "
                "logprobs, which only text answers have; set generation.output: text"
            )
            raise ConfigError(msg)
        if isinstance(self._backend, SupportsLogprobs) and (
            self._backend.returns_logprobs
        ):
            return
        msg = (
            f"value_fn {self._context.config.explanation.value_fn!r} needs token "
            f"logprobs, which backend {self._context.config.backend.kind!r} does "
            "not return; use the transformers or api backend"
        )
        raise ConfigError(msg)

    def _initial_manifest(self, value_fn: ValueFunction) -> RunManifest:
        """Return the manifest written before the first generation."""
        config = self._context.config
        explanation = config.explanation
        return RunManifest(
            estimand=explanation.estimand,
            run_id=self._context.run_id,
            snapshot_id=self._context.snapshot.snapshot_id,
            estimator=explanation.estimator,
            value_fn=explanation.value_fn,
            value_info=_value_info(value_fn),
            decoding={
                "temperature": self._generation.temperature,
                "top_k": self._generation.top_k,
                "seed": explanation.seed,
                "dedup": explanation.dedup.enabled,
            },
            normalizer=explanation.normalizer,
            absence_policy=explanation.absence_policy,
            absence_options=plugin_option_values(
                self._context.registry,
                explanation.plugin_options,
                PluginGroup.ABSENCE_POLICIES,
                explanation.absence_policy,
            ),
            players=explanation.players,
            backend_kind=config.backend.kind,
            model_id=self._backend.model_id,
            player_ids=self._context.player_set.player_ids,
            config=config,
        )

    def _check_hash_embeddings(
        self, manifest: RunManifest, value_fn: ValueFunction
    ) -> None:
        """Refuse to score hash vectors that carry no meaning, unless allowed.

        Raises:
            ConfigError: If a value function that reads model states was fed the
                hash vectors of a backend without them.
        """
        if manifest.embedding_source is not EmbeddingSource.HASH:
            return
        if getattr(value_fn, "allow_hash_embeddings", True):
            return
        msg = (
            f"backend {self._context.config.backend.kind!r} gives no model states, "
            f"so value_fn {value_fn.name!r} would score 8-dimensional hash vectors "
            "of the text; use a sentence encoder (the default) or set "
            "plugin_options.embedding_cosine.allow_hash_embeddings"
        )
        raise ConfigError(msg)

    def _with_embedding_source(
        self, manifest: RunManifest, value_fn: ValueFunction
    ) -> RunManifest:
        """Record in ``manifest`` which embeddings the scored records carried.

        Only the vector ``explanation.embedding_mode`` selects is compared:
        backend vectors equal to the text-derived hash vectors ``reanalyze``
        scores (the mock, LM Studio and API backends' vectors) count as
        ``"hash"``.
        """
        contextual = (
            self._context.config.explanation.embedding_mode is EmbeddingMode.CONTEXTUAL
        )
        for text in self._embedded:
            scored = self._scoring_record(text)
            hashed = generation_record_from_text(text)
            if (
                scored.contextual_embedding != hashed.contextual_embedding
                if contextual
                else scored.embedding != hashed.embedding
            ):
                return dataclasses.replace(
                    manifest,
                    embedding_source=EmbeddingSource.BACKEND,
                    embedding_model=self._backend.model_id,
                )
        if isinstance(value_fn, RequiresEmbeddings) and value_fn.needs_embeddings:
            return dataclasses.replace(manifest, embedding_source=EmbeddingSource.HASH)
        return manifest

    def _keep_embeddings(self, record: GenerationResult) -> None:
        if (
            self._generation.compute_embeddings
            and isinstance(record, GenerationRecord)
            and record.embedding
        ):
            self._embedded[record.text] = dataclasses.replace(record, media=())

    def _scoring_record(self, text: str) -> GenerationRecord:
        """Return the record scored for ``text``.

        It is the text-derived record ``reanalyze`` also scores, with the
        backend's model embeddings swapped in when they were requested.
        """
        record = generation_record_from_text(text)
        backend_record = self._embedded.get(text)
        if backend_record is None:
            return record
        return dataclasses.replace(
            record,
            embedding=backend_record.embedding,
            contextual_embedding=(
                backend_record.contextual_embedding or record.contextual_embedding
            ),
        )

    def _iter_jobs(
        self,
        mask_builder: MaskBuilder,
        planned: Sequence[_Planned],
    ) -> Iterator[CoalitionJob]:
        """Render one job at a time; a replayed coalition reuses its archived fills."""
        for mask, coalition_key, prefix_hash, draw in planned:
            masked = mask_builder.view(
                self._context.snapshot, self._context.player_set, mask, draw
            )
            row = (
                self._backend.archived_row(coalition_key)
                if isinstance(self._backend, ReplaySource)
                else None
            )
            archived = () if row is None else row.fills
            snapshot, fills = mask_builder.render_with_fills(masked, archived or None)
            packed = MaskCodec.pack(mask.present)
            yield CoalitionJob(
                coalition_key=coalition_key,
                snapshot_id=self._context.snapshot.snapshot_id,
                snapshot=snapshot,
                absence_policy=mask_builder.policy_name,
                mask_words=packed.words,
                mask_n_bits=packed.n_bits,
                prefix_hash=prefix_hash,
                model_id=self._backend.model_id,
                fills=fills,
            )

    @staticmethod
    def _ensure_boundary_masks(
        masks: list[CoalitionMask],
        num_players: int,
    ) -> list[CoalitionMask]:
        """Append the empty and grand coalitions when the sampler omitted them."""
        present = {mask.present for mask in masks}
        grand = (True,) * num_players
        empty = (False,) * num_players
        if grand not in present:
            masks.append(CoalitionMask.from_sequence(grand))
        if empty not in present:
            masks.append(CoalitionMask.from_sequence(empty))
        return masks

    def _coalition_key(
        self,
        mask_builder: MaskBuilder,
        player_set: PlayerSet,
        mask: CoalitionMask,
        draw: int = 0,
    ) -> str:
        kwargs = self._context.config.backend.options.get("processor_kwargs")
        return build_coalition_key(
            snapshot_id=self._context.snapshot.snapshot_id,
            player_ids=player_set.player_ids,
            mask_present=mask.present,
            absence_policy=mask_builder.policy_name,
            model_id=self._backend.model_id,
            generation=self._context.config.generation,
            draw=draw,
            policy_options=mask_builder.policy_options,
            processor_kwargs=kwargs if isinstance(kwargs, Mapping) else None,
        )

    async def _generate_records(
        self,
        mask_builder: MaskBuilder,
        player_set: PlayerSet,
        masks: Sequence[CoalitionMask],
        scheduler: InferenceScheduler,
        store: HotResultStore,
        generate: GenerateFn,
    ) -> tuple[list[GenerationRecord], SchedulerMetrics]:
        """Schedule ``masks`` and return their records in mask order.

        With ``num_samples`` draws the list holds that many records per mask,
        consecutive, and ``_score`` averages them.

        Jobs are rendered lazily while the scheduler consumes them. With the KV
        cache enabled they run grouped by prompt prefix; records are read back
        from ``store`` by coalition key, so they stay aligned with ``masks``.
        """
        telemetry = self._context.resolved_telemetry()
        draws = self._generation.num_samples
        planned = [
            (
                mask,
                self._coalition_key(mask_builder, player_set, mask, draw),
                build_snapshot_prefix_hash(self._context.snapshot, player_set, mask),
                draw,
            )
            for mask in masks
            for draw in range(draws)
        ]
        self._seed_replay(planned, store)
        scheduled = (
            sorted(planned, key=lambda item: item[2])
            if self._context.config.explanation.kv_cache.enabled
            else planned
        )
        logger.info("%d coalitions scheduled", len(planned))
        with telemetry.span("orchestrator.schedule"):
            metrics = await scheduler.run_iter(
                self._iter_jobs(mask_builder, scheduled),
                generate,
                total=len(planned),
            )
        if isinstance(self._backend, SupportsKvCache):
            hits_before, tokens_before = self._kv_cache_baseline
            metrics = dataclasses.replace(
                metrics,
                kv_cache_hits=self._backend.kv_cache_hits - hits_before,
                kv_cache_reused_tokens=(
                    self._backend.kv_cache_reused_tokens - tokens_before
                ),
            )
        records: list[GenerationRecord] = []
        for _, coalition_key, _, _ in planned:
            text = store.get(coalition_key)
            if text is None:
                msg = f"missing generation for coalition {coalition_key!r}"
                raise RuntimeError(msg)
            entry = store.entry(coalition_key)
            records.append(
                dataclasses.replace(
                    self._scoring_record(text),
                    logprobs=None if entry is None else entry.logprobs,
                    forced={} if entry is None else entry.forced,
                    media=() if entry is None else entry.media,
                )
            )
        return records, metrics

    async def _generate_until_stable(
        self,
        stop: StopConfig,
        run: tuple[MaskBuilder, PlayerSet, InferenceScheduler, HotResultStore],
        masks: Sequence[CoalitionMask],
        scoring: tuple[
            ValueFunction, GenerationRecord, EstimatorStrategy, EstimandAggregator
        ],
    ) -> tuple[list[CoalitionMask], list[GenerationRecord], SchedulerMetrics]:
        """Evaluate ``masks`` in chunks and stop once the stopping rule holds.

        Every ``stop.check_every`` coalitions, past the floor, the values so far are
        estimated and :func:`~mllm_shap.estimation.stopping.check_stop` decides.
        The planned masks are the upper bound; the unevaluated rest is dropped.
        """
        mask_builder, player_set, scheduler, store = run
        value_fn, base_record, estimator, aggregator = scoring
        floor = stop.min_evaluations or 2 * (player_set.num_players + 1)
        used: list[CoalitionMask] = []
        records: list[GenerationRecord] = []
        metrics: SchedulerMetrics | None = None
        previous: tuple[int, ...] | None = None
        position = 0
        while position < len(masks):
            end = min(len(masks), position + stop.check_every)
            chunk = masks[position:end]
            new_records, new_metrics = await self._generate_records(
                mask_builder,
                player_set,
                chunk,
                scheduler,
                store,
                self._generate_coalition,
            )
            used.extend(chunk)
            records.extend(new_records)
            metrics = (
                new_metrics if metrics is None else _merge_metrics(metrics, new_metrics)
            )
            position = end
            if len(used) < floor or position >= len(masks):
                continue
            payoffs = await self._score(value_fn, base_record, records)
            values = estimator.estimate_attributions(used, payoffs, aggregator)
            errors = (
                estimator.standard_errors(used, payoffs, aggregator)
                if stop.max_ci_width is not None
                and isinstance(estimator, ProvidesStandardErrors)
                else None
            )
            decision = check_stop(
                values, errors, stop.max_ci_width, stop.top_k_stable, previous
            )
            previous = decision.top
            if decision.stop:
                logger.info(
                    "stopped at %d of %d coalitions (%s)",
                    len(used),
                    len(masks),
                    decision.reason,
                )
                break
        if metrics is None:
            msg = "no coalitions were planned"
            raise RuntimeError(msg)
        return used, records, metrics

    def _seed_replay(
        self,
        planned: Sequence[_Planned],
        store: HotResultStore,
    ) -> None:
        """Load archived rows of a replay source into ``store``; refuse misses.

        A row that lacks a teacher-forced score the value function needs counts as a
        miss, so a fallback backend computes it.
        """
        backend = self._backend
        if not isinstance(backend, ReplaySource):
            return
        for mask, coalition_key, _, _ in planned:
            row = backend.archived_row(coalition_key)
            if row is not None and all(c in row.forced for c in self._continuations):
                store.put(
                    coalition_key,
                    row.generation_text,
                    row.logprobs,
                    row.forced,
                    row.media,
                )
            elif not backend.has_fallback:
                bits = "".join("1" if present else "0" for present in mask.present)
                msg = (
                    f"coalition {bits} (players present as 1) of snapshot "
                    f"{self._context.snapshot.snapshot_id!r} is not in the replay "
                    "archives; archive it first or set backend.options.fallback"
                )
                raise ReplayMissError(msg)

    async def _score(
        self,
        value_fn: ValueFunction,
        base_record: GenerationRecord,
        coalition_records: list[GenerationRecord],
    ) -> list[float]:
        """Fit corpus-dependent value functions and score every coalition."""
        with self._context.resolved_telemetry().span("orchestrator.score"):
            if isinstance(value_fn, PreparesScores):
                await value_fn.prepare(base_record, coalition_records)
            scores = score_coalitions(value_fn, base_record, coalition_records)
        draws = self._generation.num_samples
        if draws == 1:
            return scores
        return [
            sum(scores[start : start + draws]) / draws
            for start in range(0, len(scores), draws)
        ]


def _as_record(generated: GenerationResult) -> GenerationRecord:
    return (
        generated
        if isinstance(generated, GenerationRecord)
        else GenerationRecord(text=generated.text)
    )


def _value_info(value_fn: ValueFunction) -> dict[str, str]:
    info = getattr(value_fn, "manifest_info", None)
    return dict(info()) if callable(info) else {}


def score_coalitions(
    value_fn: ValueFunction,
    base_record: GenerationRecord,
    coalition_records: Sequence[GenerationRecord],
) -> list[float]:
    """Fit a corpus-dependent ``value_fn`` on all records, then score each coalition."""
    if isinstance(value_fn, FittableValueFunction):
        value_fn.fit((base_record, *coalition_records))
    return [value_fn.score(base_record, record) for record in coalition_records]


def _merge_metrics(
    first: SchedulerMetrics,
    second: SchedulerMetrics,
) -> SchedulerMetrics:
    """Sum scheduler counters from two scheduling passes.

    ``kv_cache_hits`` and ``kv_cache_reused_tokens`` are counted from the start
    of the run, so the later pass already includes the earlier one.
    """
    return SchedulerMetrics(
        requested=first.requested + second.requested,
        executed=first.executed + second.executed,
        deduplicated=first.deduplicated + second.deduplicated,
        cache_hits=first.cache_hits + second.cache_hits,
        kv_cache_hits=max(first.kv_cache_hits, second.kv_cache_hits),
        kv_cache_reused_tokens=max(
            first.kv_cache_reused_tokens, second.kv_cache_reused_tokens
        ),
    )


def estimator_standard_errors(
    estimator: EstimatorStrategy,
    requested: bool,
    masks: Sequence[CoalitionMask],
    payoffs: Sequence[float],
    aggregator: EstimandAggregator,
) -> tuple[float, ...] | None:
    """Return the estimator's standard errors when ``explanation.stderr`` asks."""
    if not requested:
        return None
    if not isinstance(estimator, ProvidesStandardErrors):
        msg = f"estimator {estimator.name!r} reports no standard errors"
        raise ConfigError(msg)
    return tuple(estimator.standard_errors(masks, payoffs, aggregator))
