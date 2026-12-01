Extending mllm-shap
===================

Every stage of a run is a plugin found by name in a
:class:`~mllm_shap.PluginRegistry`. This page lists the extras, writes and tests one
plugin of each common kind, then publishes them through entry points. The snippets
share one namespace.

Optional extras
---------------

.. code-block:: bash

   pip install mllm-shap                    # core only (no torch)
   pip install "mllm-shap[transformers]"    # Hugging Face text backend
   pip install "mllm-shap[lmstudio]"        # LM Studio SDK backend
   pip install "mllm-shap[api]"             # OpenAI-compatible HTTP backend
   pip install "mllm-shap[viz]"             # matplotlib token attribution charts
   pip install "mllm-shap[proxy]"           # scikit-learn: the ProxySHAP estimator
   pip install "mllm-shap[infill]"          # masked language model of the infill policy
   pip install "mllm-shap[interactions]"    # shapiq: exact pairwise interactions
   pip install "mllm-shap[audio]"           # audio decoding and alignment
   pip install "mllm-shap[semantic]"        # encoders of embedding_cosine, bertscore,
                                            # nli_logodds and semascore
   pip install "mllm-shap[audio-semantic]"  # speech_bertscore and transcribed
   pip install "mllm-shap[image]"           # image players and fills

How plugins are built
---------------------

A plugin is registered as a factory: a callable that takes a
:class:`~mllm_shap.plugins.context.PluginContext` and returns the plugin, usually a
class whose ``__init__`` takes the context. The context carries:

- ``config``: the run's validated :class:`~mllm_shap.ExplainConfig`.
- ``options``: ``explanation.plugin_options["<group>/<name>"]`` or ``["<name>"]``,
  empty when absent. :meth:`~mllm_shap.plugins.context.PluginContext.option` reads one
  with a typed default. With ``options_model`` set to a
  :class:`~mllm_shap.protocols.plugin.PluginOptions` subclass, unknown keys and wrong
  types raise :exc:`~mllm_shap.errors.ConfigError`; without it options pass unchecked.
- ``registry``: the registry that built the plugin.

A custom value function with options
------------------------------------

This one scores the share of the base generation's words a coalition output keeps,
ignoring words shorter than the ``min_length`` option:

.. code-block:: python

   from mllm_shap import (
       ConversationSnapshot,
       ExplainConfig,
       ExplainRunner,
       Message,
       PluginGroup,
       PluginRegistry,
       Role,
       Turn,
   )
   from mllm_shap.plugins import PluginContext, register_builtin_plugins
   from mllm_shap.protocols.backend import GenerationResult
   from mllm_shap.protocols.plugin import PluginOptions


   class VocabularyOverlapOptions(PluginOptions):
       min_length: int = 1


   class VocabularyOverlapValue:
       options_model = VocabularyOverlapOptions

       def __init__(self, context: PluginContext) -> None:
           self._min_length = context.option("min_length", 1)

       @property
       def name(self) -> str:
           return "vocab_overlap"

       def _words(self, result: GenerationResult) -> set[str]:
           return {w for w in result.text.split() if len(w) >= self._min_length}

       def score(self, base: GenerationResult, candidate: GenerationResult) -> float:
           reference = self._words(base)
           if not reference:
               return 0.0
           return len(reference & self._words(candidate)) / len(reference)


   registry = PluginRegistry()
   register_builtin_plugins(registry)
   registry.register(PluginGroup.VALUE_FNS, "vocab_overlap", VocabularyOverlapValue)

   snapshot = ConversationSnapshot.from_turns((
       Turn(messages=(Message(role=Role.USER, text="where is my parcel"),)),
   ))
   config = ExplainConfig.model_validate({
       "backend": {"kind": "mock", "model_id": "stub"},
       "explanation": {
           "estimator": "exact",
           "value_fn": "vocab_overlap",
           "absence_policy": "pad",
           "archive": {"path": ""},
           "plugin_options": {"vocab_overlap": {"min_length": 4}},
       },
   })
   output = ExplainRunner(config, registry=registry).explain_sync(snapshot)
   print(tuple(round(value, 4) for value in output.result.values))

.. guide-result:: extending_value_fn

It satisfies :class:`~mllm_shap.protocols.value.ValueFunction`. Add ``fit(corpus)``
(:class:`~mllm_shap.protocols.value.FittableValueFunction`) to see all outputs of the
run before scoring, as ``tfidf_cosine`` does.

A custom backend
----------------

A backend needs a ``model_id`` property and an async ``generate(snapshot,
generation)`` returning an object with ``text``.
:func:`~mllm_shap.value.generation_records.generation_record_from_text` builds the
record built-in value functions expect. This one answers with the prompt's words
reversed:

.. code-block:: python

   from mllm_shap.pipeline.config import GenerationConfig
   from mllm_shap.value.generation_records import generation_record_from_text


   class ReverseBackend:
       def __init__(self, context: PluginContext) -> None:
           self._model_id = context.config.backend.model_id

       @property
       def model_id(self) -> str:
           return self._model_id

       async def generate(
           self, snapshot: ConversationSnapshot, generation: GenerationConfig
       ) -> GenerationResult:
           words = " ".join(m.text for t in snapshot.turns for m in t.messages)
           reply = " ".join(reversed(words.split()))[: generation.max_new_tokens]
           return generation_record_from_text(reply)


   registry.register(PluginGroup.BACKENDS, "reverse", ReverseBackend)
   reverse_config = config.model_copy(
       update={"backend": config.backend.model_copy(update={"kind": "reverse"})}
   )
   output = ExplainRunner(reverse_config, registry=registry).explain_sync(snapshot)
   print(tuple(round(value, 4) for value in output.result.values))

.. guide-result:: extending_backend

A backend holding clients or models may implement ``async aclose()``
(:class:`~mllm_shap.protocols.backend.SupportsAclose`); the runner calls it after each
run. Its own settings go under ``backend.options``.

A custom estimator
------------------

An estimator picks the coalitions and turns their payoffs into attributions with
the run's estimand aggregator. This one evaluates the full prompt and each prompt
missing one player. From those pairs the Shapley aggregator's stratified estimate is
exactly the occlusion score :math:`v(N) - v(N \setminus \{i\})`:

.. code-block:: python

   from collections.abc import Iterator, Sequence

   from mllm_shap import CoalitionMask, PlayerSet
   from mllm_shap.protocols.estimand import EstimandAggregator


   class LeaveOneOutEstimator:
       def __init__(self, context: PluginContext | None = None) -> None:
           _ = context

       @property
       def name(self) -> str:
           return "leave_one_out"

       def bind_snapshot(self, snapshot: ConversationSnapshot) -> None:
           _ = snapshot

       def sample_masks(
           self,
           player_set: PlayerSet,
           budget_fraction: float,
           include_minimal_masks: bool,
           seed: int,
       ) -> Iterator[CoalitionMask]:
           n = player_set.num_players
           yield CoalitionMask.from_sequence((True,) * n)
           for i in range(n):
               yield CoalitionMask.from_sequence(tuple(j != i for j in range(n)))

       def estimate_attributions(
           self,
           masks: Sequence[CoalitionMask],
           payoffs: Sequence[float],
           aggregator: EstimandAggregator,
       ) -> list[float]:
           return aggregator.aggregate([mask.present for mask in masks], payoffs)


   registry.register(PluginGroup.ESTIMATORS, "leave_one_out", LeaveOneOutEstimator)
   loo_config = reverse_config.model_copy(
       update={
           "explanation": reverse_config.explanation.model_copy(
               update={"estimator": "leave_one_out"},
           ),
       },
   )
   output = ExplainRunner(loo_config, registry=registry).explain_sync(snapshot)
   print("coalitions:", output.metrics.requested)
   print(tuple(round(value, 4) for value in output.result.values))

.. guide-result:: extending_estimator

The runner adds the empty coalition, so ``base_value`` is reported (6 coalitions for
4 players: :math:`n + 2`). Leave-one-out values are not efficient. An estimator that
needs payoffs before drawing more implements
:class:`~mllm_shap.protocols.estimator.TwoPhaseEstimator`, as ``neyman_cc`` does.

A custom partitioner
--------------------

A partitioner decides what a player is. This one makes each message a player, as in
a retrieval-augmented prompt with one passage per message:

.. code-block:: python

   from mllm_shap import PlayerSpan


   class MessagePartitioner:
       def __init__(self, context: PluginContext | None = None) -> None:
           _ = context

       @property
       def name(self) -> str:
           return "messages"

       def partition(self, snapshot: ConversationSnapshot) -> PlayerSet:
           messages = snapshot.messages()
           return PlayerSet(
               player_ids=tuple(
                   f"{snapshot.snapshot_id}:{index}" for index in range(len(messages))
               ),
               spans=tuple(
                   PlayerSpan(index, 0, len(message.text), message.text)
                   for index, message in enumerate(messages)
               ),
           )


   passages = ConversationSnapshot.from_turns((
       Turn(messages=(
           Message(role=Role.SYSTEM, text="Refunds take 14 days."),
           Message(role=Role.SYSTEM, text="Shipping is free over 50 EUR."),
           Message(role=Role.USER, text="How long do refunds take?"),
       )),
   ))
   print(MessagePartitioner().partition(passages).num_players)

.. guide-result:: extending_partitioner

Register it under :attr:`PluginGroup.PARTITIONS
<mllm_shap.plugins.groups.PluginGroup.PARTITIONS>`. Each
:class:`~mllm_shap.domain.players.PlayerSpan` names a message (turns flattened) and a
character range. Absence policies edit exactly those ranges, so any partitioner works
with every policy.

Testing a plugin
----------------

Test a plugin as the pipeline uses it: register, resolve by name with a context,
assert on behaviour.

.. code-block:: python

   context = PluginContext(config=config, registry=registry)
   value_fn = registry.resolve(PluginGroup.VALUE_FNS, "vocab_overlap", context)
   base = generation_record_from_text("refund issued today")
   print(value_fn.score(base, generation_record_from_text("refund issued")))

.. guide-result:: extending_test

``resolve`` passes the plugin's ``plugin_options`` entry, validated against
``options_model``, so the plugin sees ``min_length: 4``.

Publishing plugins
------------------

Declare plugins under ``project.entry-points`` in your ``pyproject.toml``;
:class:`~mllm_shap.ExplainRunner` loads every group's entry points into its default
registry:

.. code-block:: toml

   [project.entry-points."mllm_shap.value_fns"]
   vocab_overlap = "my_package.values:VocabularyOverlapValue"

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Group
     - Purpose
   * - ``mllm_shap.estimators``
     - Coalition sampling strategies (``exact``, ``mc``, …)
   * - ``mllm_shap.estimands``
     - Payoff aggregation (``shapley``, ``banzhaf``, …)
   * - ``mllm_shap.value_fns``
     - Coalition scoring utilities (``tfidf_cosine``, ``self_logprob``, …)
   * - ``mllm_shap.normalizers``
     - Post-aggregation scaling (``identity``, ``min_max``, …)
   * - ``mllm_shap.partitions``
     - Player definitions (``tokens``, …)
   * - ``mllm_shap.absence_policies``
     - Masked snapshot rendering (``delete``, ``pad``, …)
   * - ``mllm_shap.backends``
     - Model inference connectors (``mock``, ``transformers``, …)
   * - ``mllm_shap.renderers``
     - Attribution visualization (``token_text``, ``token_bar``)

Taken names are skipped, so a third-party plugin never silently replaces a built-in;
``registry.register(..., replace=True)`` does so on purpose.

API: :doc:`../api/plugins`, :doc:`../api/protocols`. Every config key:
:doc:`config`. Notebook: :doc:`../notebooks/plugins_extending`.
