Masking views
=============

A partitioner splits a conversation into players; an absence policy renders the prompt a
coalition sees. Both run on "Cancel my old phone plan today", then message players and
config. The snippets share one snapshot.

Partition tokens
----------------

.. code-block:: python

   from mllm_shap import ConversationSnapshot, Message, Role, Turn
   from mllm_shap.masking import TokenPartitioner

   turn = Turn(messages=(Message(role=Role.USER, text="Cancel my old phone plan today"),))
   snapshot = ConversationSnapshot(turns=(turn,), snapshot_id="demo-snap")

   players = TokenPartitioner().partition(snapshot)
   print(players.num_players, "players:", players.player_ids[0], "...", players.player_ids[-1])

.. guide-result:: masking_partition

Six words, six players, :math:`2^6 = 64` coalitions. Ids come from snapshot id and token
position: stable, in mask-bit order in the manifest.

Absence policies
----------------

A :class:`~mllm_shap.CoalitionMask` marks present players;
:class:`~mllm_shap.masking.MaskBuilder` renders the prompt for the backend. Coalition
{Cancel, phone, plan} under three policies:

.. code-block:: python

   from mllm_shap import CoalitionMask
   from mllm_shap.masking import DeletePolicy, MaskBuilder, NeutralPolicy, PadPolicy

   mask = CoalitionMask.from_sequence((True, False, False, True, True, False))
   for policy in (DeletePolicy(), PadPolicy(), NeutralPolicy()):
       builder = MaskBuilder(policy)
       rendered = builder.render(builder.view(snapshot, players, mask))
       print(f"{policy.name:8s}{rendered.turns[0].messages[0].text}")

.. guide-result:: masking_absence_policies

``infill`` asks a masked language model for each absent word (extra ``infill``, default
``roberta-base``):

.. code-block:: python

   from mllm_shap.masking import InfillPolicy

   builder = MaskBuilder(InfillPolicy())
   print(builder.render(builder.view(snapshot, players, mask)).turns[0].messages[0].text)

.. code-block:: text

   Cancel your cell phone plan .

Recorded with mllm-shap 0.11.1 and transformers 5.24.1; the docs build has no model
weights to re-run it.

Above ``temperature`` 0, ``infill`` samples the absent words left to right, so each word
sees the ones drawn before it. Every draw of a coalition (``generation.num_samples``)
gets its own fill, seeded by ``seed``, the masked text and the draw, so a rerun repeats
it. The run archive keeps the words of every draw, a replay reads them back without the
fill model, and the manifest lists every policy option under ``absence_options``:

.. code-block:: yaml

   generation: {temperature: 0.7, top_k: 0, num_samples: 4}
   explanation:
     absence_policy: infill
     plugin_options:
       infill: {temperature: 0.7, seed: 1}

``llm_fill`` asks a causal language model for one word per blank of each message and
writes the words into the blanks (extra ``infill``). Option ``model`` names it (default
``Qwen/Qwen3-4B-Instruct-2507``); ``self: true`` takes the explained model instead
(``transformers`` backend, text models only, loaded a second time at the backend's
revision). A reply with the wrong number of words is retried once above temperature 0,
then replaced by the ``roberta-base`` fill at temperature 0 and logged as a warning.

.. list-table::
   :header-rows: 1
   :widths: 14 52 34

   * - Policy
     - Absent word becomes
     - Options
   * - ``delete``
     - Nothing; the separating whitespace goes too (``"a b c"`` without ``b`` is
       ``"a c"``)
     - none
   * - ``pad``
     - One placeholder per word
     - ``placeholder`` (``[MASK]``), ``image_fill``
   * - ``neutral``
     - A filler of the same width
     - ``fill_char`` (``_``), ``image_fill``
   * - ``infill``
     - The masked language model's top word, or above temperature 0 a sampled word
       per draw; removal stays on-manifold
     - ``model`` (``roberta-base``), ``revision``, ``temperature`` (0), ``seed``,
       ``image_fill``
   * - ``llm_fill``
     - A causal language model's word; kept words never change
     - ``model`` (``Qwen/Qwen3-4B-Instruct-2507``) or ``self``, ``revision``,
       ``temperature`` (0), ``seed``, ``image_fill``

Policies edit only the partitioner's spans (``PlayerSet.spans``) and never re-tokenise;
other text and whitespace stay. ``delete`` cuts audio players (:doc:`alignment`), the
others silence them; image fills: :doc:`image_backends`. Trade-offs:
:doc:`../theory/masking`.

Message players
---------------

``players: messages`` (:class:`~mllm_shap.masking.MessagePartitioner`) makes each
non-empty message a player labelled ``"<role>[/<speaker>] <n>: "`` plus its first 30
characters (``n`` from 1). ``delete`` empties an absent message; ``pad`` and ``neutral``
replace its text. Option ``roles`` (default: all) keeps other roles, such as the system
prompt, always present; ``players: tokens`` takes it too:

.. code-block:: python

   from mllm_shap import ExplainConfig
   from mllm_shap.masking import MessagePartitioner
   from mllm_shap.plugins import PluginContext

   chat = ConversationSnapshot.from_turns((
       Turn(
           messages=(
               Message(role=Role.SYSTEM, text="Answer briefly."),
               Message(role=Role.USER, text="Is the sky blue?", speaker="ana"),
               Message(role=Role.USER, text="Why?", speaker="ben"),
           )
       ),
   ))
   config = ExplainConfig.model_validate({
       "backend": {"kind": "mock", "model_id": "stub"},
       "explanation": {
           "players": "messages",
           "plugin_options": {"messages": {"roles": ["user"]}},
       },
   })
   options = config.explanation.plugin_options["messages"]
   chat_players = MessagePartitioner(
       PluginContext(config=config, options=options)
   ).partition(chat)
   for span in chat_players.spans:
       print(span.display_label)
   view = MaskBuilder(DeletePolicy()).view(
       chat, chat_players, CoalitionMask.from_sequence((False, True))
   )
   print([m.text for m in MaskBuilder(DeletePolicy()).render(view).messages()])

.. guide-result:: masking_messages

Resolve plugins from config
---------------------------

Built-ins: the ``tokens``, ``sentences``, ``messages`` and ``phrases`` partitions (audio
and image: :doc:`alignment`, :doc:`image_backends`) and the five policies above.
:class:`~mllm_shap.ExplainRunner` resolves them from ``explanation.players`` and
``explanation.absence_policy``:

.. code-block:: python

   from mllm_shap import ExplainConfig, PluginGroup, PluginRegistry
   from mllm_shap.plugins import PluginContext, register_builtin_plugins

   registry = PluginRegistry()
   register_builtin_plugins(registry)
   config = ExplainConfig.model_validate({
       "backend": {"kind": "mock", "model_id": "stub"},
       "explanation": {"players": "tokens", "absence_policy": "pad"},
   })
   context = PluginContext(config=config, registry=registry)

   partitioner = registry.resolve(
       PluginGroup.PARTITIONS, config.explanation.players, context
   )
   policy = registry.resolve(
       PluginGroup.ABSENCE_POLICIES, config.explanation.absence_policy, context
   )
   print(type(partitioner).__name__)
   print(type(policy).__name__)

.. guide-result:: masking_plugins

Schema: :doc:`config`. Your own partitioner or policy: :doc:`extending`. Notebook:
:doc:`../notebooks/masking_views`.
