Masking
=======

Masking turns a :class:`~mllm_shap.ConversationSnapshot` and a
:class:`~mllm_shap.CoalitionMask` into the prompt the model sees. Partitioning picks players,
the absence policy renders absent ones, the codec keys each mask.

Partitioning
------------

:class:`~mllm_shap.masking.partitions.TokenPartitioner` makes each whitespace token a
player, with an id from the snapshot id and its position, and returns a
:class:`~mllm_shap.PlayerSet` in mask-bit order. Other partitioners (sentences, messages,
image regions) return other player sets (:doc:`../guides/extending`).

Absence policies
----------------

"Cancel my old phone plan today" with ``Cancel``, ``phone`` and ``today`` present:

.. list-table::
   :header-rows: 1
   :widths: 14 36 50

   * - Policy
     - Rendered prompt
     - Trade-off
   * - ``delete`` (default)
     - ``Cancel phone today``
     - Later tokens shift; the empty coalition is empty text, scored as :math:`v(\emptyset)`.
   * - ``pad``
     - ``Cancel [MASK] [MASK] phone [MASK] today``
     - No shift; the placeholder must suit the tokenizer and model.
   * - ``neutral``
     - ``Cancel __ ___ phone ____ today``
     - Keeps string length (``_`` per character), no special token.
   * - ``infill``
     - a masked language model's top word per gap
     - Natural text; extra ``infill`` (:doc:`../guides/masking`).

Structural sharing
------------------

A :class:`~mllm_shap.masking.builder.MaskedSnapshot` references the original snapshot and
differs only in mask and policy until :class:`~mllm_shap.masking.builder.MaskBuilder`
renders it.

Packed masks
------------

:class:`~mllm_shap.masking.codec.MaskCodec` packs a mask into little-endian bytes and
hashes them with BLAKE2b: the coalition above, bits ``1 0 0 1 0 1``, is the byte
:math:`1 + 8 + 32 = 41`. The hash ignores ``PYTHONHASHSEED``, so keys match across runs and
machines.

:class:`~mllm_shap.masking.space.MaskSpace` maps feature-level splits back to full masks
when some positions are always present; it serves custom samplers, not
:class:`~mllm_shap.ExplainRunner`.

See also
--------

- :doc:`../guides/masking`: usage examples
- :doc:`../api/masking`: module reference
- :doc:`../guides/config`: ``players`` and ``absence_policy`` settings
