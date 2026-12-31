Release notes
=============

Changes in each published ``mllm-shap`` version. Newest first.

.. _release-unreleased:

Unreleased
----------

Added
~~~~~

- ``GenerationRecord.media`` holds generated audio and images as
  :class:`~mllm_shap.domain.generation.OutputMedia`. Run archives store the bytes, so
  replays and ``reanalyze`` score them without the model. Archives now have version 6;
  version 5 still loads.
- ``generation.output`` (``text``, ``audio`` or ``image``) with the blocks
  ``generation.audio`` and ``generation.image``. Text runs keep their coalition keys and
  run ids. Backends list what they return in ``output_modalities``; a run that needs
  another medium stops before generating.
- Each audio or image answer gets ``generation.seed`` from its coalition key, so a rerun
  draws the same answers.
- Backend ``mock_media_out`` speaks each prompt word as a tone and value function
  ``media_agreement`` counts the samples voiced in both answers, so spoken-answer games
  have closed-form Shapley values.
- The ``api`` backend returns spoken answers from OpenAI-compatible servers.
- :func:`~mllm_shap.viz.plot_output_media` draws the full answer's waveform above those
  of the best coalitions.

Changed
~~~~~~~

- ``GenerationRecord.audio_path`` is replaced by ``media``, and the speech encoder and
  recognizer protocols take encoded bytes instead of a path.
- ``InferenceScheduler`` calls ``generate`` with the snapshot and its coalition key.

.. _release-0-12-1:

0.12.1 (2026-12-24)
-------------------

Fixed
~~~~~

- ``reanalyze`` and ``rescore`` score a coalition by the mean of its
  ``generation.num_samples`` draws, as ``explain`` does. They used one draw, so archives
  of runs with several draws gave other values on replay.

.. _release-0-12-0:

0.12.0 (2026-12-07)
-------------------

Added
~~~~~

- ``infill`` options ``temperature`` and ``seed``: above temperature 0 the absent words
  are sampled left to right, each seeing the words drawn before it. Each draw of a
  coalition (``generation.num_samples``) gets its own fill, seeded by ``seed``, the
  masked text and the draw.
- The ``llm_fill`` absence policy (extra ``infill``): a causal language model (option
  ``model``, default ``Qwen/Qwen3-4B-Instruct-2507``), or with ``self: true`` the explained
  model, lists one word per blank of each message, written into the blanks. A reply with
  the wrong number of words is retried once above temperature 0, then replaced by the
  ``roberta-base`` fill at temperature 0 and logged.
- Run archives keep the fill words of every coalition draw, and replays and ``rescore``
  read them instead of calling the fill model. The manifest records every absence-policy
  option under ``absence_options``. Older archives and manifests still load.
- ``sgpa_segments`` aligns other languages than English. Option ``language`` (default
  ``en``, a code or ``auto``) and ``AudioPart.language`` pick the model; non-English
  clips use :class:`~mllm_shap.alignment.MmsCtc` (``facebook/mms-1b-all`` adapters).
  ``auto`` detects the language from the transcript with ``lingua`` (now in the
  ``audio`` extra), only among ``detect_languages`` when set, and falls back to English
  below ``detect_min_confidence``.
- Options ``edge_window_s``, ``gap_pad_s`` and ``silence_ratio`` set the boundary search;
  their defaults keep today's boundaries.
- Estimand ``owen``: Owen values over a nested grouping of the players given in
  ``explanation.groups``. ``exact`` computes them from the full table; ``permutation``
  samples orders that keep every group together, with standard errors
  (``explanation.stderr``) and the ``max_ci_width`` stopping rule, and is exact once
  every grouped prefix is evaluated.
- Partition ``phrases`` (extra ``syntax``, spaCy): the word players of ``tokens`` or
  ``sgpa_segments`` grouped by message, sentence and dependency subtree. An ``owen`` run
  without ``explanation.groups`` uses this grouping and archives it; plots number each
  label with its top-level group.

Changed
~~~~~~~

- Characters keep their accents and case when the alignment model's vocabulary holds
  them; English targets are unchanged.

The default ``infill`` (temperature 0) renders the same fills and coalition keys as
0.11.5.

.. _release-0-11-5:

0.11.5 (2026-12-03)
-------------------

Fixed
~~~~~

- Batched transformers generation of image prompts of different lengths works on
  Qwen2.5-VL. ``collate_inputs`` stacked the per-token ``mm_token_type_ids`` unpadded,
  so the batch failed with a size mismatch; they are now left-padded with the text type,
  and text-only rows get all-text types.

.. _release-0-11-4:

0.11.4 (2026-12-02)
-------------------

Fixed
~~~~~

- ``neyman_cc`` phase one reaches every coalition size. It filled sizes from the edges,
  so below about :math:`16n` the middle sizes stayed empty and values were biased. A
  pass now cuts a random permutation into blocks of the emptiest size, middle first. The
  bias drops to the noise level at :math:`8n` and shrinks at :math:`4n`.

- The error for a semivalue estimand with an unsupported estimator lists every estimator
  it accepts (``exact``, ``mc``, ``loo``, ``lime``, ``permutation``), not only ``mc`` and
  ``exact``.

.. _release-0-11-3:

0.11.3 (2026-12-01)
-------------------

Fixed
~~~~~

- ``mc`` standard errors are ``inf`` for a player with no coalition-size stratum observed
  on both sides. Its value is a placeholder 0, yet its error was 0: the interval claimed
  an exact value and ``max_ci_width`` could stop early. The CLI writes ``Infinity`` in
  JSON.

.. _release-0-11-2:

0.11.2 (2026-12-01)
-------------------

Changed
~~~~~~~

- The ``transformers`` backend's ``processor_kwargs`` (``max_pixels``, say) are hashed
  into the coalition keys when set, so runs with other processor settings no longer
  share cached or archived generations. Runs without them keep their keys.

Fixed
~~~~~

- ``plot_image_players`` shades each region with an opacity that grows with its
  value's size, so cells near zero no longer veil the picture, and names cells only
  when there are at most 12 players.

.. _release-0-11-1:

0.11.1 (2026-11-30)
-------------------

Changed
~~~~~~~

- ``sgpa_segments`` loads its default aligner once per process and options
  (``default_aligner``), and an aligner keeps its last 256 alignments, keyed by the
  transcript tokens and the audio's SHA-256. Explaining one spoken prompt many times
  (every estimator, budget and seed) reloaded the wav2vec2 model and realigned the same
  audio on every run. Players do not change.

.. _release-0-11-0:

0.11.0 (2026-11-30)
-------------------

Added
~~~~~

- ``explanation.players: image_grid`` cuts every image into a grid of cells on the
  processor's patch steps (``snap_px``), and ``image_boxes`` makes each box category of
  the first image a player plus the background, smaller categories winning overlaps.
  Both need the new ``image`` extra (Pillow).
- ``pad``, ``neutral`` and ``infill`` take ``image_fill`` (``grey``, ``mean``, ``blur``
  or ``noise``) for absent image regions; ``delete`` drops an image only when its
  whole-image players are absent and refuses region players. A non-default fill is
  hashed into the coalition key.
- ``image_removal_metrics`` scores image players on ``snap_px`` patches against seeded
  random regions of the same area; the circularity flag compares the image fill too.
- Image inputs: the ``transformers`` backend sends images through the processor's
  chat template (Qwen2.5-VL, Qwen3-Omni) and scores teacher-forced continuations of
  image prompts; ``api`` sends data-URI ``image_url`` parts; ``lmstudio`` uploads each
  image once and attaches it to its user message. ``backend.options.processor_kwargs``
  reaches the processor call, and the ``transformers`` extra adds Pillow and
  torchvision.
- Omni models (``Qwen2.5-Omni``, ``Qwen3-Omni``) generate, score and embed through
  their text thinker, without the prefix cache.
- ``mock_image`` answers one token per visible coloured square, so grid players over
  one square per cell have closed-form Shapley values; ``plot_image_players`` and
  ``plot_conversation`` shade image players over their picture.
- ``generation.content_order: in_order`` sends a message's text and media parts where
  they stand (transformers and API backends); the default ``legacy`` keeps the 0.10.0
  inputs. Any value but ``legacy`` is hashed into the coalition key.
- Teacher-forced value functions score audio prompts on ``transformers``: the
  processor features go into the forced pass, one audio prompt per pass in a batch.
- ``ImagePart`` holds an image by path or bytes; snapshot JSON reads and writes
  ``{"type": "image", "path" or "data": ...}`` parts and the snapshot id hashes the image
  bytes. Text and audio snapshot ids are unchanged.

Changed
~~~~~~~

- Text spans are rendered and infilled inside their own text part, so media between
  text parts keep their place; a span crossing two text parts still merges them. ``Message.text`` skips
  empty text parts.
- ``PlayerSpan`` gains ``region`` (disjoint pixel boxes of an image player) and ``part`` (which
  audio or image part a media player sits in). ``Message.with_media(media, index)``
  replaces ``Message.with_audio`` and ``Message.with_text_parts`` replaces text parts in
  place.
- ``sgpa_segments`` and ``uniform_segments`` give players in every audio clip of a
  message: each clip pairs with its own text part, or else with its own sentence, and
  its spans carry the clip as ``part``. Messages with one clip are unchanged.
- Run JSON labels carry ``part`` (``null`` for text players) and ``region``; interaction labels use
  ``PlayerSpan.display_label``; ``plot_conversation`` draws one waveform strip per clip.
- Coalition keys hash the absence policy's non-default options (``pad``'s
  ``placeholder``, ``neutral``'s ``fill_char``), so runs that differ only in such an
  option no longer share cached or archived values. Runs with default options keep
  their keys; an archive written with a non-default option no longer replays.

.. _release-0-10-1:

0.10.1 (2026-11-29)
-------------------

Fixed
~~~~~

- ``RunArchive.load`` opens a finished archive as immutable when its ``-wal`` file is missing
  or empty, so it takes no SQLite locks and writes no ``-shm`` file. Concurrent replays on NFS
  failed now and then with ``locking protocol``, and read-only folders could not be opened.
  An archive whose WAL still holds pages is read as before.

.. _release-0-10-0:

0.10.0 (2026-11-20)
-------------------

Added
~~~~~

- ``generation.num_samples`` draws each coalition several times. The coalition's value
  is the mean of its draws' values and every draw is archived under its own key (draw 0
  keeps the key of a single-draw run, so earlier archives still replay). It needs
  ``temperature`` above 0, because greedy draws repeat. The base answer is the grand
  coalition's first draw.
- ``explanation.players: uniform_segments`` cuts each audio message into equal-duration
  segments on a ``frame_ms`` grid, by default as many as the transcript has words, so it is
  the matched-count control of ``sgpa_segments``. The transcript is not sent.

.. _release-0-9-1:

0.9.1 (2026-11-19)
------------------

Fixed
~~~~~

- The ``transformers`` prefix cache works with ``transformers`` 5. The backend cut a cached
  prefix back with a positive ``crop`` value, which version 5 rejects, so greedy generation
  with the cache failed. It now passes a negative value, which versions 4 and 5 both read as
  tokens to drop.
- Audio generation joins the ``batch_size`` queue. Audio prompts used to bypass it and ran one
  at a time, so ``batch_size: 32`` made ``Qwen2-Audio-7B`` slower than ``batch_size: 1``. They
  now stack their features and pad their ids like text prompts: on one H100 PCIe 20 rows of
  16 coalitions took 62 s at batch 32 against 593 s at batch 1.
- ``Voxtral`` audio prompts use the format its mistral-common tokenizer accepts. That tokenizer
  has no template string, so the backend did not send audio as structured parts, and it takes
  each clip as ``base64`` WAV, not as an array.

.. _release-0-9-0:

0.9.0 (2026-11-17)
------------------

Added
~~~~~

- Estimands ``beta_shapley`` (options ``alpha``, ``beta``) and ``weighted_banzhaf``
  (option ``p``); they need estimator ``mc``, ``exact``, ``permutation``, ``lime`` or
  ``loo``. See :doc:`theory/estimands`.
- Estimators ``permutation`` (random orderings with their reverses) and ``lime`` (the
  kernel-weighted ridge surrogate), and the value function ``label_margin`` (a target
  label against the other labels of a closed answer).
- ``explanation.stderr`` reports a standard error per value for ``mc`` and ``exact``;
  ``budget.stop`` ends ``mc`` or ``permutation`` sampling on interval width or a stable
  top set; ``mllm-shap plan`` turns a target error into a budget
  (:doc:`guides/choosing_an_estimator`).
- The ``replay`` backend answers coalitions from run archives, so any estimator, budget
  or seed runs without the model (:doc:`guides/backends`).
- ``PerfSummary`` and the ``perf`` payload carry ``forward_sequences``,
  ``prompt_tokens``, ``generated_tokens`` and ``device_seconds`` for the ``mock`` and
  ``transformers`` backends. The ``transformers`` option ``batch_size`` scores teacher-forced
  sequences and generates greedy answers in padded batches.
- :func:`~mllm_shap.removal_metrics` adds insertion curves, comprehensiveness,
  sufficiency, a normalised AOPC, win rates against random sets and flip sizes, and
  warns when an evaluation reuses the explanation's value function and filler.
- The ``infill`` absence policy (extra ``infill``) fills absent words with a masked
  language model, and :func:`~mllm_shap.explain_interactions` returns pairwise
  ``k-SII`` values through ``shapiq`` (extra ``interactions``).

.. _release-0-8-0:

0.8.0 (2026-10-19)
------------------

Added
~~~~~

- Teacher-forced value functions ``tf_logprob`` (mean or summed log probability of the
  full-input answer under each coalition prompt), ``tf_jsd`` (Jensen-Shannon shift of
  the next-token distributions) and ``contrastive`` (log-odds of a target against a
  foil). They need
  :class:`~mllm_shap.protocols.backend.SupportsTeacherForcing` (``transformers``
  with text prompts, ``mock``) and generate no coalition answers.
- ``bertscore``, ``nli_logodds``, ``semascore`` (transcripts), ``speech_bertscore``,
  the ``transcribed`` adapter and the ``judge_grade`` reference; extras
  ``mllm-shap[semantic]`` and ``mllm-shap[audio-semantic]``; see
  :doc:`guides/value_functions`.
- :meth:`~mllm_shap.ExplainRunner.rescore` scores an archive with a teacher-forced
  value function from forward passes only, without generating.
- Every value function declares a :class:`~mllm_shap.protocols.value.ValueInfo`
  (range, direction, capabilities, extra model, cost); :doc:`theory/value_functions`
  lists them. The manifest records ``value_info`` and ``decoding``.

Changed
~~~~~~~

- ``embedding_cosine`` embeds the answers with a sentence encoder
  (``all-MiniLM-L6-v2``) by default. ``plugin_options.embedding_cosine.encoder:
  model_states`` restores the pooled states of the explained model, and a backend
  without model states (mock, LM Studio, API) is refused unless
  ``allow_hash_embeddings`` is set.
- ``logprob`` is renamed ``self_logprob``: it measures confidence in the coalition's
  own answer. The old name warns and stays for one minor version; use ``tf_logprob``
  for fidelity to the full-input answer.
- ``dedup.enabled: auto`` is on at any temperature, so a coalition is generated once
  per run and Shapley efficiency holds under sampled decoding.
- Archive and manifest schema version 5 (teacher-forced scores, audio path,
  ``value_info``, ``decoding``): re-run ``explain`` to rebuild older archives.

Removed
~~~~~~~

- ``embedding_euclidean``: it depends on vector scale and answer length and no paper
  supports it. A config naming it fails with a pointer to ``embedding_cosine``.

.. _release-0-7-1:

0.7.1 (2026-10-18)
------------------

Version 0.7.0 was tagged on a commit that still read 0.6.0 and was never published; 0.7.1 carries its changes.

Added
~~~~~

- The ``leverage`` (Shapley), ``kernel_banzhaf`` (Banzhaf) and ``proxy`` (both,
  extra ``mllm-shap[proxy]``) estimators fit a regression to the archived masks and
  payoffs; see :doc:`theory/regression_estimators`.
- ``budget.per_player`` sets the budget to :math:`\lceil \alpha n \rceil` coalitions.
- ``explanation.efficiency: additive`` shifts Shapley values so they sum to
  ``grand_value - base_value``.
- The ``sentences`` partition and :meth:`~mllm_shap.ExplainRunner.explain_hierarchical`
  attribute paragraphs first and the sentences of the top ones second.

Changed
~~~~~~~

- Attributions of ``mc``, ``complementary`` and ``neyman_cc`` at partial budgets differ
  from earlier versions and are not comparable with them. ``mc`` evaluates the small
  strata first, draws coalition sizes uniformly and updates every player from every
  sample (Stratified SVARM aggregation).
- ``complementary`` adds block pairs so every player meets every size once, and warns
  about the sizes that stay empty. ``neyman_cc`` ends phase one between passes over
  the players.

Fixed
~~~~~

- ``neyman_cc`` divided the size-:math:`k` variance by :math:`k + 1` instead of
  :math:`k`, and counted the middle column twice for an even player count.
- :class:`~mllm_shap.alignment.Wav2Vec2Ctc` no longer prints the Transformers load report for the
  training-only ``masked_spec_embed`` weight; any other missing weight is logged as a warning.

.. _release-0-6-0:

0.6.0 (2026-10-12)
------------------

Added
~~~~~

- The ``loo`` estimator gives leave-one-out values
  :math:`v(N) - v(N \setminus \{i\})` from :math:`n + 2` generations, the
  baseline any attribution method should beat.
- The ``reference_wer`` value function scores ``1 - min(1, WER)`` against a
  reference such as a transcript, or against the full answer.
- :func:`~mllm_shap.deletion_curve` removes the top-``k`` players at once for each
  ``k`` and rescores, to test faithfulness with a second value function.
- :meth:`~mllm_shap.PluginRegistry.copy` returns an independent copy of a registry.

.. _release-0-5-0:

0.5.0 (2026-10-12)
------------------

Added
~~~~~

- Snapshot JSON carries audio: a message may give a ``"content"`` list of text and
  audio parts (``"path"`` relative to the snapshot file, or base64 ``"data"``), so
  ``mllm-shap explain`` runs on recordings (:doc:`guides/cli`).
- ``sgpa_segments`` option ``transcript: align_only`` uses the transcript only to
  build the players and sends every coalition's audio alone, so the values
  reflect what the model hears, not what it reads.

.. _release-0-4-1:

0.4.1 (2026-10-11)
------------------

Added
~~~~~

- The ``transformers`` backend hears audio: a checkpoint ``AutoModelForCausalLM``
  does not know (or any ``backend.options.model_class``) loads with its processor
  and takes audio parts, for example Granite Speech (:doc:`guides/audio_backends`).
  ``backend.options.attn_implementation`` is passed to ``from_pretrained``.
- The ``api`` backend sends audio parts as OpenAI ``input_audio`` parts
  (base64 WAV) instead of refusing them.
- The ``lmstudio`` option ``audio: transcript`` sends the text parts of a message
  with audio; by default audio is still refused, since the LM Studio SDK takes none.

Changed
~~~~~~~

- The ``transformers`` extra adds ``torchaudio`` (Granite Speech's feature
  extractor needs it), and the backend reads the model config before loading.

.. _release-0-4-0:

0.4.0 (2026-10-11)
------------------

Added
~~~~~

- The ``mock_audio`` backend (:class:`~mllm_shap.backends.mock.audio.MockAudioBackend`)
  echoes message words and answers one token per voiced run of each audio part,
  so audio players get attributions in tests and demos without a model. It reads
  16-bit WAV without the ``audio`` extra.

.. _release-0-3-1:

0.3.1 (2026-10-11)
------------------

Fixed
~~~~~

- The ``api`` backend gives an empty reply the logprobs ``()`` instead of ``None``
  (LM Studio sends ``logprobs: null`` for it), so ``reanalyze`` accepts archives of
  runs that contain empty generations.

.. _release-0-3-0:

0.3.0 (2026-10-11)
------------------

Added
~~~~~

- ``players: tokens`` takes the plugin option ``roles`` (like ``messages``): only
  the words of the listed roles become players, other messages stay present.
- :func:`~mllm_shap.viz.plot_conversation` and
  :func:`~mllm_shap.viz.render_conversation_html` draw a conversation message by
  message under role and speaker headers, with token or message players shaded in
  place and text that is no player in grey. Messages with audio players get a
  waveform strip shaded on the same colour scale.
- The ``sgpa_segments`` option ``text_roles`` also makes the words of typed
  messages of those roles players, so typed and spoken words share one run.

Changed
~~~~~~~

- The project is renamed to ``mllm-shap``: install ``mllm-shap`` from PyPI,
  import ``mllm_shap``, and find the repository at ``Pawlo77/MLLM-SHAP``.
  Environment variables start with ``MLLM_SHAP_``, entry-point groups with
  ``mllm_shap.``, and the base error is ``MllmShapError``. The old
  ``nlp-shap`` package is archived.
- :func:`~mllm_shap.viz.plot_audio_segments` with ``values`` lightens every second
  segment and keeps fills translucent, so neighbouring words stay distinct (equal
  values no longer merge into one block) and the waveform shows through.

.. _release-0-2-1:

0.2.1 (2026-10-10)
------------------

Added
~~~~~

- ``explanation.players: sgpa_segments`` (:class:`~mllm_shap.SgpaSegmentPartitioner`)
  makes each spoken word of an audio message's transcript a player. Its
  :class:`~mllm_shap.PlayerSpan` carries the new ``samples`` range, and
  ``delete`` cuts absent audio while ``pad`` and ``neutral`` silence it.
  See :doc:`guides/alignment`.
- ``Message.with_audio`` replaced a message's first audio part (now ``with_media``);
  :class:`~mllm_shap.alignment.AudioSegment` records ``token_index`` and the rough
  CTC edges ``ctc_start_time`` and ``ctc_end_time``.
- :func:`~mllm_shap.viz.plot_audio_segments` draws aligned segments over the
  waveform, the shift of each boundary from its CTC edge and the RMS energy;
  ``values`` colours segments by attribution.

.. _release-0-2-0:

0.2.0 (2026-10-10)
------------------

Added
~~~~~

- :mod:`mllm_shap.alignment` (``audio`` extra): :class:`~mllm_shap.alignment.SpectrogramGuidedAligner`
  aligns a transcript to its speech in an :class:`~mllm_shap.AudioPart` and returns one
  :class:`~mllm_shap.alignment.AudioSegment` per token. Each boundary moves to a quiet
  point between words. :class:`~mllm_shap.alignment.Wav2Vec2Ctc` runs a Hugging Face
  Wav2Vec2 model (``transformers`` extra); any :class:`~mllm_shap.alignment.CtcModel`
  can replace it. See :doc:`guides/alignment`.

.. _release-0-1-19:

0.1.19 (2026-10-09)
-------------------

Fixed
~~~~~

- The transformers backend warns once when ``explanation.kv_cache`` runs with
  ``float16`` or ``bfloat16`` weights: cached prefixes round differently from one
  forward pass, so greedy outputs can differ from the cache off. The backends guide
  no longer promises equality; ``backend.options.dtype: float32`` is identical.
- The LM Studio backend accepts a model key that LM Studio lists once per
  downloaded quantisation; earlier versions refused it as ambiguous.

.. _release-0-1-18:

0.1.18 (2026-10-09)
-------------------

Fixed
~~~~~

- Without model embeddings (mock, LM Studio and API backends),
  ``embedding_mode: contextual`` now hashes the generated text alone, so
  ``explain`` and ``reanalyze`` agree and ``reanalyze --strict`` accepts the
  archive (``embedding_source: hash``). The values of such runs change.
- The ``token_text`` and ``token_bar`` renderers no longer log matplotlib's
  ``Failed to find font weight semibold`` warning.
- Renderer labels no longer overlap: ``token_text`` wraps long text onto new
  lines, and ``token_bar`` puts value labels beyond the bar ends and the sign
  legend outside the axes.
- Complementary and Neyman samplers now evaluate all ``n`` singleton pairs
  ``({i}, N - {i})`` after the grand and empty pair. On an additive 8-player game
  at ``budget.fraction: 0.5`` the attribution sum was on average 1.7 above
  ``grand_value - base_value``; it is now within 0.03.
- Neyman phase one walks its grid size by size, round-robin over players, so a
  short budget leaves the same sizes empty for every player; its small-budget
  error now matches complementary sampling (:doc:`theory/approximation`).
- Complementary and Neyman budgets never drop below ``2n + 2`` masks (``2 ** n``
  when smaller), so all singleton pairs fit. With the earlier ``2n`` floor, the
  game ``v(S) = |S|`` with three players gave ``[1, 1, 1.333]`` instead of
  ``[1, 1, 1]``.

- Monte Carlo and other partial-sample estimates log a ``WARNING`` naming the
  players with no observed marginal (their value is 0), typically at small
  budgets where only the grand and empty coalitions were sampled.
- The transformers backend reuses cached prompt-prefix KV state (every prompt
  token but the last). A miss computes the prefix once and stores it. A hit
  copies the longest cached prefix, crops it to the shared tokens and extends it.
  No prompt token is processed twice; earlier versions ran one forward pass per
  prefix length.
- ``kv_cache.max_entries`` (default 8) bounds the prefix states, and model calls
  (tokenization included) are serialized. ``metrics.kv_cache_reused_tokens``
  reports the prompt tokens served from the cache next to
  ``metrics.kv_cache_hits``. Both count the current run only, also when
  ``ExplainRunner(backend=...)`` reuses the backend. In ``float32`` greedy outputs
  are identical with the cache on and off.
- The transformers backend runs on Apple MPS when available. The new
  ``backend.options.dtype`` (``auto``, ``float32``, ``float16``, ``bfloat16``)
  defaults to ``auto``: bfloat16 on CUDA and MPS when supported, float16 on other
  accelerators and float32 on CPU. Earlier versions loaded float16 on every
  accelerator, which overflows to NaN on many bfloat16-trained models.
- ``backend.options.revision`` pins the Hub revision of the model and tokenizer.
- The transformers backend computes static and contextual embeddings only when
  the value function needs them (see
  :class:`~mllm_shap.protocols.value.RequiresEmbeddings`), and ``explain`` then
  scores the model's embeddings. Earlier versions ran two extra forward passes
  per coalition and discarded the result.
- :meth:`~mllm_shap.ExplainRunner.reanalyze` still scores hash embeddings of the
  archived text, because archives store text only. Embedding-based values of a
  transformers run therefore differ
  between ``explain`` and ``reanalyze``.
- The manifest records which embeddings the run scored: ``embedding_source``
  (``none``, ``hash`` or ``backend``) and ``embedding_model``. Reanalyzing a
  ``backend`` run with an embedding value function logs a ``WARNING``;
  ``ExplainRunner.reanalyze(..., strict=True)`` (``mllm-shap reanalyze --strict``)
  raises :exc:`~mllm_shap.errors.ReanalyzeMismatchError` instead.
- The HTTP API backend retries status 408, 429, 500, 502, 503 and 504 and
  transport errors up to ``backend.max_retries`` times. The backoff is
  exponential and honours ``Retry-After`` up to ``backend.timeout_s``. Non-JSON
  responses raise :exc:`~mllm_shap.errors.BackendUnavailableError`, and at most
  1024 responses are cached.
- The HTTP API backend sends ``MLLM_SHAP_API_KEY`` as the bearer key to any host.
  It sends ``OPENAI_API_KEY`` only when that is unset and ``backend.api_host`` is
  ``api.openai.com``; earlier versions sent it to every host, local servers
  included.
- The LM Studio backend retries only connection failures and re-raises
  ``ValueError`` and ``TypeError`` at once. It matches downloaded models exactly
  first, then by the prefix of the last path segment, then by substring; an
  ambiguous id raises with the list of candidates.
- With ``auto_download``, the LM Studio backend refuses
  (:exc:`~mllm_shap.errors.BackendUnavailableError`, listing the hits) when no
  repository hit is flagged exact or matches the name. Earlier versions
  downloaded the first hit.
- :meth:`~mllm_shap.ExplainRunner.explain_sync` called inside a running event
  loop raises a ``RuntimeError`` that points to ``await runner.explain(...)``.
  With an injected backend, repeated ``explain_sync`` calls run on one event loop
  owned by the runner, so loop-bound clients and locks keep working.
- :meth:`~mllm_shap.ExplainRunner.reanalyze` refuses with
  :exc:`~mllm_shap.errors.ArchiveIncompleteError` the archive of a run that failed
  part-way, even before its first coalition. It also refuses archives without
  the grand or empty coalition, full-budget archives (``budget.fraction: 1.0``)
  missing rows, and archives not written by :class:`~mllm_shap.ExplainRunner`.
- Re-running explain replaces the archive of a run that did not finish without
  needing ``on_exists: overwrite``.
- :meth:`~mllm_shap.runtime.archive.RunArchive.load` opens the database read-only
  and writes nothing, so archives on read-only storage can be reanalyzed. It
  raises :exc:`~mllm_shap.errors.ArchiveNotFoundError` (a ``FileNotFoundError``)
  when ``manifest.json`` or ``archive.sqlite`` is missing, instead of creating an
  empty database.
- :meth:`~mllm_shap.runtime.archive.RunArchive.load` raises
  :exc:`~mllm_shap.errors.ArchiveCorruptError` when either file cannot be read or
  the manifest's fields are invalid, so the command line exits with 2 on a
  damaged archive.
- Monte Carlo sampling counts the grand and empty coalitions toward the budget;
  earlier versions could exceed it by two calls.
- Progress callbacks report one growing plan and a monotonic finished count
  across the two Neyman phases.
- Partial-sample marginal aggregation renormalizes over observed strata with the
  semivalue's stratum probabilities, for any estimand.
- ``explanation.neyman`` and ``explanation.embedding_mode`` now reach the
  Neyman estimator and the embedding value functions; earlier versions ignored
  them. ``neyman.initial_fraction`` must lie in ``(0, 1]`` and
  ``neyman.initial_num_samples`` be at least 1.
- ``run_id`` hashes the model id of an injected backend, not the one in
  ``backend.model_id``.

Changed
~~~~~~~

- The ``api`` backend requires ``backend.api_host``; the ``OPENAI_BASE_URL``
  environment fallback and the ``http://127.0.0.1:1234/v1`` default are gone, so
  a configuration without a host fails at load time with :class:`~mllm_shap.ConfigError`
  instead of silently targeting a local server.
- The coalition scheduler runs jobs in an :class:`asyncio.TaskGroup`. The first
  failing job still cancels the others and its exception is raised unwrapped,
  not as an ``ExceptionGroup``, also when it sits next to a nested group of
  cancellations.
- ``estimator: complementary`` and ``neyman_cc`` with ``estimand: banzhaf`` are
  refused with :exc:`~mllm_shap.errors.ConfigError` when the config is validated
  instead of failing after every coalition was generated.
- The ``context_id`` argument of
  :func:`~mllm_shap.value.generation_records.generation_record_from_text` is
  ignored and raises a ``DeprecationWarning``; it will be removed in 0.2.0.
  Custom backends call ``generation_record_from_text(text)``.

- Plugin factories receive a :class:`~mllm_shap.plugins.PluginContext` (the run's
  config, the plugin's options and the registry), and every built-in plugin
  class takes it as its first constructor argument.
  :meth:`~mllm_shap.plugins.PluginRegistry.resolve` takes the context as its
  third argument. Third-party plugins must accept ``context``.
- LM Studio settings ``hub_search``, ``quantization``, ``auto_download`` and
  ``serialize_generate`` moved from ``backend`` to ``backend.options`` and are
  validated by the LM Studio backend; unknown keys raise
  :exc:`~mllm_shap.errors.ConfigError`.
- Backends take a :class:`~mllm_shap.plugins.PluginContext` instead of a
  ``BackendConfig``, and ``generate(snapshot, generation)`` receives the whole
  :class:`~mllm_shap.domain.config.GenerationConfig`.
- :class:`~mllm_shap.domain.conversation.Message` holds ``content`` parts
  (:class:`~mllm_shap.domain.conversation.TextPart`,
  :class:`~mllm_shap.domain.conversation.AudioPart`); ``Message(role=...,
  text=...)`` still works and ``Message.text`` joins the text parts. Snapshot ids
  of text-only conversations are unchanged; audio is detected by part type, no
  longer by an ``audio:`` text prefix.
- Partitioners return a :class:`~mllm_shap.domain.players.PlayerSet` with one
  :class:`~mllm_shap.domain.players.PlayerSpan` per player. Absence policies and
  labels read the spans instead of re-tokenising, so custom partitioners work in
  :class:`~mllm_shap.ExplainRunner`, and text outside every span is kept. Rendered
  messages keep their original whitespace instead of collapsing it to single
  spaces.
- ``GenerationConfig``, ``DedupConfig`` and ``KvCacheConfig`` live in
  :mod:`mllm_shap.domain.config` (still importable from
  ``mllm_shap.pipeline.config``); the runtime no longer imports the pipeline.
- ``import mllm_shap`` no longer reads ``[tool.logging]`` from the nearest
  ``pyproject.toml``. Set ``MLLM_SHAP_LOGGING_CONFIG`` or call
  :func:`mllm_shap.configure_logging`.
- The orchestrator logs run start, base generation, scheduled coalitions and
  run duration at ``INFO``.
- ``kv_cache.enabled`` defaults to ``false``; new ``kv_cache.max_entries``.
- New ``backend.timeout_s`` (default 120) and ``backend.max_retries`` (default
  3); the HTTP client caps connections at ``explanation.max_inflight``.
- Run archives store generation text in the SQLite row (no ``blobs/``
  directory), use WAL journaling and carry ``user_version`` 3 and manifest
  schema version 3. Archives written by 0.1.17 raise
  :exc:`~mllm_shap.errors.ManifestVersionError`; re-run explain to rebuild them.
- Coalition jobs are rendered lazily while the scheduler consumes them.
- :func:`~mllm_shap.explain_config_from_yaml` raises
  :exc:`~mllm_shap.errors.ConfigError` (not pydantic's ``ValidationError``) for
  settings that contradict each other, and for an empty document or a YAML root
  that is not a mapping (earlier a ``TypeError``).
- The ``transformers`` extra requires ``transformers>=4.56``; the build backend
  is ``uv_build`` 0.12.

Added
~~~~~

- ``Message(speaker=...)`` names who wrote a message when people share a role.
  It is part of the snapshot id and of snapshot JSON (``"speaker"``), backends
  send ``"<speaker>: <text>"``, and labels and ``to_dict`` report it.
- ``explanation.players: messages`` (:class:`~mllm_shap.masking.MessagePartitioner`)
  makes each message one player labelled ``"<role>[/<speaker>] <n>: <text>"``;
  plugin option ``roles`` keeps other roles always present.
- ``value_fn: logprob`` scores the mean log probability of each coalition's own
  generated tokens. The transformers and ``api`` backends return logprobs
  (:class:`~mllm_shap.protocols.backend.SupportsLogprobs`); other backends raise
  :exc:`~mllm_shap.errors.ConfigError`. Archives store them (``user_version`` and
  manifest schema 4), so older archives need a new ``explain``.
- ``mllm-shap`` command line (:doc:`guides/cli`): ``explain`` (JSON result,
  optional PNG chart), ``reanalyze`` (``--strict`` refuses runs scored with
  backend embeddings), ``plugins`` and ``config --example`` / ``--check``.
- The command line uses ``argparse`` only. It exits with 2 for invalid input
  (arguments, ``--log-level``, configuration, snapshot, unreadable input files or
  archives) and with 3 when the backend is unavailable or the connection fails.
  Any other exception propagates with its traceback.
- :meth:`mllm_shap.ConversationSnapshot.from_json` and
  :meth:`mllm_shap.ConversationSnapshot.to_json` read and write snapshots as
  ``{"turns": [{"messages": [{"role": ..., "text": ...}]}]}``, with an optional
  ``"snapshot_id"`` when the id is not the content-derived one, so the id (and
  the ``run_id``) survives a round trip. Messages with several content parts are
  refused, like audio.
- :meth:`mllm_shap.ExplainRunOutput.to_dict` returns a JSON-compatible result
  with a stable key order, including one label per player (text and character
  span); :attr:`ExplainRunOutput.player_set
  <mllm_shap.ExplainRunOutput.player_set>` holds the explained players as a
  :class:`~mllm_shap.PlayerSet`.
- :func:`~mllm_shap.configure_logging` accepts ``level=`` and ``json=True`` to log
  the pipeline's stage events to stderr without a TOML file. Events are plain
  lines or one JSON object per line, and the package logger then stops
  propagating to the root logger. ``json=True`` with a ``config_path`` raises
  ``ValueError``.
  ``config/logging.example.toml`` is a starting point for
  ``MLLM_SHAP_LOGGING_CONFIG``.
- ``explanation.budget.evaluations`` sets an absolute budget instead of
  ``budget.fraction``: that many coalition evaluations in total, the empty and
  grand coalitions included, at any number of players.
- Each estimator applies its floor to ``budget.evaluations`` and the ceiling
  ``2 ** n``: 2 for ``mc``, ``2n + 2`` for ``complementary`` and ``neyman_cc``
  (which also round an odd count down to whole pairs). ``exact`` accepts only
  ``fraction: 1.0``, and setting both keys raises
  :exc:`~mllm_shap.errors.ConfigError`.
- ``max_players`` refuses ``budget.evaluations`` above ``2 ** max_players``.
  Configurations without ``evaluations`` serialise as before, so their run ids do
  not change.

- ``explanation.plugin_options``: per-plugin options keyed by
  ``<group>/<name>`` (for example ``absence_policies/pad: {placeholder:
  "<unk>"}``) or by the bare plugin name when only one plugin of the run has it.
  Built-in plugins declare their options in a
  :class:`~mllm_shap.protocols.plugin.PluginOptions` model; unknown keys, wrong
  types and keys that name no plugin of the run raise
  :exc:`~mllm_shap.errors.ConfigError` before the run starts, naming the group,
  plugin and key.
- Error hierarchy rooted at :exc:`~mllm_shap.errors.MllmShapError`:
  :exc:`~mllm_shap.errors.PluginNotFoundError`,
  :exc:`~mllm_shap.errors.PluginConflictError`,
  :exc:`~mllm_shap.errors.PluginLoadError`, :exc:`~mllm_shap.errors.ConfigError`,
  :exc:`~mllm_shap.errors.ArchiveNotFoundError` and
  :exc:`~mllm_shap.errors.ArchiveCorruptError` join the existing errors.
- Config cross-validation: ``estimator: exact`` requires ``budget.fraction: 1.0``
  and ``neyman_cc`` rejects ``include_minimal_masks: true``.
- Capability protocols :class:`~mllm_shap.protocols.SupportsKvCache`,
  :class:`~mllm_shap.protocols.SupportsAclose`,
  :class:`~mllm_shap.protocols.FittableValueFunction` and
  :class:`~mllm_shap.protocols.value.RequiresEmbeddings`; any value function with
  ``fit`` is fitted on the run corpus, not only TF-IDF.
  ``GenerationConfig.compute_embeddings`` asks a backend for model embeddings.
- :func:`~mllm_shap.plugins.default_registry` registers all eight plugin groups
  (estimands and renderers included) and loads third-party entry points;
  registering a name twice raises :exc:`~mllm_shap.errors.PluginConflictError`
  unless ``replace=True``. :attr:`~mllm_shap.ExplainRunner.registry` can be passed
  to :func:`~mllm_shap.render_attribution` to reuse custom renderers.
- Top-level exports for every built-in plugin class, the absence policies,
  :class:`~mllm_shap.TokenPartitioner`, all errors, the observability and
  progress protocols and ``display_attribution_html``.
- ``ExplainRunner(backend=...)`` reuses one backend across ``explain`` calls;
  :meth:`~mllm_shap.ExplainRunner.close`, :meth:`~mllm_shap.ExplainRunner.aclose`
  and ``with`` / ``async with`` blocks close it.
- New ``explanation.max_players`` (default 24): a run whose budget plans more
  than ``2 ** max_players`` coalitions (``budget.fraction * 2 ** n`` for ``n``
  players, whatever the estimator) raises :exc:`~mllm_shap.errors.ConfigError`.

Removed
~~~~~~~

- ``generation.precompute_base`` (the base generation always runs; remove the key
  from YAML configs), ``CoalitionJob.utility``, ``CoalitionRecord.utility``,
  ``SystemRolesSetup``, ``CooperativeGame.empty_value`` and
  ``masking.prefix_tree.PrefixTreeStub``.

Documentation
~~~~~~~~~~~~~

- New "How a run works" page (stages, scheduler counters, archives,
  ``reanalyze``, progress and telemetry, ``explain`` vs ``explain_sync``),
  "Choosing an estimator", and "Coming from MLLM-Shap-legacy" guides; citing and
  contributing pages.
- Configuration reference and the public-exports table are generated from the
  installed package; every runnable guide snippet is executed on each docs
  build from the page source.
- Theory pages state the efficiency convention
  ``sum(values) = grand_value - base_value`` (exact on the full coalition table
  only), the stratified partial-sample estimand, and corrected DOIs
  (Štrumbelj & Kononenko 2014, Young 1985).
- ``make docs`` builds with ``-W --keep-going -n``; ``make -C docs linkcheck``
  checks external links.

Tooling
~~~~~~~

- Upgrades and releases: ``make upgrade-check`` and ``make upgrade``
  (``scripts/upgrade.py``) list and apply new package versions, prek hook revisions,
  workflow action pins, the uv version and Obsidian plugins, except the pins in
  ``publish.yaml``. ``scripts/pr_policy.py --bump`` derives the next version from the
  commits since the last tag.
- Benchmarks use ``pytest-benchmark``: ``make bench`` writes a JSON report and
  ``make bench-regression`` fails when a median is more than 25% slower than the
  committed ``tests/benchmarks/baseline.json``. New benchmarks cover exact,
  stratified and complementary aggregation, the scheduler, TF-IDF scoring and an
  end-to-end mock run.
- ``make mutate`` runs ``mutmut`` on the estimation package.
- Tests that build a wheel or reach the network are marked ``slow`` and run in
  ``make tests-all`` only.
- Practical tests: ``make practical FEATURE=<id|glob|all>`` runs about 30
  scenarios (marker ``practical``) on ``Qwen/Qwen2.5-1.5B-Instruct`` and
  ``SmolLM2-360M-Instruct`` on a GPU, with rubric checks and a logit judge;
  ``make check`` excludes them.
- Deep practical tier: ``make practical TIER=deep`` runs nine ``deep.*``
  scenarios on ``Qwen/Qwen2.5-3B-Instruct`` under an 8 GB VRAM cap. They cover error
  versus budget against a 10-player exact reference, estimator stability, Banzhaf, a
  counterfactual pair per value function, a 10-turn three-speaker thread, the KV
  cache, archive reanalysis and CLI parity.

.. _release-0-1-17:

0.1.17 (2026-10-07)
-------------------

Fixed
~~~~~

- Exact, Monte Carlo, complementary and Neyman attributions now satisfy
  efficiency on the full coalition table (``budget.fraction: 1.0``); approximate
  budgets converge to it as coverage grows. Earlier versions omitted the grand coalition (exact, Monte Carlo)
  and the :math:`(N, \emptyset)` pair (complementary, Neyman), which
  under-reported every player by its :math:`S = N\setminus\{i\}` marginal.
  Re-run explanations produced by 0.1.x.
- Coalition payoffs stay aligned with their masks when ``kv_cache.enabled``
  reorders jobs for prefix reuse; earlier versions could score a coalition with
  another coalition's generation.
- Monte Carlo partial samples use a stratified mean of observed marginals
  instead of an un-normalised weighted sum.
- Complementary and Neyman aggregation pair masks by complement, independent of
  evaluation order.
- Neyman phase one no longer stalls on cells that cannot be filled, and phase two
  now runs inside :class:`~mllm_shap.ExplainRunner` and spends the remaining
  budget. The allocation uses the complement column :math:`n - j`.
- :class:`~mllm_shap.runtime.scheduler.InferenceScheduler` surfaces the first
  coalition failure and cancels the remaining jobs.

Changed
~~~~~~~

- ``run_id`` includes a digest of the configuration and model id. Re-running into
  an existing archive raises :exc:`~mllm_shap.errors.ArchiveExistsError` unless
  ``explanation.archive.on_exists`` is ``overwrite``.
- Manifest schema version 2 records the estimator, value function, normalizer,
  absence policy, partition, backend, model, player ids and the full config.
  Archives also carry SQLite ``user_version`` 2; older archives raise
  :exc:`~mllm_shap.errors.ManifestVersionError` on load.
- :meth:`~mllm_shap.ExplainRunner.reanalyze` re-aggregates with the archived
  estimator, refuses a mismatched estimator, absence policy or partition with
  :exc:`~mllm_shap.errors.ReanalyzeMismatchError`, and reproduces ``explain``
  values for the same value function.
- Value functions score records built from the generated text in both
  ``explain`` and ``reanalyze``
  (:func:`~mllm_shap.value.generation_records.generation_record_from_text`).
- :meth:`~mllm_shap.masking.codec.MaskCodec.hash_mask` is stable across processes.
- Complementary and Neyman estimators raise ``ValueError`` for the ``banzhaf``
  estimand; earlier versions returned complementary Shapley values under a
  Banzhaf label.

Added
~~~~~

- :attr:`~mllm_shap.pipeline.result.ExplainResult.base_value` and
  :attr:`~mllm_shap.pipeline.result.ExplainResult.grand_value`.
- :class:`~mllm_shap.protocols.estimator.TwoPhaseEstimator` protocol; every
  estimator exposes ``estimate_attributions(masks, payoffs, aggregator)``.

Removed
~~~~~~~

- ``InferenceScheduler.run_stream`` (use
  :meth:`~mllm_shap.runtime.scheduler.InferenceScheduler.run_iter`) and the
  ``mllm_shap.backends.mock.generation`` module.

.. _release-earlier:

Earlier releases
----------------

- **0.1.16** (2026-07-19): coalition progress callbacks on the scheduler and
  runner; ``BackendConfig.serialize_generate`` for LM Studio; ``DeletePolicy``
  renders the empty coalition; a Neyman infinite loop at small player counts is
  fixed.
- **0.1.15** (2026-07-15): runtime micro-benchmarks and the ``make bench`` and
  ``make bench-regression`` targets.
- **0.1.14** (2026-07-15): :doc:`guides/extending` guide; renderers load lazily,
  so ``import mllm_shap`` works without ``[viz]``.
- **0.1.13** (2026-07-15): :mod:`mllm_shap.viz` with the ``token_text`` and
  ``token_bar`` renderers and the ``[viz]`` extra (on PyPI; no ``v0.1.13`` git
  tag).
- **0.1.12** (2026-07-15): :class:`~mllm_shap.backends.api.ApiBackend` for
  OpenAI-compatible HTTP APIs and the ``[api]`` extra.
- **0.1.11** (2026-07-15):
  :class:`~mllm_shap.backends.transformers.text.TransformersTextBackend`, prefix
  KV caching and the ``[transformers]`` extra.
- **0.1.10** (2026-07-15): :class:`~mllm_shap.backends.lmstudio.LmStudioBackend`
  and the ``[lmstudio]`` extra.
- **0.1.9** (2026-07-15): :meth:`~mllm_shap.pipeline.runner.ExplainRunner.reanalyze`,
  stage telemetry and :class:`~mllm_shap.runtime.metrics.PerfSummary`.
- **0.1.8** (2026-07-14): :class:`~mllm_shap.pipeline.runner.ExplainRunner`, the
  orchestrator and the ``mock`` backend.
- **0.1.7** (2026-07-14): TF-IDF, embedding and logprob value functions,
  presentation normalizers and :class:`~mllm_shap.GenerationRecord`.
- **0.1.6** (2026-07-14): the ``mc``, ``complementary`` and ``neyman_cc``
  estimators.
- **0.1.5** (2026-07-13): :class:`~mllm_shap.estimation.exact.ExactEstimator`
  and :meth:`~mllm_shap.runtime.scheduler.InferenceScheduler.run_iter`.

.. _release-0-1-4:

0.1.4 (2026-07-13)
------------------

Added
~~~~~

- :class:`~mllm_shap.runtime.archive.RunArchive` with SQLite index, blob storage,
  and lazy :meth:`~mllm_shap.runtime.archive.RunArchive.history_lazy` iteration.
- :class:`~mllm_shap.runtime.archive.CoalitionRecord` rows with mask bytes,
  utility, timing, and cache-hit metadata.
- :class:`~mllm_shap.runtime.dedup.CoalitionDedupRegistry` and
  :func:`~mllm_shap.runtime.dedup.build_coalition_key` SHA256 coalition keys.
- :class:`~mllm_shap.runtime.store.HotResultStore` LRU cache for recent generations.
- :class:`~mllm_shap.runtime.scheduler.InferenceScheduler` with bounded
  ``max_inflight`` concurrency and :class:`~mllm_shap.runtime.scheduler.SchedulerMetrics`.

Documentation
~~~~~~~~~~~~~

- Theory and usage guides for the runtime archive, dedup, and scheduler.
- API reference page for :mod:`mllm_shap.runtime`.
- Example notebook ``examples/runtime_core.ipynb``.

.. _release-0-1-3:

0.1.3 (2026-07-12)
------------------

Added
~~~~~

- Masking codec: :class:`~mllm_shap.masking.codec.PackedMask`,
  :class:`~mllm_shap.masking.codec.MaskCodec` with legacy-compatible packed hashing.
- :class:`~mllm_shap.masking.space.MaskSpace` for projecting feature splits to full masks.
- View-based :class:`~mllm_shap.masking.builder.MaskedSnapshot` and
  :class:`~mllm_shap.masking.builder.MaskBuilder` with structural sharing.
- Absence policies: :class:`~mllm_shap.masking.policies.DeletePolicy`,
  :class:`~mllm_shap.masking.policies.PadPolicy`,
  :class:`~mllm_shap.masking.policies.NeutralPolicy`.
- :class:`~mllm_shap.masking.partitions.TokenPartitioner` and built-in plugin
  registration for ``tokens``, ``delete``, ``pad``, and ``neutral``.
- ``numpy`` core dependency for mask packing.

Documentation
~~~~~~~~~~~~~

- Theory and usage guides for coalition masking and absence policies.
- API reference page for :mod:`mllm_shap.masking`.
- Example notebook ``examples/masking_views.ipynb``.

.. _release-0-1-2:

0.1.2 (2026-07-12)
------------------

Added
~~~~~

- Domain types: :class:`~mllm_shap.ConversationSnapshot`,
  :class:`~mllm_shap.Turn`, :class:`~mllm_shap.Message`,
  :class:`~mllm_shap.PlayerSet`, :class:`~mllm_shap.CoalitionMask`,
  :class:`~mllm_shap.CooperativeGame`, and conversation enums.
- Protocols for backends, estimators, value functions, partitions, absence
  policies, and embedding providers.
- :class:`~mllm_shap.PluginRegistry` with packaging entry-point discovery.
- :class:`~mllm_shap.ExplainConfig` (Pydantic v2) with YAML load/save helpers.
- Configuration guide and expanded API reference pages.

Documentation
~~~~~~~~~~~~~

- Sphinx theory pages for cooperative games and estimands (Shapley vs Banzhaf).
- Usage guide for estimand aggregators, results, and manifests.
- Expanded API reference for public modules.
- Example notebook ``examples/estimands_toy_game.ipynb``.
- Furo theme, getting-started page, embedded notebook rendering, and API module layout.

Tooling
~~~~~~~

- ``make notebooks`` target to execute example notebooks in place before commit.

.. _release-0-1-1:

0.1.1 (2026-07-12)
------------------

Added
~~~~~

- :class:`~mllm_shap.estimation.estimands.shapley.ShapleyAggregator` and
  :class:`~mllm_shap.estimation.estimands.banzhaf.BanzhafAggregator` for
  coalition-weighted attribution from masks and payoffs.
- :class:`~mllm_shap.domain.estimands.Estimand` enum and wire types for honest
  estimand labelling.
- :class:`~mllm_shap.pipeline.result.ExplainResult` with required
  ``estimand`` field.
- :class:`~mllm_shap.pipeline.manifest.RunManifest`,
  :class:`~mllm_shap.pipeline.manifest.RunManifestPayload`, and
  :func:`~mllm_shap.pipeline.manifest.parse_manifest` for run-archive metadata.
- :class:`~mllm_shap.protocols.estimand.EstimandAggregator` protocol.

.. _release-0-1-0:

0.1.0 (2026-07-12)
------------------

Added
~~~~~

- Initial PyPI package layout and ``mllm_shap`` import surface.
- Logging bootstrap from ``[tool.logging]`` in ``pyproject.toml`` via
  ``logging518``.
