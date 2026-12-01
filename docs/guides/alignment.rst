Audio alignment
===============

:class:`~mllm_shap.alignment.SpectrogramGuidedAligner` cuts speech into one
:class:`~mllm_shap.alignment.AudioSegment` per transcript token. An explanation masks
segments, so each cut goes to the quietest, steadiest point between two words. Below:
use, method, then audio players.

Install
-------

.. code-block:: bash

   pip install "mllm-shap[audio,transformers]"

``audio`` decodes (``soundfile``) and refines boundaries (``librosa``);
``transformers`` runs the default Wav2Vec2 model.

Align a transcript
------------------

.. code-block:: python

   from pathlib import Path

   from mllm_shap import AudioPart
   from mllm_shap.alignment import SpectrogramGuidedAligner, Wav2Vec2Ctc

   model = Wav2Vec2Ctc("facebook/wav2vec2-base-960h", revision="main", device="cpu")
   aligner = SpectrogramGuidedAligner(model)
   audio = AudioPart(Path("speech.wav"), sample_rate=16000)
   for segment in aligner.align("I had that curiosity beside me", audio):
       print(segment.token, round(segment.start_time, 2), round(segment.end_time, 2))

``align`` takes a string (split on whitespace) or a token list. A token with no
character the model can spell, such as a dash, gets no segment. ``attach_audio=True``
stores each segment's samples as WAV bytes in ``segment.audio``. Segments last at
least 50 ms; times are in seconds and sample indices use the audio's own rate.

How it works
------------

1. The CTC (connectionist temporal classification) model scores every frame.
2. A Viterbi pass aligns the transcript's characters to frames in order, with the
   model's word separator between tokens.
3. A token spans its first to last character. Within the gap between two tokens,
   each boundary moves to the minimum of ``energy_weight * rms + flux_weight * flux``
   (normalised RMS energy and spectral flux). The first and last edges search 80 ms
   around their rough position.
4. A boundary moves only to a quiet point (RMS at most half the window's mean);
   ``AudioSegment.boundary_refined`` says whether both edges moved.

.. figure:: /_static/notebook_figures/alignment_refinement.png
   :alt: Waveform of a 3.4 s sentence with nine word segments, dashed CTC edges,
         arrows to the refined boundaries, and the RMS energy below.

   Nine words of a recorded sentence. Dashed lines are the rough CTC edges,
   arrows show where refinement moved them, solid lines are the final
   boundaries; each lands in a dip of the RMS energy (bottom). Between
   "curiosity" and "beside" the speech never goes quiet, so that boundary stays.

With ``energy_weight=0, flux_weight=1`` cuts follow spectral change: a few move by 10
to 40 ms, and 1 of the 9 boundaries lands on a quiet point instead of 7.
:func:`~mllm_shap.viz.plot_audio_segments` (extra ``viz``) draws this figure;
``values`` colours the segments like the attribution renderers.

Audio players
-------------

``explanation.players: sgpa_segments`` (:class:`~mllm_shap.SgpaSegmentPartitioner`)
makes each spoken word a player. Only messages with an :class:`~mllm_shap.AudioPart`
and its transcript as text add players. Each :class:`~mllm_shap.PlayerSpan` covers the
word in the transcript and, in ``samples``, its audio, so policies mask both:
``delete`` cuts the samples, ``pad`` and ``neutral`` silence them.

.. code-block:: python

   from mllm_shap import ExplainConfig, Message, Role, TextPart

   spoken = Message(role=Role.USER, content=(TextPart("I had that curiosity"), audio))
   config = ExplainConfig.model_validate({
       "backend": {"kind": "mock", "model_id": "stub"},
       "explanation": {
           "players": "sgpa_segments",
           "plugin_options": {"sgpa_segments": {
               "model_id": "facebook/wav2vec2-base-960h", "revision": "main"}},
       },
   })

.. figure:: /_static/notebook_figures/alignment_players.png
   :alt: The sentence's word segments coloured by their attribution values.

   Words as players, coloured by attribution with ``values``. The mock backend
   scores every word alike, so the colours are equal here.

Options: ``model_id``, ``revision``, ``device``, ``energy_weight``, ``flux_weight``,
``text_roles`` (roles whose typed words are players too; none by default) and
``transcript``. ``transcript: send`` (default) gives the model the masked transcript
next to the masked audio. ``align_only`` sends the audio alone, so values reflect what
the model hears, not what it reads. Backends that hear audio: :doc:`audio_backends`.

Equal-duration players
----------------------

``explanation.players: uniform_segments`` cuts each audio message into equal pieces,
one per transcript word (option ``segments`` sets another count), on whole
``frame_ms`` frames (default 20 ms). It never sends the transcript and needs no
alignment model, so it is the control for ``sgpa_segments`` with ``transcript:
align_only``: same player count, other boundaries.

Other CTC models
----------------

Any object with ``sample_rate``, ``blank_id``, ``vocab`` and ``log_probs(waveform)``
is a :class:`~mllm_shap.alignment.CtcModel`: another Wav2Vec2 checkpoint for another
language, or a fixed matrix in tests. Pin ``revision`` to a commit hash for
reproducible segments.

Notebook: :doc:`../notebooks/audio_alignment`. Method: SGPA (spectrogram-guided
phonetic alignment), `arXiv:2603.02250 <https://arxiv.org/abs/2603.02250>`_.
