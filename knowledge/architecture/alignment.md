---
title: "alignment"
type: module
domain: alignment
parent: "[[mllm-shap]]"
tags: [architecture, alignment]
created: 2026-10-10
updated: 2026-12-07
related-code:
  - "[[src/mllm_shap/alignment/__init__.py]]"
  - "[[src/mllm_shap/alignment/ctc.py]]"
  - "[[src/mllm_shap/alignment/io.py]]"
  - "[[src/mllm_shap/alignment/partitions.py]]"
  - "[[src/mllm_shap/alignment/segments.py]]"
  - "[[src/mllm_shap/alignment/sgpa.py]]"
---
# alignment

Concept: [[SGPA]]. Decisions: [[Alignment decisions]].

## Responsibility

- Turn a transcript and its speech into one time segment per token, so audio segments can become players.
- The `sgpa_segments` partition turns segments into players. No backend and no audio rendering (that is [[masking]]); the `audio` extra (`librosa`, `soundfile`) plus the `transformers` extra for the default model.

## Public surface

- `SpectrogramGuidedAligner(model=None, energy_weight=0.8, flux_weight=0.2, separator="|", edge_window_s=EDGE_WINDOW_S, gap_pad_s=GAP_PAD_S, silence_ratio=SILENCE_RATIO, language_model=MmsCtc)`; `align(transcript, audio: AudioPart, attach_audio=False, language="en") -> list[AudioSegment]`, which keeps the last `ALIGNMENT_CACHE_SIZE` (256) results keyed by tokens, the audio's SHA-256 and the language. English uses `model`; any other ISO 639-1 or 639-3 code (International Organization for Standardization language codes) uses one `language_model(code)` per language.
- `CtcModel` protocol (`sample_rate`, `blank_id`, `vocab`, `log_probs(waveform)`); `Wav2Vec2Ctc(model_id="facebook/wav2vec2-base-960h", revision=None, device="cpu")` implements it. Its load report is silenced; only a missing weight other than the training-only `masked_spec_embed` logs a warning. `MmsCtc(language, model_id=MMS_MODEL, revision=MMS_REVISION, device="cpu")` implements it for one language of `facebook/mms-1b-all`: all instances share one checkpoint, and `log_probs` loads the language's adapter when another is active ([[Alignment decisions#2026-12-07 — Other languages through MMS adapters|MMS adapters]]).
- `SgpaSegmentPartitioner` (`sgpa_segments`, options `SgpaOptions`: `model_id`, `revision`, `device`, `language` (default `en`, a code or `auto`), `detect_min_confidence` (0.9), `detect_languages` (candidates of `auto`; none means every MMS-spellable language), `energy_weight`, `flux_weight`, `edge_window_s` (0.08), `gap_pad_s` (0.04), `silence_ratio` (0.5), `text_roles` for word players of typed messages, `transcript: send|align_only`): one player per spellable word of every message with an `AudioPart` and a transcript; ids `"{snapshot_id}:{turn}:{message}:{token}"`; spans carry the word's text range and `samples`; a message with several clips aligns each to its own text part or sentence (`clip_transcripts`), and its spans carry the clip as `part`; a clip's `AudioPart.language` wins over `language`; `auto` takes `detect_language(transcript, min_confidence, clip, languages)` (`lingua`), which falls back to English with a warning naming the clip below the confidence; the default aligner comes from `default_aligner(model_id, revision, device, energy_weight, flux_weight, edge_window_s, gap_pad_s, silence_ratio)`, one per process and options, so runs share its model and alignments; `align_only` lists audio messages in `PlayerSet.hidden_text`, so the model hears them without their transcript.
- `AudioSegment(token, token_index, start_time, end_time, ctc_start_time, ctc_end_time, confidence, boundary_refined, sample_rate, start_sample, end_sample, audio=b"")` with `duration`.
- `decode_audio(data, sample_rate=None)` (mono float32, optional resampling) and `encode_wav(waveform, sample_rate)` (16-bit PCM).
- `ctc.forced_align(log_probs, targets, blank)` and `ctc.target_spans(...)`: Viterbi alignment over the blank-extended target sequence.

## Data flow

- In: `AudioPart` from [[domain]] and a transcript string or token list.
- Steps: pick the language's model; decode and resample for it; `log_probs`; CTC forced alignment of the spellable characters (separator between tokens); each character, after NFC (Unicode canonical composition), matches as written, in lower or upper case, and only then without diacritics; token spans from their characters; each edge moves to the minimum of `energy_weight` × RMS (root mean square energy) + `flux_weight` × spectral flux within its search window (`edge_window_s` around the outer edges, the gap plus `gap_pad_s` between tokens) when that point's RMS is at most `silence_ratio` of the window mean.
- `UniformSegmentPartitioner` (`uniform_segments`, options `UniformOptions`: `segments`, default the transcript's word count, and `frame_ms`, default 20): equal-duration segments of every audio clip on whole frames (`masking.partitions.snapped_edges`), counted per clip. It is the matched-count control of `sgpa_segments`, needs no alignment model, and lists audio messages in `PlayerSet.hidden_text`.
- Out: `AudioSegment`s in token order, at the source sample rate; `sgpa_segments` turns them into players for the [[pipeline]].

## Invariants

- Adjacent segments share one boundary, which lies inside the gap between their character spans.
- A token without a character in the model vocabulary gets no segment; a transcript with none raises `ValueError`.
- With default options, English targets and boundaries equal those of 0.11.5.
- Segments last at least `MIN_DURATION_S` (0.05 s) and have `end_sample > start_sample`.
- The aligner changes no global state (warnings filters, library log levels).

## Known issues

- None open.
- [[D06 - SGPA paper not in the papers list]]: the method's paper is under review, so it has no [[Papers]] section yet.

## Tests

- [[tests/alignment/test_ctc.py]]
- [[tests/alignment/test_io.py]]
- [[tests/alignment/test_segments.py]]
- [[tests/alignment/test_sgpa.py]]
- [[tests/alignment/test_sgpa_players.py]] (also `mock_audio` end to end)
