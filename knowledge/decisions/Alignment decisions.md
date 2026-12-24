---
title: "Alignment decisions"
type: decision-log
domain: alignment
parent: "[[mllm-shap]]"
created: 2026-10-10
updated: 2026-12-07
tags: [decisions, alignment]
related-code:
  - "[[src/mllm_shap/alignment/ctc.py]]"
  - "[[src/mllm_shap/alignment/partitions.py]]"
  - "[[src/mllm_shap/alignment/sgpa.py]]"
---
# Alignment decisions

Architecture: [[alignment]]. Related: [[SGPA]].

## 2026-12-07 — Other languages through MMS adapters

Decision: non-English clips align with `MmsCtc` on `facebook/mms-1b-all` (Massively Multilingual Speech) at commit `3d33597e` (`MMS_MODEL`, `MMS_REVISION`); English keeps `wav2vec2-base-960h`. One checkpoint per process, loaded without `target_lang` (its weights hold the `eng` adapter and a 154-label head), switches language with the model card's calls, checked in the transformers 5.25.0 source.

```python
processor.tokenizer.set_target_lang("fra")  # vocab.json: one vocabulary per language
model.load_adapter("fra", revision=MMS_REVISION)  # replaces lm_head if sizes differ
# One step: from_pretrained calls load_adapter from tie_weights after the weights load,
# so ignore_mismatched_sizes=True is accepted but not needed.
Wav2Vec2ForCTC.from_pretrained(MMS_MODEL, target_lang="fra", ignore_mismatched_sizes=True)
```

| Language | Labels | Case | Accented letters | Blank, word delimiter |
|---|---|---|---|---|
| `eng` | 154 | lower only | 83, such as é ñ ł | `<pad>` 0, `\|` 4 |
| `spa` | 243 | lower only | 160, all of á é í ó ú ñ ü | `<pad>` 0, `\|` 4 |
| `fra` | 314 | lower only | 227, all of à â ç é è ê ë î ï ô œ ù û ü ÿ | `<pad>` 0, `\|` 4 |
| `pol` | 74 | lower only | 17: ą ć ę ł ń ó ś ź ż and 8 loan letters | `<pad>` 0, `\|` 4 |

Why: one checkpoint with a 9 to 10 MB adapter per language covers all 1,198 vocabularies of `vocab.json`, so no per-language checkpoint table.

Consequences: `_spellable` tries lower case, since every MMS vocabulary is lower case. `language: auto` skips the 8 `lingua` languages whose ISO 639-3 code has no MMS vocabulary (`_NO_MMS_VOCABULARY`). The cost of switching adapters is not measured (it needs the 3.9 GB weights); a cluster smoke run measures it.

## 2026-10-10 — Own CTC alignment instead of torchaudio

Decision: `alignment.ctc.forced_align` is a NumPy Viterbi over the blank-extended target sequence, resampling uses `librosa`, and the CTC model is a `CtcModel` protocol that `Wav2Vec2Ctc` implements. The `audio` extra holds only `librosa` and `soundfile`.

Why: The earlier port called `torchaudio.functional.forced_align`, which torchaudio deprecated for removal from its application programming interface (API), and torchaudio releases trail and pin torch versions (2.11 against our torch 2.13).

Consequences: Alignment, boundary refinement and audio I/O are tested in continuous integration with a known-truth fake model; only `Wav2Vec2Ctc` needs the `transformers` extra. Rejected: keeping torchaudio (deprecated API, version lock); `MagicMock`-patched tests of the model (they test the mock, not the alignment).
