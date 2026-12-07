---
title: "Masking decisions"
type: decision-log
domain: masking
parent: "[[mllm-shap]]"
created: 2026-10-08
updated: 2026-12-07
tags: [decisions, masking]
related-code:
  - "[[src/mllm_shap/masking/partitions.py]]"
  - "[[src/mllm_shap/masking/policies.py]]"
  - "[[src/mllm_shap/masking/audio.py]]"
  - "[[src/mllm_shap/masking/infill.py]]"
  - "[[src/mllm_shap/masking/llm_fill.py]]"
---
# Masking decisions

Architecture: [[masking]]. Related: [[Player span]].

## 2026-12-07 — llm_fill asks for the missing words only

Decision: `llm_fill` asks for one word per blank, one per line, and writes them into the blanks; `KeptWordsFiller` stays as the guard.

Why: on the 100 single-sentence rows of the mllm-xai package evaluation's absence subset, served through LM Studio (mllm-xai plan `2026-12-07-mllm-shap-sampled-fills`, Phase 2), models asked to copy the text back rewrote kept words, so the `roberta-base` fallback filled 82–97% of messages (Qwen2.5-3B, Gemma-3-4B). With the words-only reply it filled 6–9% for Gemma-3-4B and about half for Qwen2.5-3B.

Consequences: kept words are never retyped by the model; a reply fails only on the word count. Small fill models stay weak, so the default fill model is `Qwen/Qwen3-4B-Instruct-2507` (text-only, ungated), replacing Qwen2.5-0.5B.

## 2026-12-07 — Sampled fills are drawn per coalition draw and archived

Decision: `infill` and `llm_fill` seed each fill from option `seed`, the masked text and the draw; the draw reaches them through `RecordsFills.apply_draw`, and archive rows keep the words. `llm_fill` gives every model the same instruction and accepts a fill only when every kept word is unchanged; the words-only reply below replaced its first copy-the-text prompt.

Why: a sampled fill must differ between the draws of one coalition, repeat on rerun and be readable for leakage analysis, which the mask alone cannot recompute.

Consequences: `AbsencePolicy.apply` keeps its signature, so other policies work unchanged; temperature 0 shares one fill across draws and keeps 0.11.5 keys. The nullable `fills` column keeps `ARCHIVE_SCHEMA_VERSION` 5, because `RunArchive.load` requires an exact version and 0.11 archives must still load. Rejected: a model's own fill-in-the-middle mode (one prompt format per model family), a draw argument on every policy.

## 2026-10-12 — Alignment-only transcripts are hidden by the policies

Decision: `PlayerSet.hidden_text` lists messages whose text every absence policy drops after rendering; `sgpa_segments` fills it under `transcript: align_only`.

Why: Spectrogram-Guided Phonetic Alignment ([[SGPA]]) needs the transcript to place word boundaries, but a model that reads it next to the audio mixes reading and hearing in the values.

Consequences: every coalition, the grand one included, sends audio only for those messages, so `v(N)` and `v(∅)` use the same rendering. Rejected: removing the text in the partitioner (players need its character spans), a per-backend switch (each backend would need it).

## 2026-10-10 — Audio players are sample ranges on the player span

Decision: An audio player is a `PlayerSpan` with `samples` set: the word's text range in the transcript plus its sample range in the message's first `AudioPart`. The existing absence policies edit both; `delete` cuts samples, `pad` and `neutral` silence them. The earlier branch's `TokenFilter` classes were dropped, since words the model cannot spell get no player anyway.

Why: The audio-track branch built players by hand outside the plugin registry and rebuilt messages with its own audio model, so audio players could not be configured or archived like text players.

Consequences: `explanation.players: sgpa_segments` works with every policy, estimator and the run archive; transcripts and audio stay masked together. Rejected: a separate audio absence policy (duplicates the delete, pad and neutral choice).
## 2026-10-08 — Message players keep their slot when deleted

Decision: The `messages` partition makes each non-empty message one player whose span is its whole text. Under `delete` an absent message keeps its place with empty text; `pad` and `neutral` replace the text. Which roles become players is the plugin option `roles`, not a top-level `players_roles` key.

Why: Message-level attribution reuses every absence policy and label through `PlayerSet.spans`. Removing absent messages leaves the empty coalition with no message, which `ConversationSnapshot` rejects and neither the `api` backend nor the plain-text prompt fallback can send.

Consequences: The model sees an empty turn of that role, as it does for a message whose tokens are all deleted. A new top-level key would enter the configuration digest and change every run id; a plugin option does not.
