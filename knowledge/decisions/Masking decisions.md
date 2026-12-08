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
  - "[[src/mllm_shap/masking/phrases.py]]"
---
# Masking decisions

Architecture: [[masking]]. Related: [[Player span]].

## 2026-12-07 — llm_fill asks for the missing words only

Decision: `llm_fill` numbers the blanks, asks for `1: word` lines and writes the words in; `KeptWordsFiller` stays as guard.

Why: in the LM Studio check (mllm-xai plan `2026-12-07-mllm-shap-sampled-fills`), models copying the text back rewrote kept words; the fallback filled 83–98%. With words only it filled 17–45% (Gemma-3-4B) and 62–80% (Qwen2.5-3B) with word players, and nearly all with sentence players.

Consequences: numbered blanks cut fallbacks (Eden, 300 fills) from 21–26% to 2.0–2.3% for the default `Qwen/Qwen3-4B-Instruct-2507`, from 54–65% to 1.7–4.7% for Qwen2.5-3B.

## 2026-12-07 — Sampled fills are drawn per coalition draw and archived

Decision: `infill` and `llm_fill` seed each fill from option `seed`, the masked text and the draw; the draw arrives via `RecordsFills.apply_draw`; archive rows keep the words.

Why: sampled fills must differ between draws, repeat on rerun and stay readable for leakage analysis.

Consequences: `AbsencePolicy.apply` keeps its signature, so other policies work unchanged; temperature 0 shares one fill across draws and keeps 0.11.5 keys. The nullable `fills` column keeps `ARCHIVE_SCHEMA_VERSION` 5, so 0.11 archives still load. Rejected: a model's own fill-in-the-middle mode (one prompt format per model family), a draw argument on every policy.

## 2026-12-07 — Phrases are dependency subtrees over word players

Decision: `phrases` keeps the word players of `tokens` or `sgpa_segments` and only adds `PlayerSet.groups`: message, sentence, then the dependency subtree `depth` levels below the sentence root. A player joins the phrase of the first non-punctuation parsed word its text covers; one-member groups collapse.

Why: Owen values over words need groups between word and sentence, and the same text typed or spoken must get the same groups; SGPA spans point into the transcript, so grouping by text offsets serves both.

Consequences: a word SGPA cannot align is no player and drops out of its phrase. The parser is spaCy (extra `syntax`, a pipeline such as `en_core_web_sm` installed separately); tests use a fake parse. Rejected: noun chunks (they leave verbs and function words ungrouped); a target group count (depth is one parameter and follows the parse).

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
