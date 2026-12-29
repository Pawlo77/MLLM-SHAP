---
title: "Runtime decisions"
type: decision-log
domain: runtime
parent: "[[mllm-shap]]"
created: 2026-10-07
updated: 2026-12-29
tags: [decisions, runtime]
related-code:
  - "[[src/mllm_shap/pipeline/config.py]]"
  - "[[src/mllm_shap/runtime/kv_cache.py]]"
  - "[[src/mllm_shap/runtime/archive.py]]"
---
# Runtime decisions

Architecture: [[runtime]]. Concept: [[Prefix hash]].

## 2026-12-29 — Generated media live in the archive

Decision: Archive and manifest schema 6 store generated audio and images in a `media` table, one row per digest. Schema 5 still loads, without media. Records hold lazy readers, so `reanalyze` keeps the archive open while scoring and `replay` until `aclose`.

Why: One file per answer would exhaust cluster file quotas, and paths break when an archive moves.

Consequences: Archives grow with the media. Rejected: an `image_path` beside `audio_path`, which doubles the plumbing.

## 2026-12-29 — Audio and image answers are seeded by coalition key

Decision: The pipeline sets `generation.seed` from the coalition key, which includes the draw, and refuses a configured value.

Why: Sampled talkers and diffusion models draw from global random streams, so a rerun changed the answers.

Consequences: Each coalition has its own noise. Sharing noise across coalitions needs a new setting.

## 2026-10-07 — KV cache off by default

Decision: `KvCacheConfig.enabled` defaults to `False` with a `max_entries` bound of 8, shipped in 0.1.18 together with real prefix reuse in the transformers backend.

Why: The transformers key-value (KV) cache was on by default but never reused, and computing it was quadratic in prompt length ([[Fixed issues|C06]]).

Consequences: Default transformers runs got faster at once; users opt in to reuse. Job grouping by prefix hash happens only when the cache is enabled. Rejected: keeping it on while fixing reuse, which leaves the default slow on every release until the fix is benchmarked.
