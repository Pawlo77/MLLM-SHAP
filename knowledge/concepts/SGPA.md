---
title: "SGPA"
type: concept
domain: audio
parent: "[[mllm-shap]]"
tags: [concept]
created: 2026-10-07
aliases: [Spectrogram-Guided Phonetic Alignment]
updated: 2026-12-07
---
# SGPA

SGPA (Spectrogram-Guided Phonetic Alignment) aligns an audio signal to phonetic units so that audio segments, rather than individual frames, become players; it makes Shapley explanations of speech input feasible. [[alignment]] implements the alignment (`SpectrogramGuidedAligner`) and the `sgpa_segments` partition that makes segments players. English speech aligns with an English character model; other languages with one multilingual checkpoint and a per-language adapter ([[Alignment decisions#2026-12-07 — Other languages through MMS adapters|MMS adapters]]).

Source: arXiv [2603.02250](https://arxiv.org/abs/2603.02250) (listed in the legacy MLLM-Shap README). Roadmap: [[Roadmap]].
