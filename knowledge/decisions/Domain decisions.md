---
title: "Domain decisions"
type: decision-log
domain: domain
parent: "[[mllm-shap]]"
created: 2026-10-08
updated: 2026-12-07
tags: [decisions, domain]
related-code:
  - "[[src/mllm_shap/domain/conversation.py]]"
  - "[[src/mllm_shap/domain/estimands.py]]"
  - "[[src/mllm_shap/domain/players.py]]"
  - "[[src/mllm_shap/backends/_chat.py]]"
---
# Domain decisions

Architecture: [[domain]]. Related: [[backends]], [[Message]].

## 2026-12-07 — Owen value over a nested grouping

Decision: estimand `owen` is the Owen value of a nested grouping ([[Papers#Owen 1977 — Values of games with a priori unions|Owen 1977]]; any depth as in [[Papers#Winter 1989 — A value for cooperative games with levels structure of cooperation|Winter 1989]]). The grouping is a tree whose leaves are the players. A player's value averages its marginal contributions over the orders that keep every group contiguous, siblings equally likely in any order at every level. The game stays the player game: a removed group is the union of its members under the run's absence policy.

Why: the two games of `explain_hierarchical` are not one value, and multi-level Owen values come in several forms; one form carries the name.

Consequences: tested properties ([[estimation]]):

- Efficiency: the values add up to `v(N) - v(∅)`.
- Quotient game: a top-level group's values add up to its Shapley value in the game of the top-level groups.
- Every player in its own group, or all in one flat group, gives the Shapley value.
- With Harsanyi dividends zero on sets of three or more players, Owen equals Shapley for every grouping.

Rejected: SyntaxShap and HEDGE averages over tree-allowed coalitions (not efficient); masking a group as one unit (another game).

## 2026-10-08 — Speaker rendered into the message content

Decision: `Message.speaker` is an optional non-empty single-line name. It is hashed into the snapshot id and written as `"speaker"` in snapshot JSON only when set. Backends send `"<speaker>: <text>"` under the unchanged role (`message_chat_text`); a message emptied by `delete` is sent empty. `PlayerSpan.speaker` carries it to labels and `to_dict`.

Why: Conversations where several people share the `user` role need to say who wrote what, and chat templates have no speaker slot.

Consequences: Snapshot ids and outputs without speakers do not change. Rejected: one role per speaker (templates accept only `user`, `assistant` and `system`); the OpenAI message `name` field (Hugging Face templates and the LM Studio SDK drop it, so backends would see different prompts).
