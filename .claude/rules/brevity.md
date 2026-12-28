---
paths:
  - "**/*.py"
  - "**/*.md"
  - "**/*.mdc"
---

<!-- Generated from .agents/rules/brevity.mdc by scripts/repo/sync_rules.py; do not edit. -->

# Brevity

Every line is read again by people and agents. Write the fewest lines that keep the meaning; prose style: rule `communication`.

- Code: comments say why, never restate the next line. One-line docstrings; add `Args`/`Returns` only for a parameter that name and type do not explain. Functions ≤ 50 statements; module docstring ≤ 12 lines.
- Reuse before writing: a block that appears twice becomes a helper or a fixture.
- No "Overview", "Introduction" or "Summary" sections. Delete obsolete code and text; git keeps the history.
- Budgets (`scripts/repo/check_brevity.py`; `--list` prints them all): root AGENTS.md ≤ 500 words and 80 lines; README ≤ 900 words; skill ≤ 100 lines and 500 words; rule ≤ 60 lines and 400 words; agent ≤ 40 lines; command ≤ 15 lines; `.claude/rules/always.md` ≤ 700 words. This repository's own: `brevity-local.mdc`.
- A file at or over budget must not grow: cut or split before adding. Files already over budget when the rule came in are capped at that size (`existing` in `[tool.agent-kit.brevity]`).
