<!-- Generated from .agents/rules/brevity-local.mdc by scripts/repo/sync_rules.py; do not edit. -->

# Brevity: this repository

Budgets (`scripts/repo/check_brevity.py`): nested AGENTS.md ≤ 60 lines; docs page ≤ 1200 words; release-note bullet ≤ 60; issue note ≤ 350 (`Fixed issues` table ≤ 800); decision log ≤ 700 (≤ 120 per decision); architecture/handbook note ≤ 700.

Notebooks: markdown cell ≤ 150 words, code cell ≤ 40 lines, ≤ 900 markdown words per notebook; read a notebook with `jupyter nbconvert --to script --stdout`, never the raw file.

<!-- Generated from .agents/rules/communication.mdc by scripts/repo/sync_rules.py; do not edit. -->

# Communication

## Replies

- Answer the question. No acknowledgements, no narration of steps, tools or subagents.
- Report outcomes, decisions, caveats and questions; details on request. Findings first, no recap of the task.
- Name exact files, commands, run ids and links so every claim can be checked.

## Writing

Replies, docs, notes, plans, PRs, commits and comments:

- Short, plain, readable in one pass. Lists, tables and diagrams over paragraphs; no paragraph over five lines, no sentence over 35 words.
- No AI tells (not-X-but-Y, forced triads, hype, stock phrases, bold-label lists, closers, emoji).
- One home per fact: link a path or note instead of restating it. No new markdown files unless asked.

## Delegation and tokens

- Complex work goes to a subagent that keeps the detail; the main thread keeps the plan, decisions and questions. Simple fan-out stays in the main thread.
- Batch independent reads, edits and commands into one turn of parallel calls. Read each file once and whole; write each file in one edit; quote only the lines that matter. Read a notebook as a script (`jupyter nbconvert --to script --stdout`).
- Before hand-off, a subagent reviews the work with skill `review` (Claude Code and Codex: agent `reviewer`); fix and repeat until a round finds nothing. Stop and ask when a round undoes what an earlier one asked for. Reviewers read and reason without running `make check`; run it once, after the last round.

## Push back and ask

- Say so when a request contradicts an earlier decision, a finding or the code, or when a better option exists; recommend, then let the user decide.
- Never guess: list unknowns as questions.

## Approvals

Free: reading, searching, local checks, local git except commits and what the settings deny, reading a remote host over `ssh`. Ask first, unless the user allowed it in this conversation:

- `git commit`, `git push`, tags, releases, publishing, opening or merging a PR (skill `ship` counts as allowed);
- cluster jobs (`sbatch`, `srun`, `salloc`, `scancel`); with `AGENT_KIT_CLUSTER=allow` in the session environment they need no approval (the tool's own allow list still applies).

<!-- Generated from .agents/rules/git-commits.mdc by scripts/repo/sync_rules.py; do not edit. -->

# Git commits and pull requests

Approval: rule `communication`. Delivery steps: skill `ship`.

- One logical change per commit, with its tests and docs; no commit per file or step, no WIP commits; a pull request usually has one to four.
- Message: `type: summary` (`feat`, `fix`, `docs`, `test`, `refactor`, `chore`, `ci`, `build`, `perf`), imperative, no period, ≤ 72 characters; an optional body says what changed and why.
- Before committing: the exit criteria in `AGENTS.md`, then `git status` and `git diff`; stage only that commit's files.
- No AI attribution (`Co-Authored-By: Claude`, `Generated with …`) anywhere.
- Never `--no-verify`, amend or force-push; never push `main`; no draft or WIP PRs.
- After pushing, run `uv run python scripts/repo/pr_follow.py` until it exits 0; never hand off on red.
- PR body: `.github/pull_request_template.md`. After `gh pr create`: `gh pr edit <n> --add-assignee Pawlo77 --add-label <label>`, with `bug` for `fix`, `documentation` for `docs` and `enhancement` otherwise.

<!-- Generated from .agents/rules/minimal-diff.mdc by scripts/repo/sync_rules.py; do not edit. -->

# Minimal diff

- Read the surrounding code first; match its naming, types and patterns.
- Solve the requested task only; no drive-by refactors. When porting, bring over only the slice the task needs.
- Reuse existing functions before adding abstractions; no one-line helpers; no handling for impossible cases.
- The shortest plain version a reader follows in one pass: flat control flow, descriptive names, one style across the repository.
- No dead code in what you touch: delete what nothing calls, including code only its own tests call, and those tests.
- If two approaches work, pick the simpler one that matches the repository.

<!-- Generated from .agents/rules/package-boundaries.mdc by scripts/repo/sync_rules.py; do not edit. -->

# Package boundaries

- `src/mllm_shap/` is the library; experiments, papers and GUIs live elsewhere.
- Inside `src/mllm_shap/` imports are relative; tests and examples use `from mllm_shap...`.
- User workflows are notebooks in `examples/` (`examples.mdc`).
- Add a module only with a real implementation; heavy stacks (torch, transformers) are optional extras.
