---
name: review
description: >-
  Use when asked to review or audit a diff, a branch or a path, before hand-off, or on
  /review.
---

# Review

Input: `git diff main...HEAD` plus uncommitted changes, or a path the caller names; never a
pull request on GitHub. Read every changed file fully and the tests that cover it. Never
edit; the caller applies fixes.

## Procedure

1. Walk [checklist.md](checklist.md) top to bottom, then the extra items of `local.md` in
   this folder, when it exists. Every item is a yes/no; a "no" is a finding.
2. Do not run `make check`, tests or renders: the caller runs `make check` once, after the
   last round.
3. Prefer deleting to rewriting. Skip what ruff handles.

## Output

One finding per line, deletions first: `severity file:line — problem — fix`.

- Blocker: leaks a secret, breaks CI, or makes a result wrong.
- High: a likely failure in a supported workflow, or a misleading name.
- Medium: brittle, dead or needlessly long; it will bite the next change.
- Low: polish.

Then `Not verified:` callers you could not rule out (dynamic imports, YAML). The last line is
exactly `Verdict: merge`, `Verdict: fix first` or `Verdict: reject`; any Blocker or High
means `fix first`. No praise, no summary of the diff.
