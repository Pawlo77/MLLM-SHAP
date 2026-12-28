---
paths:
  - "**/*.py"
---

<!-- Generated from .agents/rules/tdd.mdc by scripts/repo/sync_rules.py; do not edit. -->

# Tests

Tests are code a human maintains, so keep few of them.

- Test business logic that is easy to get wrong and performance-critical paths; write the failing test first, then the code. A bug fix gets a regression test that fails before the fix.
- No tests of libraries, constants, wiring, simple getters or shapes alone.
- One test per behaviour; parametrize instead of copying; no overlap with existing tests.
- Delete tests of removed or unused code, and tests that duplicate another.
- Before hand-off: re-read the diff, then review and `make check` per rule `communication`.
