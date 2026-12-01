# Review checklist

Each item is a yes/no question about the diff; cite `file:line` for a "no".

## Correctness

- [ ] The change does what its plan or request says, on edge cases too.
- [ ] Errors propagate; nothing is swallowed by a bare `except`.
- [ ] No assertion was deleted or loosened without a stated reason.
- [ ] A config schema and its loader changed together; new keys are validated.

## Code for humans (rule `minimal-diff`)

- [ ] Every function, class, constant, config key and module in scope has a caller outside `tests/` (grep); dead code and its tests are deleted.
- [ ] No code is longer, deeper or cleverer than needed, or unlike the neighbouring code.
- [ ] Comments say why; docstrings are no longer than the function earns.
- [ ] Names, messages and docs read like a person wrote them (rule `communication`).

## Tests (rule `tdd`)

- [ ] Tests guard logic that is easy to get wrong, a performance-critical path or a fixed bug.
- [ ] Tests assert values, not only shapes or types; none tests a library, constant or wiring.
- [ ] No two tests overlap; copies are one parametrized test.

## Hygiene

- [ ] No secrets, tokens, private hostnames or personal data in code, configs or notes.
- [ ] No generated outputs, local stores or build artefacts are committed.
- [ ] No new runtime dependency, or it is justified in `pyproject.toml`.
