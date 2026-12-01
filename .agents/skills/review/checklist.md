# Review checklist

<<<<<<< before updating
Every item is a yes/no question about the diff. A "no" is a finding; cite `file:line`.

## Correctness and axioms

- [ ] Efficiency is preserved: for Shapley estimands `sum(values) == grand_value - base_value` within the test tolerance.
- [ ] The empty and the grand coalition are still evaluated by every estimator path.
- [ ] Complementary-contribution pairs are still complementary (`S` and `N \ S`, including `(N, ∅)`).
- [ ] Results are deterministic for a fixed seed; every random draw takes the seeded generator.
- [ ] New code does not materialise all `2^n` coalitions outside the exact estimator.
- [ ] Scheduler and backend errors propagate to the caller; nothing is swallowed or left as an unretrieved task.

## Contracts and persistence

- [ ] The archive schema version is bumped when archive columns change.
- [ ] Manifest fields are added when the run configuration grows.
- [ ] Protocol signatures are unchanged, or every implementer and test double is updated.
- [ ] Imports inside `src/mllm_shap/` are relative; tests import `from mllm_shap...`.
- [ ] Public classes, functions and constants have Google docstrings.
- [ ] No `dict[str, Any]` where a `TypedDict` already exists.
- [ ] No `getattr`/`hasattr` capability probing; capability protocols are used instead.

## Tests and performance

- [ ] Tests assert values (known-truth games, exact numbers), not only shapes or types.
- [ ] No assertion was deleted or loosened (wider tolerance, smaller sample) without a stated reason.
- [ ] A hot-path change (`runtime/`, `estimation/`, `masking/`, backends) has a benchmark.

## Docs, notes and hygiene

- [ ] Public API or behaviour changes update `docs/` and `docs/release_notes.rst`.
- [ ] Notebooks were re-executed with outputs stored (`make notebooks`) when they changed, when a `src/` change touched a public workflow, and for a release PR.
- [ ] User-facing docs contain no phase numbers or rewrite roadmap.
- [ ] Every changed `src/mllm_shap/<pkg>/` has its `knowledge/architecture/<pkg>.md` updated; design choices have a section in their `knowledge/decisions/` log; fixed or found bugs update their `knowledge/issues/` note.
- [ ] `make vault-check` passes; `knowledge/generated/` changes come from `make knowledge`, not hand edits; new modules carry their traceability tags (`@domain`, `@see`, `@tested-by`).
- [ ] No new runtime dependency, or the dependency is justified in `pyproject.toml`.
- [ ] No secrets, tokens, private hostnames or personal data in code, notes or memory files.
=======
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
>>>>>>> after updating
