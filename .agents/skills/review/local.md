# mllm-shap review: extra checks

Read `knowledge/handbook/Solutions/` first: repeating an approach a solution note records as failed is a finding.

## Correctness and axioms

- [ ] Efficiency is preserved: for Shapley estimands `sum(values) == grand_value - base_value` within the test tolerance.
- [ ] The empty and the grand coalition are still evaluated by every estimator path.
- [ ] Complementary-contribution pairs are still complementary (`S` and `N \ S`, including `(N, ∅)`).
- [ ] Results are deterministic for a fixed seed; every random draw takes the seeded generator.
- [ ] New code does not materialise all `2^n` coalitions outside the exact estimator.
- [ ] Scheduler and backend errors reach the caller; no task is left unretrieved.

## Contracts and persistence

- [ ] The archive schema version is bumped when archive columns change.
- [ ] Manifest fields are added when the run configuration grows.
- [ ] Protocol signatures are unchanged, or every implementer and test double is updated.
- [ ] Imports inside `src/mllm_shap/` are relative; tests import `from mllm_shap...`.
- [ ] Public classes, functions and constants have Google docstrings.
- [ ] No `dict[str, Any]` where a `TypedDict` already exists.
- [ ] No `getattr`/`hasattr` capability probing; capability protocols are used instead.

## Tests, performance and docs

- [ ] Tests use known-truth games or exact numbers.
- [ ] A hot-path change (`runtime/`, `estimation/`, `masking/`, backends) has a benchmark.
- [ ] Public API or behaviour changes update `docs/` and `docs/release_notes.rst`.
- [ ] Notebooks were re-executed with outputs stored (`make notebooks`) when they changed, when a `src/` change touched a public workflow, and for a release PR.
- [ ] User-facing docs contain no phase numbers or rewrite roadmap.
- [ ] Every changed `src/mllm_shap/<pkg>/` has its `knowledge/architecture/<pkg>.md` updated; design choices have a section in their `knowledge/decisions/` log; fixed or found bugs update their `knowledge/issues/` note.
- [ ] `knowledge/generated/` changes come from `make knowledge`, not hand edits; new modules carry their traceability tags (`@domain`, `@see`, `@tested-by`).
