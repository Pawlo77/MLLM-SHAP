<!-- Migrated project review skill. Keep only the project-specific checks; reviewers never run make check. -->

# mllm-shap review

## Inputs

`git diff main...HEAD`, or a path the user names. Never a pull request on GitHub: Claude
reviews before the PR is opened, Cursor Bugbot reviews the PR. Read every changed file
fully; read the tests that cover it. Read `knowledge/handbook/Solutions/` first: a change
that repeats an approach a solution note records as failed, or ignores its reusable rule,
is a finding.

## Procedure

1. Run `make check`. A red check is the first finding.
2. Walk [checklist.md](checklist.md) top to bottom; every item is a yes/no.
3. For estimator, aggregator, masking or orchestrator changes run
   `uv run pytest tests/estimation/test_axioms.py tests/pipeline/test_pipeline_axioms.py -q`
   and add a property test if the change introduces a new code path.
4. For hot paths (`runtime/`, `estimation/`, `masking/`, backends) run `make bench`
   or `make bench-regression` (compares against `tests/benchmarks/baseline.json`).
5. For public API changes confirm `docs/` and `docs/release_notes.rst` changed.

## Output

One finding per line: `severity file:line — problem — fix`. Severities are the ones
`.cursor/BUGBOT.md` ("Severity") defines, quoted:

> - **Blocker:** leaks a secret, breaks CI or a release, or makes a result wrong (an estimator no
>   longer satisfies efficiency or no longer recovers a known-truth game, and its test was loosened).
> - **High:** a likely failure in a supported workflow (`make check`, `make docs`, explain from the
>   CLI or a notebook, publishing), or a wrong or misleading public name.
> - **Medium:** brittle or misleading; it will bite the next change.
> - **Low:** polish.

End with "Verdict: merge / fix first / reject"; any Blocker or High means "fix first".
No praise, no summary of what the diff does.
# Review checklist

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
