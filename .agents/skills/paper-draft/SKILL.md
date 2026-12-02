---
name: paper-draft
description: >-
  Use when drafting or revising a conference or journal paper: fetching a venue's call and
  author kit, listing claims with their evidence, writing sections to the venue's template and
  limits, or preparing a submission for review.
---

# Paper draft

One paper, one folder under `papers-dir` (`[tool.agent-kit]`); follow the folder's `AGENTS.md`
and any paper-scaffold skill the project has, else keep `paper/` (LaTeX), `figures/` and
`review/`. Read `local.md` here when it exists.

## 1. Venue requirements (gate)

Draft nothing before `<paper>/requirements.md` exists, written from [requirements-template.md](requirements-template.md).

- Fetch the official call for papers, author instructions, author kit, review form and
  checklists; never fill a fact from memory. Each fact carries its URL; the note carries `fetched`.
- Refetch when `fetched` is older than 30 days or the venue moved a deadline or format.
- The author kit (LaTeX class, style, bib style) is a download: ask first with the file name,
  source and size, then unpack it into `paper/` and never edit the venue's `.cls` or `.sty`.
- A venue note in the repository holds dates and rank: link it, do not copy it.

## 2. Claims and evidence

`<paper>/claims.md`: a table `claim | falsification criterion | evidence | closest prior work | verdict`.

- A claim is a hypothesis. Verdict: `open | supported | refuted | inconclusive`; the paper's
  claims are those whose verdict is `supported`.
- The research-reviewer agent reviews the plan before a run and the verdict after analysis.
- Evidence is an executed result (file, table, MLflow run) or a verified literature note.
- A claim without evidence becomes an experiment task, never a sentence in the draft.
- Closest prior work comes from `research/` when it exists and a fresh
  search (the paper-scout agent when the project has it); say what is different.

## 3. Outline

Sections, order and page budget per section come from `requirements.md`; the contributions
list matches the `supported` claims of `claims.md` one to one.

## 4. Draft

Order: method, experiments, results, introduction, related work, limitations, abstract last.
Section rules: [sections.md](sections.md).

- Numbers are copied from output; an unknown one is `TODO(number)`, never a guess.
- Cite bib keys of verified notes; a source you cannot verify is flagged, not cited.
- Edit the one source tree; build only when asked, with the project's LaTeX rules.

## 5. Compliance pass

Tick every item of the `requirements.md` checklist: page limit, anonymity, unaltered
margins and fonts, mandatory statements (limitations, ethics, reproducibility, LLM use),
supplementary rules. Report what is open.

## 6. Review loop

Run the research-reviewer agent on the folder (paper stage). Fix its major findings, run it
again, and stop after a round with none. Save its last report in `review/`. Commit only when asked.
