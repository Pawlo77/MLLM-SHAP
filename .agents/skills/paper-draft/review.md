# Review rubric

Shared by the research-reviewer agent at all three stages. With `requirements.md`, use the
venue's own criteria and scales; these are the defaults and the severity scale.

| Criterion | Ask |
|---|---|
| Soundness | does each claim follow from the evidence; are baselines, ablations, seeds and statistics enough |
| Novelty | what is new against the closest three works; is it incremental |
| Significance | would anyone change what they do |
| Clarity | can a specialist reimplement it from the text |
| Reproducibility | code, data, configs, compute, prompts and versions stated |
| Ethics and honesty | limitations stated, no overclaim, data and model licences |

Severity: **fatal** (desk reject or wrong conclusion), **major** (claim unsupported or a
baseline or ablation missing), **minor** (clarity, presentation), **nit**.

Verdict values (plans and `claims.md`): `open | supported | refuted | inconclusive`.

## Stages

| Stage | Checks | Ends with |
|---|---|---|
| Plan | a falsification criterion per hypothesis, fixed before the run; power (samples, seeds, effect size); baselines as strong as the method's setup; confounders; data source, splits and leakage | `Plan: approve` or `Plan: fix`, with the fixes |
| Results | every number traced to a run or file; variance and seed count; no test data used for tuning; metric or subset chosen after seeing results (p-hacking); alternative explanations ruled out | per hypothesis: `supported`, `refuted` or `inconclusive`, with links to the runs and files |
| Paper | each claim in the abstract, introduction and conclusion traced to a table or figure, then its source file. Flag differing numbers, claims without evidence, overclaims, missing baselines, ablations, seeds or variance, and metrics that do not measure the claim | `Recommendation: accept \| borderline \| reject` in the venue's scale, and the three changes that would most raise the score |

Typical failures: a number not in any result file; a mean without variance; a metric that
does not measure the claim; test data used for tuning; baselines weaker than the method's
setup; a claim in the abstract that the text never shows; related work that skips the
closest paper; anonymity or page-limit violations.

Paper report: summary of the paper in three sentences; strengths; weaknesses (severity,
location, evidence, fix); questions to the authors; missing related work (verified links);
gaps in the existing research that the paper leaves open; scores in the venue's scale,
confidence and recommendation; the likely desk-reject reasons. Plan and results reports:
findings ranked by severity, then the stage's last line.
