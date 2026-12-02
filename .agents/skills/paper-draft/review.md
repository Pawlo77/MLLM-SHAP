# Review rubric

Shared by agent `paper-reviewer`. Use the venue's own criteria and scales from
`requirements.md`; these are the defaults and the severity scale.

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

Typical failures: a number not in any result file; a mean without variance; a metric that
does not measure the claim; test data used for tuning; baselines weaker than the method's
setup; a claim in the abstract that the text never shows; related work that skips the
closest paper; anonymity or page-limit violations.

Report: summary of the paper in three sentences; strengths; weaknesses (severity, location,
evidence, fix); questions to the authors; missing related work (verified links); gaps in
the existing research that the paper leaves open; scores in the venue's scale, confidence
and recommendation; the likely desk-reject reasons.
