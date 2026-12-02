# Section rules

| Section | Contract |
|---|---|
| Abstract | problem, gap, method, the main number, the limit; no claim that is not `supported` in `claims.md` |
| Introduction | gap in one paragraph, contributions as a list that mirrors the `supported` claims of `claims.md`, no result the paper does not show |
| Related work | grouped by idea, each group ends with how this paper differs; only works opened and verified |
| Method | enough to reimplement: definitions, estimator, assumptions, budgets and settings |
| Experiments | datasets, models, baselines, metrics, seeds and variance, compute; protocol fixed before results |
| Results | one claim per paragraph, pointing to its table or figure; negative results stay |
| Limitations | what fails, which claims depend on which assumptions, what was not tested |

- Every figure and table has a takeaway sentence in the text and a self-contained caption.
- Hedge by evidence: "shows" needs a test or ablation, "suggests" a correlation.
- Baselines are tuned like the method or the gap is stated; report variance, not only means.
- Appendix material may not carry a main claim when the venue says reviewers need not read it.
