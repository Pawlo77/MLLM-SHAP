Business and compliance applications
====================================

Where coalition attribution helps decisions that must be justified and audited, and
what ``mllm-shap`` records for them: the estimand label, archived coalition outputs
and the config. Estimand advice per audience and a checklist come last. Theory:
:doc:`../theory/shapley_values`; first steps: :doc:`getting_started`.

What the evidence looks like
----------------------------

Two questions a review team asks, answered on real models:

- Did the model answer for the right reason? A vision model says a shop is open, and
  the credit sits on the small OPEN sign in the door (figure in
  :doc:`image_backends`).
- Why did the assistant disagree with the reference? A voice model answers a spoken
  question "no" where the reference says "yes"; one spoken word, "constant", drives
  it (:doc:`audio_backends`).

Use cases
---------

.. list-table::
   :header-rows: 1
   :widths: 22 42 36

   * - Domain
     - Question attribution answers
     - What helps
   * - Credit and lending
     - Which fields of free text (employment notes, chat transcripts) drove one
       decision; legitimate signals against prohibited proxies (fair-lending review)
     - Efficiency: values sum to the score shift from the baseline
   * - Insurance underwriting and claims
     - What in a claim or medical narrative moved the model
     - Archives with the estimand and coalition payoffs, reproducible months later
   * - Anti-money laundering and fraud
     - Why a transaction narrative scored as suspicious
     - Banzhaf for pivotal phrases that flip the outcome; Shapley for consistent case
       files
   * - Automated decisions (GDPR Art. 22)
     - Meaningful information about the logic involved
     - :class:`~mllm_shap.ExplainResult` labels and
       :class:`~mllm_shap.RunManifest` as a technical audit trail; no substitute for
       legal counsel
   * - Fairness and bias review
     - Whether protected or proxy attributes dominate
     - Symmetry: interchangeable tokens get equal credit
   * - Customer support bots
     - Which part of the user message, retrieved policy or system prompt caused a
       wrong answer
     - Message players (:doc:`masking`)
   * - Retrieval-augmented generation
     - Which passages carried the answer
     - One player per passage: ``players: messages`` with a passage per message, or a
       custom partitioner (:doc:`extending`)
   * - Content moderation
     - Which span triggered a safety classifier
     - Dummy players: inert tokens get zero credit
   * - Internal copilots (legal, HR, finance)
     - Who can audit an answer later
     - Archive with full config, base generation and outputs;
       :meth:`~mllm_shap.ExplainRunner.reanalyze` recomputes without the model

Model risk management
---------------------

Banking supervisors (OCC SR 11-7 and related guidance) expect institutions to
validate models, document assumptions and monitor drift. Explainability does not
replace validation, but many NLP deployments must produce it. ``mllm-shap`` supports
this with versioned :class:`~mllm_shap.ExplainConfig` files, an explicit estimand in
every result, and separate stages (estimators sample, estimands weight, value
functions score) that can each be validated.

Choosing estimands for stakeholders
-----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 24 52

   * - Audience
     - Often prefers
     - Why
   * - Risk and compliance committees
     - Shapley
     - Efficiency: scores sum to the total utility change
   * - Fraud and security analysts
     - Banzhaf or Shapley
     - Banzhaf highlights pivotal triggers; Shapley for case files
   * - Product and UX teams
     - Shapley
     - One story: how much each part moved the answer
   * - Research publications
     - Both, labelled
     - Non-additive games give materially different values

Report the estimand in every deliverable; mixed labels break cross-run comparisons.
Background: :doc:`../theory/estimands`.

Checklist before production
---------------------------

1. Define players (tokens, spans, chunks) and the absence policy.
2. Choose the estimand for the stakeholders' question.
3. Keep run archives; ``reanalyze`` recomputes attributions from them.
4. Record the value function and baseline :math:`v(\emptyset)` in run configs.
5. Validate on toy games (majority, additive) before scaling.

References
----------

- Board of Governors of the Federal Reserve System. (2011). SR 11-7: Guidance on
  model risk management.
  `Federal Reserve SR 11-7 <https://www.federalreserve.gov/boarddocs/srletters/2011/sr1107.htm>`__
- Regulation (EU) 2016/679 (GDPR), Article 22: automated individual decision-making.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model
  predictions. *Advances in Neural Information Processing Systems*, 30.
  `arXiv:1705.07874 <https://arxiv.org/abs/1705.07874>`__
- Fryer, D. V., Strümke, I., & Nguyen, H. D. (2021). Shapley values for feature
  selection: The good, the bad, and the axioms. *IEEE Access*, 9, 144352–144360.
  `arXiv:2102.10936 <https://arxiv.org/abs/2102.10936>`__
