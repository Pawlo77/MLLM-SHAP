Citing mllm-shap
================

If you use ``mllm-shap`` in research, please cite the software and the methods your
results rest on. The source of truth is
`CITATION.cff <https://github.com/Pawlo77/MLLM-SHAP/blob/main/CITATION.cff>`_, which
GitHub's "Cite this repository" button renders as APA or BibTeX.

BibTeX
------

.. code-block:: bibtex

   @software{pozorski_mllm_shap,
     author  = {Pozorski, Paweł},
     title   = {mllm-shap: Shapley-value explainability for conversational
                language models},
     url     = {https://github.com/Pawlo77/MLLM-SHAP},
     license = {Apache-2.0},
     note    = {Python package, version as used in your work}
   }

Add ``version`` with your release
(``python -c "import mllm_shap; print(mllm_shap.__version__)"``) and keep the run
manifest of each reported result; it pins the estimand, estimator, value function and
model.

Citation File Format
--------------------

.. literalinclude:: ../CITATION.cff
   :language: yaml

Methods
-------

The theory pages list the original references:

- Shapley value and axioms: :doc:`theory/shapley_values`
- Banzhaf index and estimand choice: :doc:`theory/estimands`
- Sampling estimators (Monte Carlo, complementary contributions, Neyman
  allocation): :doc:`theory/approximation`
