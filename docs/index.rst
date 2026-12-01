mllm-shap
=========

Shapley-value attributions for conversational language models. ``mllm-shap``
separates *what you measure* (the estimand: Shapley or Banzhaf), *how you sample
coalitions* (the estimator) and *how you score outputs* (the value function), and
archives every run so it can be reproduced and re-analysed.

What an explanation shows
-------------------------

Ask a model a question, then see which part of the input decided the answer: a
region of a photo, a spoken word or a typed word. Each part is removed in turn and
the answer re-scored, and the credit adds up to the answer's total change.

.. grid:: 1 1 3 3
   :gutter: 2

   .. grid-item-card:: Where in the picture?
      :img-top: _static/notebook_figures/image_dog_street.png
      :link: guides/image_backends
      :link-type: doc

      "Is there a dog in this picture?" Qwen2.5-VL-3B says yes. Two of 36 cells,
      holding a walker and a small dog, carry most of that answer.

   .. grid-item-card:: Which spoken word?
      :img-top: _static/notebook_figures/audio_question_constant.png
      :link: guides/audio_backends
      :link-type: doc

      Asked aloud whether the speed of sound varies with frequency "at constant
      temperature", Qwen2-Audio-7B says no; the word "constant" drives it.

   .. grid-item-card:: Which typed word?
      :img-top: _static/notebook_figures/viz_tokens_text.png
      :link: guides/visualization
      :link-type: doc

      A refund request: "yes", "no." and "laptop" push the model's answer, "opened
      it." pulls against it.

Start here
----------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Getting started
      :link: guides/getting_started
      :link-type: doc

      Install ``mllm-shap`` and explain a first prompt, then check that the values
      add up.

   .. grid-item-card:: How a run works
      :link: guides/pipeline
      :link-type: doc

      The stages of an explanation run, its counters, archives and hooks.

   .. grid-item-card:: Theory
      :link: theory/shapley_values
      :link-type: doc

      Shapley axioms, cooperative games, estimands, and when they diverge.

   .. grid-item-card:: Applications
      :link: guides/applications
      :link-type: doc

      Business, compliance, and LLM operations use cases for attribution.

   .. grid-item-card:: API reference
      :link: api
      :link-type: doc

      Typed public modules, protocols, and re-exported symbols.

   .. grid-item-card:: Examples
      :link: examples
      :link-type: doc

      Runnable Jupyter notebooks with end-to-end walkthroughs (estimands,
      masking, runtime, exact and approximate estimation).

   .. grid-item-card:: Citing
      :link: citing
      :link-type: doc

      How to cite ``mllm-shap`` and the methods behind it.

   .. grid-item-card:: Contributing
      :link: contributing
      :link-type: doc

      Development setup, quality gates and pull request conventions.

   .. grid-item-card:: Knowledge vault
      :link: https://github.com/Pawlo77/MLLM-SHAP/blob/main/knowledge/mllm-shap.md

      Architecture, design decisions, known issues and papers, kept as an
      Obsidian vault in the repository.

How it compares
---------------

Latest PyPI releases, checked December 2026:

.. list-table::
   :header-rows: 1
   :widths: 20 18 28 20 14

   * - Package
     - Inputs
     - Methods
     - Models
     - Turns as players
   * - ``mllm-shap``
     - text, image, audio
     - 10 estimators, 4 estimands, 14 value functions
     - Hugging Face, LM Studio, OpenAI-compatible APIs
     - built in
   * - `shap <https://pypi.org/project/shap/>`__ 0.54.1
     - text, image (captioning)
     - Partition, Permutation, Exact
     - Hugging Face, any callable
     - no
   * - `captum <https://pypi.org/project/captum/>`__ 0.9.0
     - text, image regions
     - 5 perturbation (3 Shapley), gradient
     - Hugging Face, vLLM
     - by hand (templates)
   * - `inseq <https://pypi.org/project/inseq/>`__ 0.7.1
     - text
     - 4 perturbation, gradient
     - Hugging Face
     - no
   * - `interpreto <https://pypi.org/project/interpreto/>`__ 0.5.2
     - text
     - 4 perturbation (1 Shapley), 7 gradient
     - Hugging Face
     - no
   * - `icx360 <https://pypi.org/project/icx360/>`__ 0.1.0
     - text
     - MExGen, CELL, Token Highlighter
     - Hugging Face, vLLM
     - no
   * - `context-cite <https://pypi.org/project/context-cite/>`__ 0.0.4
     - text context
     - sparse linear surrogate
     - Hugging Face
     - no
   * - `TokenSHAP <https://pypi.org/project/TokenSHAP/>`__ 0.2.2
     - text
     - sampled with/without difference
     - Hugging Face, Ollama
     - no

`lime <https://pypi.org/project/lime/>`__ 0.2.0.1 and
`ferret-xai <https://pypi.org/project/ferret-xai/>`__ 0.4.2 explain classifiers only.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Need
     - ``mllm-shap``
   * - Voice and vision
     - Credits spoken words and image regions; the only package above that takes
       audio (:doc:`guides/audio_backends`, :doc:`guides/image_backends`).
   * - Chatbots
     - A system prompt, a turn or a passage in its own message is a player
       (:doc:`guides/masking`).
   * - Closed models
     - Needs only the model's answers, plus logprobs for some value functions
       (:doc:`guides/backends`).
   * - Audit trail
     - Every run is archived; text value functions rescore it without model calls
       (:meth:`~mllm_shap.ExplainRunner.reanalyze`).
   * - Checkable numbers
     - Results name their estimand (:doc:`theory/estimands`); ``exact`` and ``mc``
       give standard errors (:doc:`guides/choosing_an_estimator`).
   * - Cost control
     - Exact, sampling and regression estimators behind one setting
       (:doc:`theory/approximation`).

Quick install
-------------

.. code-block:: bash

   pip install mllm-shap

Requires Python 3.12 or newer. See :doc:`guides/getting_started` for a full
walkthrough.

Optional extras:

.. code-block:: bash

   pip install "mllm-shap[transformers]"   # Hugging Face backend
   pip install "mllm-shap[lmstudio]"       # LM Studio backend
   pip install "mllm-shap[api]"            # OpenAI-compatible HTTP API
   pip install "mllm-shap[viz]"            # matplotlib attribution charts
   pip install "mllm-shap[proxy]"          # scikit-learn: the ProxySHAP estimator
   pip install "mllm-shap[infill]"         # masked language model of the infill policy
   pip install "mllm-shap[interactions]"   # shapiq: exact pairwise interactions
   pip install "mllm-shap[audio]"          # audio decoding and alignment
   pip install "mllm-shap[semantic]"       # sentence, BERTScore and NLI encoders
   pip install "mllm-shap[audio-semantic]" # SpeechBERTScore encoder and recognizer
   pip install "mllm-shap[image]"          # image players and fills

See :doc:`guides/extending` for the full extras and entry-point matrix.

.. toctree::
   :hidden:
   :caption: Guides
   :maxdepth: 2

   guides/getting_started
   guides/pipeline
   guides/cli
   guides/config
   guides/estimands
   guides/exact
   guides/approximation
   guides/choosing_an_estimator
   guides/estimator_benchmark
   guides/value_functions
   guides/masking
   guides/backends
   guides/audio_backends
   guides/image_backends
   guides/runtime
   guides/visualization
   guides/alignment
   guides/extending
   guides/applications
   guides/migrating_from_mllm_shap

.. toctree::
   :hidden:
   :caption: Theory
   :maxdepth: 2

   theory/cooperative_games
   theory/shapley_values
   theory/estimands
   theory/exact
   theory/approximation
   theory/uncertainty
   theory/regression_estimators
   theory/value_functions
   theory/masking
   theory/runtime

.. toctree::
   :hidden:
   :caption: Reference
   :maxdepth: 2

   api
   examples
   release_notes
   citing
   contributing
   handbook/index
