Cooperative games
=================

A cooperative game gives a payoff to every group of players. This page defines the game,
marginal contributions and the ``mllm-shap`` types that hold them. :doc:`shapley_values`
splits the payoff; :doc:`estimands` compares other splits.

Players, coalitions and payoffs
-------------------------------

A game has a player set :math:`N = \{1, \dots, n\}` and a characteristic function
:math:`v : 2^N \to \mathbb{R}`. :math:`v(S)` is the worth of coalition :math:`S \subseteq N`.
:math:`v(\emptyset)` is the empty-coalition reference; the grand coalition :math:`N` is the
full input.

In ``mllm-shap``:

- players are tokens, sentences, messages, image regions or audio segments;
- a coalition lists the present players; absent ones are removed or replaced
  (:doc:`masking`);
- :math:`v(S)` is a value function (:doc:`value_functions`) applied to the model output when
  only :math:`S` is visible.

The running example, the prompt "Cancel my old phone plan today", has 6 word players and
:math:`2^6 = 64` coalitions, each one model call (:doc:`exact`).

Marginal contributions
----------------------

Player :math:`i` adds to a coalition :math:`S \subseteq N \setminus \{i\}`

.. math::

   \Delta_i(S) = v(S \cup \{i\}) - v(S)

Attribution methods differ only in how they weight these over coalitions
(:doc:`estimands`).

.. _theory-coalition-lattice:

.. figure:: /_static/theory_coalition_lattice.svg
   :alt: Eight coalitions of players 1, 2 and 3 arranged by size, from the empty set at the
         bottom to all three at the top, each with its payoff. Four blue edges add player 1,
         labelled with marginal contributions 0, 1, 1 and 0.
   :width: 100%

   Illustrative. The three-player majority game, :math:`v(S) = 1` when :math:`|S| \ge 2`.
   Blue edges add player 1; its marginal contribution is 1 when it joins exactly one other
   player and 0 otherwise.

Game classes
------------

- **Additive**, :math:`v(S) = \sum_{i \in S} a_i`: every linear index returns :math:`a_i`.
- **Threshold**, payoff 1 once :math:`t` players are present: Shapley and Banzhaf disagree on
  the same coalitions (:doc:`estimands`).
- **Language models**: payoffs depend on syntax, coreference and retrieved context, so the
  game is neither additive nor symmetric. Estimand labels and archived coalitions make such
  runs auditable.

Owen's (1972) multilinear extension reads :math:`v` as an expectation over random
coalitions, the view behind the sampling estimators (:doc:`approximation`).

Types in ``mllm-shap``
----------------------

+---------------------------+---------------------------------------------------+
| Game-theoretic object     | ``mllm-shap`` type                                |
+===========================+===================================================+
| Player set :math:`N`      | :class:`~mllm_shap.PlayerSet`                     |
+---------------------------+---------------------------------------------------+
| Coalition :math:`S`       | :class:`~mllm_shap.CoalitionMask`                 |
+---------------------------+---------------------------------------------------+
| Conversation under study  | :class:`~mllm_shap.ConversationSnapshot`          |
+---------------------------+---------------------------------------------------+
| Game :math:`(N, v)`       | :class:`~mllm_shap.CooperativeGame` (+ payoffs)   |
+---------------------------+---------------------------------------------------+
| Aggregated attributions   | :class:`~mllm_shap.pipeline.result.ExplainResult` |
+---------------------------+---------------------------------------------------+

:class:`~mllm_shap.estimation.estimands.shapley.ShapleyAggregator` and
:class:`~mllm_shap.estimation.estimands.banzhaf.BanzhafAggregator` turn masks and payoffs
into attributions; they run no model.

References
----------

- von Neumann, J., & Morgenstern, O. (1944). *Theory of Games and Economic
  Behavior*. Princeton University Press.
- Shapley, L. S. (1953). A value for *n*-person games. In H. W. Kuhn & A. W.
  Tucker (Eds.), *Contributions to the Theory of Games II* (Vol. 28, pp.
  307–317). Princeton University Press.
  `DOI:10.1515/9781400881970-018 <https://doi.org/10.1515/9781400881970-018>`__
- Owen, G. (1972). Multilinear extensions of games. *Management Science*, 18(5
  Part 2), 64–79.
  `DOI:10.1287/mnsc.18.5.64 <https://doi.org/10.1287/mnsc.18.5.64>`__
- Roth, A. E. (Ed.). (1988). *The Shapley Value: Essays in Honor of Lloyd S.
  Shapley*. Cambridge University Press.
