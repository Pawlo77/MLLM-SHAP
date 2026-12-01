Visualization
=============

Renderer plugins turn the attribution tuples of :class:`~mllm_shap.ExplainRunOutput`
into figures. Below: the renderers, then figures for words, messages, spoken words and
image regions, and HTML for notebooks.

Renderers
---------

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Plugin key
     - Output
   * - ``token_text``
     - SHAP-style inline colored tokens (red / blue diverging highlights)
   * - ``token_bar``
     - Horizontal bar chart with SHAP palette, value labels, and sign legend

They need the ``viz`` extra (``pip install "mllm-shap[viz]"``) and use the
`SHAP <https://github.com/shap/shap>`_ palette: red ``#FF0D57`` for positive values,
blue ``#1E88E5`` for negative. Inline token backgrounds fade from white toward the
signed colour, as in ``shap.plots.text``; bars carry their signed value.

Quick start
-----------

.. code-block:: python

   from mllm_shap import render_attribution

   output = ExplainRunner(config).explain_sync(snapshot)
   bar = render_attribution(output, snapshot, output.player_set, renderer="token_bar")
   text = render_attribution(output, snapshot, output.player_set, renderer="token_text")
   bar.savefig("attribution.png", dpi=150, bbox_inches="tight")

Pass ``output.player_set`` so labels match the players, ``title=`` for a title and
``registry=`` for a renderer in your own :class:`~mllm_shap.PluginRegistry`. The
figures below come from :doc:`../notebooks/attribution_viz`, which explains three
inputs with ``Qwen/Qwen2.5-1.5B-Instruct`` and ``tfidf_cosine``.

Words of a prompt
-----------------

.. figure:: /_static/notebook_figures/viz_tokens_text.png
   :alt: The refund prompt with each word shaded red or blue by its value.

   ``token_text``: the words in reading order; "yes", "no.", "Refund?" and
   "laptop" push the answer toward the original one, "opened it." pulls against it.

.. figure:: /_static/notebook_figures/viz_tokens_bar.png
   :alt: Bar chart of the 13 word attributions, sorted by size.

   ``token_bar``: the same values sorted by absolute size, each bar labelled
   with its signed value.

Messages of a conversation
--------------------------

With ``players: messages`` each message is a player labelled with its role, speaker
and position.

.. figure:: /_static/notebook_figures/viz_messages_bar.png
   :alt: Bar chart of five conversation messages labelled with role and speaker.

   A five-message support thread: Alice's order and Bob's two messages carry the
   answer, the assistant's greeting and Alice's "used it once" matter less.

:func:`~mllm_shap.viz.plot_conversation` keeps the thread's shape: each message under
its role, speaker and position, players shaded in place, non-player text grey.
:func:`~mllm_shap.viz.render_conversation_html` returns it as HTML. Both work for
message and token players.

.. figure:: /_static/notebook_figures/viz_thread_messages.png
   :alt: The thread drawn message by message, each message shaded by its value.

   ``plot_conversation`` with ``players: messages``.

With ``players: tokens`` and ``plugin_options: {tokens: {roles: [user]}}`` only the
users' words are players; other messages stay present, in grey.

.. figure:: /_static/notebook_figures/viz_thread_tokens.png
   :alt: The thread with the users' words shaded and the assistant message grey.

   Per-word attributions of the users' messages: "Can", "Answer" and "yes" in
   Bob's question decide; the assistant's greeting is context, not a player.

Spoken words
------------

For audio players (``players: sgpa_segments``, :doc:`alignment`),
:func:`~mllm_shap.viz.plot_audio_segments` colours each word's stretch of audio by its
value, over the waveform and its RMS energy. Real-model examples: :doc:`audio_backends`.

.. figure:: /_static/notebook_figures/viz_audio.png
   :alt: Waveform of "I had that curiosity beside me at this moment" with nine word
         segments; "curiosity" is shaded strong red, "moment" light red.

   ``plot_audio_segments`` on a recorded sentence; "curiosity" carries the most credit
   (a text model reading the masked transcript, to show the layout).

With the ``sgpa_segments`` option ``text_roles: [user]`` typed user words are players
too, so typed and spoken words share one run and one colour scale.
:func:`~mllm_shap.viz.plot_conversation` then adds a waveform strip below each audio
message.

.. figure:: /_static/notebook_figures/viz_text_audio.png
   :alt: A typed question and a spoken answer, words shaded on one colour scale,
         with the spoken answer's waveform below.

   Typed and spoken words of one explanation (a text model reading the masked
   transcript, to show the layout).

Image regions
-------------

For image players (``image_grid``, ``image_boxes``, :doc:`image_backends`),
:func:`~mllm_shap.viz.plot_image_players` shades each cell or box over the picture.
Opacity grows with the value's size, so regions near zero stay as they are.

.. figure:: /_static/notebook_figures/image_tongue.png
   :alt: A boxer dog with its tongue out; the cells over the tongue are shaded red.

   "Is the dog's tongue sticking out?" Qwen2.5-VL-3B says yes, and the credit sits
   on the tongue, not on the rest of the dog
   (:doc:`../notebooks/image_explain_transformers`).

:func:`~mllm_shap.viz.plot_conversation` draws a picture strip below each message with
an image, on the words' scale, so a run with ``question: true`` shows whether the
answer came from the photo or the question.

Jupyter HTML
------------

:func:`~mllm_shap.viz.display_attribution_html` shows coloured tokens inline in a
notebook without matplotlib; :func:`~mllm_shap.render_attribution_html` returns the
fragment as a string:

.. code-block:: python

   from mllm_shap import display_attribution_html, render_attribution_html

   display_attribution_html(output, snapshot, output.player_set)
   html = render_attribution_html(output, snapshot, output.player_set, title="Refund")

Notebooks: :doc:`../notebooks/attribution_viz`, :doc:`../notebooks/text_explain_e2e`.
API: :doc:`../api/viz`.
