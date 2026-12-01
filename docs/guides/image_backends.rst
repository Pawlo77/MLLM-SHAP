Image input
===========

Ask a vision language model about a photo and see which regions decided its answer.
Each region is a player; painting it grey and re-scoring the answer measures how
much it mattered, so you can check that an answer rests on the right evidence.

.. figure:: /_static/notebook_figures/image_shop_open.png
   :alt: A coin shop front; the cell over the small red OPEN sign in the door is
         shaded red.

   "Is the shop open?" Qwen2.5-VL-3B says yes, and the credit sits on the small
   OPEN sign in the door, not on the neon lettering or the window display.

.. figure:: /_static/notebook_figures/image_rain.png
   :alt: A crowded street with umbrellas; the cells over the umbrellas are shaded red.

   "Is it raining?" No raindrops are visible; the answer comes from the umbrellas.

.. figure:: /_static/notebook_figures/image_cat_not_dog.png
   :alt: A cat lying on a couch; the cells over its face are shaded blue.

   "Is there a dog in this picture?" The model says no; the cat's face is the
   evidence against (blue).

Values are log-odds of "Yes" against "No" (``value_fn: label_margin``) over a 6 by
6 grid. Notebook, with named boxes and opposite questions on one photo:
:doc:`/notebooks/image_explain_transformers`; the heatmap and other views:
:doc:`visualization`.

Backends
--------

A message can carry :class:`~mllm_shap.ImagePart` content (a file path or encoded
bytes) next to its text. Image players cover pixel regions; absent ones are painted
with a fill, and the backend decides what the model sees. Images need the ``image``
extra (Pillow).

.. list-table::
   :header-rows: 1
   :widths: 16 22 62

   * - ``kind``
     - Extra
     - Image parts
   * - ``transformers``
     - ``[transformers]``
     - Sent through the processor's chat template (Qwen2.5-VL, Qwen3-Omni)
   * - ``api``
     - ``[api,image]``
     - Sent as ``image_url`` data URIs (PNG and JPEG as they are)
   * - ``lmstudio``
     - ``[lmstudio,image]``
     - Uploaded once each and attached to their user message
   * - ``mock_image``
     - ``[image]``
     - One token per visible coloured square, for tests and demos

Image players
-------------

``players: image_grid`` cuts every image into ``rows`` by ``cols`` cells whose edges
sit on ``snap_px`` steps, the processor's patch size times its merge (28 for
Qwen2.5-VL, 32 for Qwen3-Omni), so cells may differ in size. ``players:
image_boxes`` makes each box category of the first image a player, plus one for the
background; a category covers the union of its boxes and the smaller category wins
where two overlap, so every pixel belongs to one player. Both take ``question:
true`` to make the words of the image's message players too.

.. code-block:: yaml

   explanation:
     players: image_boxes
     absence_policy: pad
     plugin_options:
       image_boxes:
         boxes: {dog: [[12.5, 40.0, 210.0, 180.5]], ball: [[150, 160, 190, 200]]}
       pad:
         image_fill: blur

Boxes are ``[left, top, right, bottom]`` pixels, rounded outward; convert COCO's
``[x, y, width, height]`` first.

Fills
-----

``pad``, ``neutral`` and ``infill`` take ``image_fill``: ``grey`` (default),
``mean`` (the image's mean colour), ``blur`` (a Gaussian blur of the image) or
``noise`` (seeded by the image bytes). The same mask renders the same PNG bytes, and
a fill other than ``grey`` is part of the coalition key. ``delete`` cannot cut a
region out of an image: it refuses region players and drops an image only when its
whole-image players are absent.

Removal metrics
---------------

Cells and boxes differ in area, so random player sets of equal count are no fair
control. :func:`~mllm_shap.image_removal_metrics` evaluates on ``snap_px`` patches:
the top-``k`` players remove the patches they own and each random control removes
as many random patches. Evaluate with a fill other than the explanation's, or the
metrics are flagged circular.

Models in transformers
----------------------

:class:`~mllm_shap.backends.transformers.TransformersTextBackend` loads a vision
language model with its processor, as for audio (:doc:`audio_backends`); a text
model refuses image parts with ``ValueError``. Image parts follow
``generation.content_order``: media first under ``legacy``, each part where it
stands under ``in_order``. ``backend.options.processor_kwargs`` (``max_pixels``,
say) reaches the processor call. Teacher-forced value functions score image prompts
with their image features. Omni models generate, score and embed through their
text thinker, without the prefix cache. Notebook:
:doc:`/notebooks/image_explain_transformers`.

Figures
-------

:func:`~mllm_shap.viz.plot_image_players` shades each player's boxes over its
picture, and :func:`~mllm_shap.viz.plot_conversation` adds one such strip per image
below the text.
