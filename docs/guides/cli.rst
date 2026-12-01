Command line
============

The ``mllm-shap`` command explains prompts without Python. It reads the YAML
configuration of :class:`~mllm_shap.ExplainRunner` (:doc:`config`) and a JSON snapshot.
This page lists the commands, then covers the snapshot format, ``explain``,
``reanalyze`` and ``plugins``.

.. code-block:: bash

   mllm-shap config --example > config.yaml     # commented YAML skeleton
   mllm-shap config --check config.yaml         # validate a configuration
   mllm-shap explain --config config.yaml --snapshot snapshot.json --out result.json
   mllm-shap explain --config config.yaml --snapshot snapshot.json \
       --render token_bar --png result.png
   mllm-shap reanalyze --config config.yaml --archive runs/<run_id>
   mllm-shap plugins                            # registered plugins per group
   mllm-shap plan --players 20 --range 2 --target-error 0.1   # budget for an error

``--log-level info`` (``debug``, ``info``, ``warning``, ``error``, any case) before
the command prints the stage events on stderr (:doc:`runtime`).

.. list-table::
   :header-rows: 1
   :widths: 10 90

   * - Exit
     - Meaning
   * - ``0``
     - Success
   * - ``2``
     - Invalid argument, configuration, snapshot or archive, or an unreadable input
       file
   * - ``3``
     - Backend unavailable: missing extra, unreachable server, refused connection

Any other error is a bug and propagates with its traceback. The snippets call
:func:`mllm_shap.cli.main`, which the command runs, in one shared working directory.

Snapshot JSON
-------------

A snapshot lists turns of ordered messages with role ``user``, ``assistant`` or
``system``, one text each and an optional one-line ``"speaker"`` when several people
share a role. The id derives from the content (speaker included), so a file always
maps to the same run; an explicit id goes in a top-level ``"snapshot_id"``.
:meth:`~mllm_shap.ConversationSnapshot.to_json` and
:meth:`~mllm_shap.ConversationSnapshot.from_json` write and read it:

.. code-block:: python

   from pathlib import Path

   from mllm_shap import ConversationSnapshot, Message, Role, Turn

   snapshot = ConversationSnapshot.from_turns((
       Turn(
           messages=(
               Message(role=Role.USER, text="Why is the sky blue", speaker="ana"),
           )
       ),
   ))
   Path("snapshot.json").write_text(snapshot.to_json(), encoding="utf-8")
   print(Path("snapshot.json").read_text(encoding="utf-8"))
   restored = ConversationSnapshot.from_json(Path("snapshot.json").read_text())
   print("same snapshot:", restored == snapshot)

.. guide-result:: cli_snapshot

A message with audio or several parts has a ``"content"`` list instead of
``"text"``. An audio part names a file in ``"path"`` (relative to the snapshot) or
carries base64 bytes in ``"data"``:

.. code-block:: json

   {"turns": [{"messages": [{"role": "user", "content": [
     {"type": "text", "text": "I had that curiosity beside me at this moment"},
     {"type": "audio", "path": "voices_sp0307.wav", "sample_rate": 16000}
   ]}]}]}

Audio needs a backend that hears it: :doc:`audio_backends`.

Explain
-------

``mllm-shap config --example`` prints a skeleton that runs as is on the mock
backend; point ``backend`` at a real model. ``explain`` writes JSON to ``--out`` (or
stdout) with keys in fixed order: ``values``, ``labels`` (per player: text, character
span, speaker, display label), ``base_value``, ``grand_value``, ``estimand``,
``metrics``, ``manifest``, ``perf``:

.. code-block:: python

   import json

   from mllm_shap.cli import EXAMPLE_CONFIG, main

   Path("config.yaml").write_text(EXAMPLE_CONFIG, encoding="utf-8")
   code = main([
       "explain",
       "--config", "config.yaml",
       "--snapshot", "snapshot.json",
       "--out", "result.json",
   ])
   result = json.loads(Path("result.json").read_text(encoding="utf-8"))
   print("exit code:", code)
   print("keys:", list(result))
   for label, value in zip(result["labels"], result["values"], strict=True):
       print(f"{label['text']:>5} {value:+.4f}")
   print("sum == grand - base:", round(sum(result["values"]), 9)
         == round(result["grand_value"] - result["base_value"], 9))

.. guide-result:: cli_explain

``--render token_text`` or ``token_bar`` with ``--png`` also saves the chart of
:doc:`visualization` (extra ``viz``).

Reanalyze
---------

``reanalyze`` rescores an archived run without the model; edit ``value_fn`` or
``normalizer`` first. The archive lives at ``explanation.archive.path``
(``./runs/{run_id}`` in the skeleton). The result has no snapshot, so labels carry
player ids only:

.. code-block:: python

   run_dir = Path("runs") / result["manifest"]["run_id"]
   rescored_config = EXAMPLE_CONFIG.replace(
       "normalizer: identity", "normalizer: abs_sum"
   )
   Path("abs_sum.yaml").write_text(rescored_config, encoding="utf-8")
   main([
       "reanalyze",
       "--config", "abs_sum.yaml",
       "--archive", str(run_dir),
       "--out", "rescored.json",
   ])
   rescored = json.loads(Path("rescored.json").read_text(encoding="utf-8"))
   print("backend calls:", rescored["metrics"]["executed"])
   print("abs_sum values:", [round(value, 4) for value in rescored["values"]])
   print("label:", rescored["labels"][0])

.. guide-result:: cli_reanalyze

Archives store text only, so ``embedding_cosine`` with ``encoder: model_states``
scores hash embeddings on reanalysis. The manifest's ``embedding_source`` says what
the explain run scored: ``none``, ``hash`` (text-derived vectors) or ``backend``
(transformers model embeddings, named by ``embedding_model``). Reanalyzing a
``backend`` run with an embedding value function logs a ``WARNING`` because values
will differ; ``--strict`` refuses it with exit code ``2``. A missing, unreadable or
older manifest or database also exits with ``2``.

Plugins
-------

``plugins`` lists every registered plugin, built-in or from entry points
(:doc:`extending`):

.. code-block:: python

   main(["plugins"])

.. guide-result:: cli_plugins

Notebook: :doc:`../notebooks/cli` runs every subcommand and shows each exit code.
