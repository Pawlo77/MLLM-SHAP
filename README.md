<div align="center">
  <h1>mllm-shap</h1>
  <p><strong>Shapley-value attributions for conversational language models.</strong></p>
  <p>Explicit estimands (Shapley vs Banzhaf), reproducible run archives, pluggable backends (Hugging Face, LM Studio, OpenAI-compatible APIs).</p>
  <p>
    <a href="https://pypi.org/project/mllm-shap/"><img src="https://img.shields.io/pypi/v/mllm-shap.svg" alt="PyPI"></a>
    <a href="https://github.com/Pawlo77/MLLM-SHAP/actions/workflows/test.yaml"><img src="https://github.com/Pawlo77/MLLM-SHAP/actions/workflows/test.yaml/badge.svg" alt="Pytest"></a>
    <a href="https://github.com/Pawlo77/MLLM-SHAP/actions/workflows/prek.yaml"><img src="https://github.com/Pawlo77/MLLM-SHAP/actions/workflows/prek.yaml/badge.svg" alt="Prek Checks"></a>
    <a href="https://codecov.io/gh/Pawlo77/MLLM-SHAP"><img src="https://codecov.io/gh/Pawlo77/MLLM-SHAP/graph/badge.svg" alt="Codecov"></a>
    <a href="https://pypi.org/project/mllm-shap/"><img src="https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg" alt="Python 3.12-3.14"></a>
    <a href="https://pawlo77.github.io/MLLM-SHAP/"><img src="https://img.shields.io/badge/docs-GitHub%20Pages-blue" alt="Documentation"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License"></a>
  </p>
</div>

## Installation

```bash
pip install mllm-shap
```

Optional extras:

```bash
pip install "mllm-shap[transformers]"   # Hugging Face text backend
pip install "mllm-shap[lmstudio]"       # LM Studio SDK
pip install "mllm-shap[api]"            # OpenAI-compatible HTTP API
pip install "mllm-shap[viz]"            # matplotlib token charts
pip install "mllm-shap[proxy]"          # scikit-learn: the ProxySHAP estimator
pip install "mllm-shap[infill]"         # masked language model of the infill policy
pip install "mllm-shap[interactions]"   # shapiq: exact pairwise interactions
pip install "mllm-shap[audio]"          # audio decoding and alignment
pip install "mllm-shap[image]"          # image players and fills
pip install "mllm-shap[semantic]"       # sentence, BERTScore and NLI encoders
pip install "mllm-shap[audio-semantic]" # SpeechBERTScore encoder and recognizer
```

The core needs Python 3.12 or newer and no PyTorch; development uses [uv](https://docs.astral.sh/uv/).

## Why mllm-shap

- Shapley and Banzhaf are separate, labelled aggregators, and every result and archive records which one ran. Results report `base_value` and `grand_value`, so you can check efficiency: `sum(values) == v(N) - v(empty)`.
- One validated configuration, a run id derived from it and an archive of every generation: attributions can be recomputed with another value function without the model.
- Partitions, absence policies, estimators, value functions, backends and renderers are entry-point plugins. Exact, Monte Carlo, complementary, Neyman, Leverage SHAP, Kernel Banzhaf and ProxySHAP estimators ship built in.

## Quickstart

```python
import math

from mllm_shap import (
    ConversationSnapshot,
    ExplainConfig,
    ExplainRunner,
    Message,
    Role,
    Turn,
)

snapshot = ConversationSnapshot.from_turns((
    Turn(messages=(Message(role=Role.USER, text="refund my order"),)),
))
config = ExplainConfig.model_validate({
    "backend": {"kind": "mock", "model_id": "stub"},
    "explanation": {"estimator": "exact", "value_fn": "tfidf_cosine"},
})
result = ExplainRunner(config).explain_sync(snapshot).result

print(result.values)  # one attribution per token
print(result.base_value)  # v(empty): payoff of the fully masked prompt
print(result.grand_value)  # v(N): payoff of the full prompt
# Efficiency: Shapley values sum to v(N) - v(empty).
assert math.isclose(sum(result.values), result.grand_value - result.base_value)
```

The `mock` backend needs no model; set `backend.kind` to `transformers`, `lmstudio` or `api` for a real one. Runs are archived under `./runs/{run_id}`; a second identical run raises `ArchiveExistsError` unless `explanation.archive.on_exists` is `overwrite` or `archive.path` is `""`.

### Command line

The same run without Python, JSON in and out (`--render token_bar --png out.png` also saves a chart):

```bash
echo '{"turns": [{"messages": [{"role": "user", "text": "refund my order"}]}]}' > snapshot.json
mllm-shap config --example > config.yaml
mllm-shap explain --config config.yaml --snapshot snapshot.json --out result.json
mllm-shap reanalyze --config config.yaml --archive runs/<run_id>   # rescore, no model calls
mllm-shap plugins
```

See the [command-line guide](https://pawlo77.github.io/MLLM-SHAP/guides/cli.html).

## Documentation

[pawlo77.github.io/MLLM-SHAP](https://pawlo77.github.io/MLLM-SHAP/):

- [Getting started](https://pawlo77.github.io/MLLM-SHAP/guides/getting_started.html)
- [How a run works](https://pawlo77.github.io/MLLM-SHAP/guides/pipeline.html)
- [Configuration](https://pawlo77.github.io/MLLM-SHAP/guides/config.html)
- [Choosing an estimator](https://pawlo77.github.io/MLLM-SHAP/guides/choosing_an_estimator.html)
- [Backends](https://pawlo77.github.io/MLLM-SHAP/guides/backends.html)
- [Extending](https://pawlo77.github.io/MLLM-SHAP/guides/extending.html)
- [Theory](https://pawlo77.github.io/MLLM-SHAP/theory/shapley_values.html)
- [API reference](https://pawlo77.github.io/MLLM-SHAP/api.html)

## Examples, vault and development

- Notebooks: [`examples/`](examples/README.md), also in the [docs](https://pawlo77.github.io/MLLM-SHAP/examples.html).
- Architecture, decisions, known issues and papers: the Obsidian vault in [`knowledge/`](knowledge/mllm-shap.md).
- Development and pull requests: [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Citing

If you use mllm-shap in research, please cite [`CITATION.cff`](CITATION.cff); GitHub's "Cite this repository" button renders it as APA or BibTeX. BibTeX and method references: [Citing](https://pawlo77.github.io/MLLM-SHAP/citing.html).

## License

Apache License 2.0. See [LICENSE](LICENSE).

Copyright 2026 Paweł Pozorski.
