"""MVP sign-off: pipeline-level invariants only, for text and image input
and spoken answers.

Unit-level checks live next to their modules (domain imports, scheduler, archive,
API backend); this file keeps what only the full pipeline can show.

@see [[src/mllm_shap/pipeline/runner.py]]
"""

import importlib
from pathlib import Path

import pytest

import mllm_shap
from mllm_shap import ExplainConfig, ExplainRunner
from mllm_shap.domain.conversation import (
    ConversationSnapshot,
    ImagePart,
    Message,
    TextPart,
    Turn,
)
from mllm_shap.domain.enums import Role

SQUARES = Path(__file__).parents[1] / "examples" / "colour_squares.png"
"""Six coloured squares, one in each cell of a 3 by 2 grid."""

MODALITIES = ("text", "image", "spoken")
"""Runs of the pipeline checks: four words, a six-cell grid over an image, or four
words answered in speech."""


def _snapshot(modality: str) -> ConversationSnapshot:
    if modality == "image":
        pytest.importorskip("PIL")
        message = Message(
            role=Role.USER, content=(TextPart("colours?"), ImagePart(SQUARES))
        )
    else:
        message = Message(role=Role.USER, text="alpha beta gamma delta")
    return ConversationSnapshot.from_turns((Turn(messages=(message,)),))


def _config(modality: str, archive_path: str = "") -> ExplainConfig:
    image, spoken = modality == "image", modality == "spoken"
    if spoken:
        pytest.importorskip("soundfile")
    kinds = {"text": "mock", "image": "mock_image", "spoken": "mock_media_out"}
    return ExplainConfig.model_validate({
        "backend": {"kind": kinds[modality], "model_id": "stub"},
        "generation": {
            "max_new_tokens": 8,
            "temperature": 0.0,
            "output": "audio" if spoken else "text",
        },
        "explanation": {
            "estimator": "exact",
            "value_fn": "media_agreement" if spoken else "tfidf_cosine",
            "absence_policy": "pad",
            "players": "image_grid" if image else "tokens",
            "plugin_options": {"image_grid": {"rows": 2, "cols": 3}} if image else {},
            "budget": {"fraction": 1.0},
            "archive": {"path": archive_path, "flush_every": 1},
        },
    })


def test_every_public_export_resolves() -> None:
    """Each name in ``mllm_shap.__all__`` imports, lazy viz exports included."""
    module = importlib.import_module("mllm_shap")
    missing = [name for name in mllm_shap.__all__ if not hasattr(module, name)]
    assert missing == []


@pytest.mark.parametrize("modality", MODALITIES)
def test_exact_explain_is_efficient(modality: str) -> None:
    """Exact Shapley through ExplainRunner sums to v(N) - v(empty)."""
    output = ExplainRunner(_config(modality)).explain_sync(_snapshot(modality))

    assert len(output.result.values) == (6 if modality == "image" else 4)
    assert sum(output.result.values) == pytest.approx(
        output.result.grand_value - output.result.base_value, abs=1e-9
    )


@pytest.mark.parametrize("modality", MODALITIES)
def test_archive_and_reanalyze_round_trip(modality: str, tmp_path: Path) -> None:
    """Reanalyze of an archived exact run reproduces explain without generation."""
    archive_template = str(tmp_path / "{run_id}")
    runner = ExplainRunner(_config(modality, archive_template))
    explained = runner.explain_sync(_snapshot(modality))

    reanalyzed = runner.reanalyze(tmp_path / explained.run_id)

    assert reanalyzed.metrics.executed == 0
    assert reanalyzed.result.values == pytest.approx(explained.result.values)
    assert reanalyzed.result.grand_value == pytest.approx(explained.result.grand_value)
    assert reanalyzed.result.base_value == pytest.approx(explained.result.base_value)
