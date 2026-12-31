"""Spoken answers of the best coalitions below the full answer.

@see [[src/mllm_shap/viz/media.py]]
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("soundfile")

from mllm_shap import ExplainConfig, ExplainRunner
from mllm_shap.domain.conversation import ConversationSnapshot, Message, Turn
from mllm_shap.domain.enums import Role
from mllm_shap.runtime.archive import RunArchive
from mllm_shap.value.media import MediaAgreementValue
from mllm_shap.viz import plot_output_media


def test_the_full_answer_stands_above_the_best_coalitions(tmp_path: Path) -> None:
    snapshot = ConversationSnapshot.from_turns((
        Turn(messages=(Message(role=Role.USER, text="say hello to"),)),
    ))
    config = ExplainConfig.model_validate({
        "backend": {"kind": "mock_media_out", "model_id": "stub"},
        "generation": {"output": "audio"},
        "explanation": {
            "estimator": "exact",
            "value_fn": "media_agreement",
            "archive": {"path": str(tmp_path / "run")},
        },
    })
    ExplainRunner(config).explain_sync(snapshot)
    score = MediaAgreementValue().score
    with RunArchive.load(tmp_path / "run") as archive:
        figure = plot_output_media(archive.history_lazy(), score, top_k=2)
        partial = [r for r in archive.history_lazy() if r.generation_text == "say"]
        with pytest.raises(ValueError, match="full input"):
            plot_output_media(partial, score)

    titles = [axis.get_title(loc="left") for axis in figure.axes]
    # Tones: say 12 samples, hello 20, to 8.
    assert titles == ["full input", "110: 32", "011: 28"]
    voiced = [np.count_nonzero(a.get_lines()[0].get_ydata()) for a in figure.axes]
    assert voiced == [40, 32, 28]
    assert figure.axes[-1].get_xlabel() == "time (s)"
