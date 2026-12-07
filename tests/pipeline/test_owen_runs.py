"""Owen runs through the runner: exact and sampled, archived and reanalyzed.

@see [[src/mllm_shap/estimation/estimands/owen.py]]
@see [[src/mllm_shap/estimation/permutation.py]]
"""

from pathlib import Path

import pytest

from mllm_shap import ExplainConfig, ExplainRunner
from mllm_shap.domain.conversation import ConversationSnapshot, Message, Turn
from mllm_shap.domain.enums import Role
from mllm_shap.errors import ConfigError

SNAPSHOT = ConversationSnapshot.from_turns((
    Turn(messages=(Message(role=Role.USER, text=" ".join(f"w{i}" for i in range(8))),)),
))


def _runner(tmp_path: Path, **explanation: object) -> ExplainRunner:
    return ExplainRunner(
        ExplainConfig.model_validate({
            "backend": {"kind": "mock", "model_id": "mock"},
            "generation": {"max_new_tokens": 4},
            "explanation": {
                "estimand": "owen",
                "absence_policy": "pad",
                "archive": {"path": str(tmp_path / "{run_id}")},
                **explanation,
            },
        })
    )


def test_exact_owen_run_is_efficient_and_reanalyzes(tmp_path: Path) -> None:
    runner = _runner(
        tmp_path,
        estimator="exact",
        budget={"fraction": 1.0},
        groups=[[0, 1, 2], [3, [4, 5]], [6, 7]],
    )
    first = runner.explain_sync(SNAPSHOT)
    result = first.result
    assert sum(result.values) == pytest.approx(
        result.grand_value - result.base_value, abs=1e-12
    )
    again = runner.reanalyze(tmp_path / first.run_id)
    assert again.result.values == pytest.approx(result.values, abs=1e-12)
    # The full table serves any grouping; a flat one gives the Shapley values.
    flat = _runner(
        tmp_path, estimator="exact", budget={"fraction": 1.0}, groups=list(range(8))
    ).reanalyze(tmp_path / first.run_id)
    shapley = _runner(
        tmp_path, estimand="shapley", estimator="exact", budget={"fraction": 1.0}
    ).reanalyze(tmp_path / first.run_id)
    assert flat.result.values == pytest.approx(shapley.result.values, abs=1e-12)


def test_sampled_owen_run_reports_errors_and_reanalyzes(tmp_path: Path) -> None:
    runner = _runner(
        tmp_path,
        estimator="permutation",
        budget={"evaluations": 200, "stop": {"max_ci_width": 10.0, "check_every": 20}},
        groups=[[0, 1, 2, 3, 4, 5, 6], 7],
        stderr=True,
    )
    first = runner.explain_sync(SNAPSHOT)
    # 256 grouped prefixes exceed the budget, so only the stopping rule ends early.
    assert first.metrics.requested < 200
    assert first.result.stderr is not None
    assert len(first.result.stderr) == 8
    again = runner.reanalyze(tmp_path / first.run_id)
    assert again.result.values == pytest.approx(first.result.values, abs=1e-12)
    assert again.result.stderr == pytest.approx(first.result.stderr, abs=1e-12)


def test_groups_must_match_the_players(tmp_path: Path) -> None:
    runner = _runner(tmp_path, estimator="permutation", groups=[[0, 1], [2, 3]])
    with pytest.raises(ConfigError, match="exactly once"):
        runner.explain_sync(SNAPSHOT)
