"""Tests for estimand domain types.

@see [[src/mllm_shap/domain/estimands.py]]
"""

import pytest

from mllm_shap.domain.estimands import Estimand, estimand_to_wire


def test_estimand_values_are_stable_strings() -> None:
    """Enum members serialize to the config and manifest wire values."""
    assert Estimand.SHAPLEY.value == "shapley"
    assert Estimand.BANZHAF.value == "banzhaf"
    assert Estimand.OWEN.value == "owen"


def test_estimand_from_value_round_trip() -> None:
    """Wire values map back to enum members."""
    assert Estimand("shapley") is Estimand.SHAPLEY
    assert Estimand("banzhaf") is Estimand.BANZHAF


def test_estimand_rejects_unknown_value() -> None:
    """Unknown wire values raise a lookup error."""
    with pytest.raises(ValueError, match="not a valid"):
        Estimand("marginal")


def test_estimand_to_wire_matches_enum_values() -> None:
    """Wire serialization preserves estimand labels."""
    assert estimand_to_wire(Estimand.SHAPLEY) == "shapley"
    assert estimand_to_wire(Estimand.BANZHAF) == "banzhaf"


@pytest.mark.parametrize("estimand", list(Estimand))
def test_every_estimand_has_its_wire_value(estimand: Estimand) -> None:
    """Every member serializes to its own value."""
    assert estimand_to_wire(estimand) == estimand.value


def test_estimand_to_wire_refuses_a_non_member() -> None:
    """A value outside the enum reaches the unreachable branch and raises."""
    with pytest.raises(AssertionError, match="unsupported estimand"):
        estimand_to_wire("marginal")  # type: ignore[arg-type]
