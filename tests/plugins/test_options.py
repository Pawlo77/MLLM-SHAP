"""Tests for plugin option lookup.

@see [[src/mllm_shap/plugins/options.py]]
"""

import pytest

from mllm_shap.plugins import PluginGroup, default_registry
from mllm_shap.plugins.options import plugin_option_values

POLICIES = PluginGroup.ABSENCE_POLICIES
"""Group of the plugins whose options the coalition key hashes."""


@pytest.mark.parametrize(
    ("name", "options", "changed"),
    [
        ("pad", {}, {}),
        ("pad", {"pad": {"placeholder": "[MASK]"}}, {}),
        (
            "pad",
            {"absence_policies/pad": {"placeholder": "<x>"}},
            {"placeholder": "<x>"},
        ),
        # Explicit argmax fills keep the coalition keys of earlier runs.
        ("infill", {"infill": {"temperature": 0.0, "seed": 0}}, {}),
    ],
)
def test_excluded_defaults_drop_values_equal_to_the_default(
    name: str, options: dict[str, dict[str, object]], changed: dict[str, object]
) -> None:
    registry = default_registry()
    assert (
        plugin_option_values(registry, options, POLICIES, name, exclude_defaults=True)
        == changed
    )
