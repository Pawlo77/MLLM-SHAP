"""Every enabled community plugin of this vault is pinned by a committed manifest.

@see [[scripts/repo/install_obsidian_plugins.py]]
"""

import importlib.util

from tests.hooks._hookrun import ROOT


def test_every_enabled_repository_plugin_is_pinned() -> None:
    """Every enabled community plugin has a repository and a pinned manifest."""
    spec = importlib.util.spec_from_file_location(
        "install_obsidian_plugins",
        ROOT / "scripts" / "repo" / "install_obsidian_plugins.py",
    )
    assert spec is not None
    assert spec.loader is not None
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    for plugin in installer.enabled_plugins():
        assert plugin in installer.REPOSITORIES, plugin
        assert (ROOT / ".obsidian" / "plugins" / plugin / "manifest.json").is_file(), (
            plugin
        )
