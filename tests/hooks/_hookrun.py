"""Helpers to run the shared agent hook scripts in tests.

@domain tests
"""

import importlib.util
import json
import os
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
HOOKS = ROOT / "scripts" / "hooks"

CURSOR = {"cursor_version": "2.5", "conversation_id": "c1"}
CLAUDE = {"session_id": "s1", "hook_event_name": "PreToolUse"}

HAVE_TOOLS = shutil.which("bash") is not None and shutil.which("jq") is not None


def load_script(name: str) -> ModuleType:
    """Import ``scripts/repo/<name>.py`` without installing it as a package."""
    path = ROOT / "scripts" / "repo" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_hook(
    script: Path, payload: Mapping[str, object], cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Run ``script`` with ``payload`` as JSON on stdin."""
    return subprocess.run(
        ["bash", str(script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        cwd=cwd or ROOT,
        timeout=120,
        check=False,
    )


def git(cwd: Path, *args: str) -> None:
    """Run a quiet git command in ``cwd``."""
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
    )


def scratch_repo(tmp: Path) -> Path:
    """Create a git repo under ``tmp`` holding a copy of the hook scripts."""
    repo = tmp / "repo"
    (repo / "scripts" / "hooks").mkdir(parents=True)
    (repo / "scripts" / "repo").mkdir()
    for f in HOOKS.glob("*.sh"):
        shutil.copy2(f, repo / "scripts" / "hooks" / f.name)
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "demo-kit"\nversion = "9.8.7"\n\n'
        '[tool.agent-kit]\nname = "demo-kit"\n',
        encoding="utf-8",
    )
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "chore: base")
    return repo
