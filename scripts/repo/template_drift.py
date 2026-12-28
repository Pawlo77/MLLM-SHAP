"""Report template-managed files that were edited in this repository.

Usage:
    python scripts/repo/template_drift.py [--copier "uvx --from copier==9.18.2 copier"]

Renders the template at the commit recorded in ``.copier-answers.yml`` into a temporary
directory (tasks skipped) and compares every rendered file with the repository's copy.
Exit 0: no drift; exit 1: lists the files that differ or are missing; exit 2: the render
failed. Edit the template instead, or move the change to a project-owned file.
Stdlib only.

@domain repo
"""

import argparse
import fnmatch
import shlex
import subprocess  # nosec B404 - argv from the committed answers file, no shell
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANSWERS = ".copier-answers.yml"
SKIP = {ANSWERS}
"""Rendered files that are bookkeeping, not content."""

OWNED = (
    "pyproject.toml",
    "Makefile",
    "AGENTS.md",
    "CLAUDE.md",
    "README.md",
    "LICENSE",
    ".gitignore",
    ".cursorignore",
    ".cursorindexingignore",
    "*.code-workspace",
    "CITATION.cff",
    "CONTRIBUTING.md",
    ".github/pull_request_template.md",
    ".github/dependabot.yaml",
    ".obsidian/**",
    "knowledge/**",
    "plans/**",
    ".remember/**",
    ".agents/rules/plans.mdc",
    "research/**",
    ".agents/rules/research-boundaries.mdc",
    ".agents/rules/latex-papers.mdc",
    ".agents/skills/paper-notes/reference.md",
    ".agents/skills/paper-notes/template.md",
    ".python-version",
    ".agents/skills/VENDORED.md",
    "src/**",
    "docs/**",
    "examples/**",
    "configs/**",
    "notebooks/**",
    "outputs/**",
    "report/**",
    "tests/conftest.py",
    "tests/test_*.py",
    "tests/benchmarks/**",
    ".github/workflows/test.yaml",
    ".github/workflows/deploy-docs.yaml",
    ".github/workflows/publish.yaml",
    ".agents/rules/benchmarks.mdc",
    ".agents/rules/examples.mdc",
    ".agents/rules/package-boundaries.mdc",
    ".agents/rules/experiment-boundaries.mdc",
    ".agents/rules/performance.mdc",
    ".agents/rules/python-quality.mdc",
)
"""Scaffold files the template writes once; they belong to the project afterwards.

Keep in step with ``_skip_if_exists`` in the template's ``copier.yml`` (kit CI checks).
"""

Renderer = Callable[[dict[str, str], Path], None]


def parse_answers(text: str) -> dict[str, str]:
    """Return the ``key: value`` pairs of a Copier answers file.

    A block list (``agent_tools:`` followed by ``- item`` lines) becomes the flow list
    ``[item, ...]``, which ``copier --data`` reads back as a list.
    """
    answers: dict[str, str] = {}
    key = ""
    for line in text.splitlines():
        if line.startswith("- ") and key:
            items = answers[key].strip("[]")
            answers[key] = f"[{items}{', ' if items else ''}{line[2:].strip()}]"
            continue
        if line.startswith("#") or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        answers[key] = value.strip("'\"") if value else "[]"
    return answers


def make_renderer(copier: list[str]) -> Renderer:
    """Return a renderer that runs ``copier copy`` at the recorded commit."""

    def render(answers: dict[str, str], dest: Path) -> None:
        data = [
            f"--data={key}={value}" for key, value in answers.items() if key[0] != "_"
        ]
        cmd = [*copier, "copy", "--trust", "--skip-tasks", "--defaults", "--quiet"]
        cmd += [
            f"--vcs-ref={answers['_commit']}",
            *data,
            answers["_src_path"],
            str(dest),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)  # nosec B603

    return render


def _owned(rel: str) -> bool:
    """Return whether a rendered path is a once-written scaffold file."""
    return any(fnmatch.fnmatch(rel, pat.replace("/**", "/*")) for pat in OWNED)


def drift(root: Path, rendered: Path) -> list[str]:
    """Return repository paths whose content differs from the rendered template."""
    found = []
    for path in sorted(rendered.rglob("*")):
        rel = path.relative_to(rendered).as_posix()
        if not path.is_file() or rel in SKIP or ".git/" in f"{rel}/" or _owned(rel):
            continue
        mine = root / rel
        if not mine.is_file():
            found.append(f"{rel} (missing)")
        elif mine.read_bytes() != path.read_bytes():
            found.append(rel)
    return found


def main(argv: list[str] | None = None, render: Renderer | None = None) -> int:
    """Print the drifted files; see the module docstring for the exit codes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--copier", default="uvx --from copier==9.18.2 copier")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    answers_file = args.root / ANSWERS
    if not answers_file.is_file():
        print(f"template_drift: no {ANSWERS}; this repository is not from the template")
        return 2
    answers = parse_answers(answers_file.read_text(encoding="utf-8"))
    render = render or make_renderer(shlex.split(args.copier))
    with tempfile.TemporaryDirectory() as tmp:
        try:
            render(answers, Path(tmp))
        except (subprocess.CalledProcessError, OSError, KeyError) as error:
            detail = getattr(error, "stderr", "") or error
            print(f"template_drift: render failed: {detail}", file=sys.stderr)
            return 2
        files = drift(args.root, Path(tmp))
    for name in files:
        print(f"drift: {name}")
    return 1 if files else 0


if __name__ == "__main__":
    raise SystemExit(main())
