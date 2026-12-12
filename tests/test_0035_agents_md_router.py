"""The agent guidance enters through AGENTS.md, and CLAUDE.md only imports it.

AGENTS.md at the repository root is the router every assistant reads first: the
hard constraints and the rulings a session needs before it knows where to look,
with everything else one link away. It has a size budget, because a router that
regrows becomes a manual nobody reads (#725 cut it to 8.3 KB; it had regrown to
13.1 KB by #1320). Claude Code reads CLAUDE.md, not AGENTS.md, so each CLAUDE.md
is an import of its sibling AGENTS.md and holds no guidance of its own: two
copies of the same text drift apart.
"""
import os
import pathlib
import re

import pytest

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

ROOT = pathlib.Path(__file__).resolve().parent.parent
ROUTER = ROOT / "AGENTS.md"

# The root router's budget in bytes: #725's 8.3 KB router.
ROUTER_BUDGET = 8500

# Directories that hold no guidance of ours: version control, environments,
# build output and caches.
_PRUNE = {".git", ".pixi", "build", "_build", "node_modules", "__pycache__",
          ".pytest_cache", "publications"}

# A CLAUDE.md is the import line, optionally followed by one line saying why.
_IMPORT = "@AGENTS.md"
_REASON_MAX = 200


def _guidance_files(name):
    found = []
    for directory, subdirectories, files in os.walk(ROOT):
        subdirectories[:] = [d for d in subdirectories if d not in _PRUNE]
        if name in files:
            found.append(pathlib.Path(directory) / name)
    return sorted(found)


def test_the_root_router_exists_within_its_budget():
    assert ROUTER.is_file(), "AGENTS.md is missing at the repository root"
    size = ROUTER.stat().st_size
    assert size <= ROUTER_BUDGET, (
        f"AGENTS.md is {size} bytes, over its {ROUTER_BUDGET}-byte budget: move "
        "detail to its governing document under docs/ and leave a one-line link")


def test_the_root_claude_md_exists():
    assert (ROOT / "CLAUDE.md").is_file(), "CLAUDE.md is missing at the repository root"


@pytest.mark.parametrize("claude", _guidance_files("CLAUDE.md"),
                         ids=lambda p: str(p.relative_to(ROOT)))
def test_every_claude_md_imports_its_sibling_agents_md(claude):
    lines = [line.rstrip() for line in claude.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line]
    where = claude.relative_to(ROOT)
    assert lines and lines[0] == _IMPORT, (
        f"{where} must start with the line {_IMPORT!r}, the import of its sibling AGENTS.md")
    assert len(lines) <= 2, (
        f"{where} holds guidance of its own ({len(lines)} lines); it is only the import "
        "and one line saying why. Put the text in the sibling AGENTS.md")
    if len(lines) == 2:
        reason = lines[1]
        assert not reason.startswith(("@", "#")) and len(reason) <= _REASON_MAX, (
            f"{where}: the second line is one plain sentence saying why, not {reason!r}")
    assert (claude.parent / "AGENTS.md").is_file(), (
        f"{where} imports AGENTS.md, but there is none beside it")


@pytest.mark.parametrize("agents", _guidance_files("AGENTS.md"),
                         ids=lambda p: str(p.relative_to(ROOT)))
def test_every_agents_md_has_a_claude_md_beside_it(agents):
    assert (agents.parent / "CLAUDE.md").is_file(), (
        f"{agents.relative_to(ROOT)} has no CLAUDE.md beside it, so Claude Code never reads it")


@pytest.mark.parametrize("agents", _guidance_files("AGENTS.md"),
                         ids=lambda p: str(p.relative_to(ROOT)))
def test_every_link_in_an_agents_md_resolves(agents):
    text = agents.read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text)
    missing = [t for t in targets
               if not t.startswith(("http://", "https://", "mailto:"))
               and not (agents.parent / t).exists()]
    assert not missing, f"{agents.relative_to(ROOT)} links to missing files: {missing}"
