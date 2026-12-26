"""
core/ai_config.py

Detects configuration files of AI coding tools in a cloned repository, such as
CLAUDE.md, AGENTS.md, .cursorrules, .cursor/ or .github/copilot-instructions.md.
No code execution required: only names are checked, no file is read.

This says that the repository is set up for such a tool at the cloned commit.
It does not say that any of its code was written with one, and a repository
without these files may still have used one.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from sieve.core.extraction import EXTRACTION_SKIP_DIRS, TEST_DIR_NAMES

# Names are compared exactly, including upper and lower case: the tools look for
# these spellings, and a file called agents.md is often ordinary documentation.

# Files that count in any directory. AGENTS.md and .agents/ are conventions
# shared by many tools, so they are reported as "agents.md", not as one tool.
CONFIG_FILES: dict[str, str] = {
    "AGENTS.md": "agents.md",
    "AGENTS.override.md": "codex",
    "CLAUDE.md": "claude-code",
    "GEMINI.md": "gemini",
    ".cursorrules": "cursor",
    ".windsurfrules": "windsurf",
    ".clinerules": "cline",
    ".roorules": "roo-code",
    ".aider.conf.yml": "aider",
}

# Directories that count wherever they are.
CONFIG_DIRS: dict[str, str] = {
    ".agents": "agents.md",
    ".claude": "claude-code",
    ".codex": "codex",
    ".cursor": "cursor",
    ".gemini": "gemini",
    ".windsurf": "windsurf",
    ".devin": "devin",
    ".clinerules": "cline",
    ".cline": "cline",
    ".roo": "roo-code",
    ".kiro": "kiro",
    ".junie": "junie",
}

# GitHub Copilot reads these from the .github directory at the repository root.
COPILOT = "github-copilot"
COPILOT_FILES = frozenset({"copilot-instructions.md"})
COPILOT_DIRS = frozenset({"instructions", "agents", "skills"})


@dataclass
class AIToolConfigReport:
    tools: list[str] = field(default_factory=list)
    config_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ai_tool_config_present": bool(self.config_files),
            "tools": self.tools,
            "config_files": self.config_files,
        }


def detect_ai_tool_config(repo_path: str) -> AIToolConfigReport:
    """
    Find the configuration files of AI coding tools in a cloned repo.

    The whole repository is searched, not only its root, except for the
    directories that extraction skips (EXTRACTION_SKIP_DIRS and TEST_DIR_NAMES)
    and hidden directories other than .github at the root.

    Args:
        repo_path: Absolute path to the cloned repository

    Returns:
        AIToolConfigReport with sorted tool names and the paths found, relative
        to the repository root. A directory is listed once, ending in "/",
        without the files inside it.
    """
    root = Path(repo_path)
    found: dict[str, str] = {}   # path -> tool
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath).relative_to(root)
        in_github = here == Path(".github")

        kept = []
        for name in dirnames:
            tool = COPILOT if in_github and name in COPILOT_DIRS else CONFIG_DIRS.get(name)
            if tool:
                found[(here / name).as_posix() + "/"] = tool
            elif name in EXTRACTION_SKIP_DIRS or name in TEST_DIR_NAMES:
                continue
            elif not name.startswith(".") or (name == ".github" and here == Path(".")):
                kept.append(name)
        dirnames[:] = kept

        for name in filenames:
            tool = COPILOT if in_github and name in COPILOT_FILES else CONFIG_FILES.get(name)
            if tool and (Path(dirpath) / name).is_file():   # not a broken link
                found[(here / name).as_posix()] = tool

    return AIToolConfigReport(tools=sorted(set(found.values())), config_files=sorted(found))
