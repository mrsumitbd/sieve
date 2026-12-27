"""
tests/test_ai_config.py

detect_ai_tool_config reports the configuration files of AI coding tools in a
repository, by name only. The last test follows the result to the manifest and
the run summary, with GitHub mocked and a local directory as the clone.
"""

import json
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest

from sieve.config import SIEVEConfig
from sieve.core.ai_config import detect_ai_tool_config
from sieve.core.discovery import RepoMetadata
from sieve.pipeline import run_pipeline


def _write(root, names):
    for name in names:
        path = Path(root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("def f():\n    return 1\n" if name.endswith(".py") else "x\n")


def _detect(root, *names):
    """(tools, config_files) found in a repository holding these files."""
    _write(root, names)
    report = detect_ai_tool_config(str(root))
    return report.tools, report.config_files


NONE = ([], [])


@pytest.mark.parametrize("name,tool", [
    ("AGENTS.md", "agents.md"),
    ("AGENTS.override.md", "codex"),
    ("CLAUDE.md", "claude-code"),
    ("GEMINI.md", "gemini"),
    (".cursorrules", "cursor"),
    (".windsurfrules", "windsurf"),
    (".clinerules", "cline"),
    (".roorules", "roo-code"),
    (".aider.conf.yml", "aider"),
    (".github/copilot-instructions.md", "github-copilot"),
    ("packages/a/AGENTS.md", "agents.md"),
])
def test_a_configuration_file(tmp_path, name, tool):
    assert _detect(tmp_path, name, "a.py") == ([tool], [name])


@pytest.mark.parametrize("directory,tool", [
    (".agents", "agents.md"),
    (".claude", "claude-code"),
    (".codex", "codex"),
    (".cursor", "cursor"),
    (".gemini", "gemini"),
    (".windsurf", "windsurf"),
    (".devin", "devin"),
    (".clinerules", "cline"),
    (".cline", "cline"),
    (".roo", "roo-code"),
    (".kiro", "kiro"),
    (".junie", "junie"),
    (".github/instructions", "github-copilot"),
    (".github/agents", "github-copilot"),
    (".github/skills", "github-copilot"),
    ("packages/a/.cursor", "cursor"),
])
def test_a_configuration_directory_is_listed_once(tmp_path, directory, tool):
    # AGENTS.md inside it is part of the directory, not a second finding
    names = [f"{directory}/rules/a.md", f"{directory}/b.md", f"{directory}/AGENTS.md"]
    assert _detect(tmp_path, *names) == ([tool], [f"{directory}/"])


@pytest.mark.parametrize("name", [
    "README.md", ".github/workflows/ci.yml", ".editorconfig",
    # Other spellings are not what the tools look for
    "agents.md", "docs/claude.md", "CLAUDE.md.txt", "cursor/rules/a.md",
    # Copilot reads these only under .github at the root
    "copilot-instructions.md", "docs/copilot-instructions.md", "instructions/a.md", "agents/a.py",
    "packages/a/.github/copilot-instructions.md", ".github/docs/copilot-instructions.md",
])
def test_names_that_do_not_count(tmp_path, name):
    assert _detect(tmp_path, name) == NONE


@pytest.mark.parametrize("directory", [
    "node_modules/x", "vendor/x", "third_party", "build", "tests/fixtures", "src/__tests__", ".hidden",
])
def test_directories_that_are_not_searched(tmp_path, directory):
    assert _detect(tmp_path, f"{directory}/CLAUDE.md", f"{directory}/.cursor/rules/a.mdc") == NONE


def test_names_above_the_repository_do_not_matter(tmp_path):
    assert _detect(tmp_path / "tests" / ".cursor", "CLAUDE.md") == (["claude-code"], ["CLAUDE.md"])


def test_the_report_lists_each_tool_once_and_every_path(tmp_path):
    _write(tmp_path, ["pkg/CLAUDE.md", "CLAUDE.md", ".claude/settings.json", ".cursor/rules/a.mdc"])
    assert detect_ai_tool_config(str(tmp_path)).to_dict() == {
        "ai_tool_config_present": True,
        "tools": ["claude-code", "cursor"],
        "config_files": [".claude/", ".cursor/", "CLAUDE.md", "pkg/CLAUDE.md"],
    }


def test_an_empty_repository(tmp_path):
    assert detect_ai_tool_config(str(tmp_path)).to_dict() == {
        "ai_tool_config_present": False, "tools": [], "config_files": [],
    }


def test_links(tmp_path):
    # Linking one file to the other is common; a link to nothing does not count
    _write(tmp_path, ["AGENTS.md"])
    (tmp_path / "CLAUDE.md").symlink_to("AGENTS.md")
    (tmp_path / "GEMINI.md").symlink_to("missing")
    assert _detect(tmp_path) == (["agents.md", "claude-code"], ["AGENTS.md", "CLAUDE.md"])


def test_a_directory_with_the_name_of_a_file_does_not_count(tmp_path):
    (tmp_path / "CLAUDE.md").mkdir()
    assert _detect(tmp_path) == NONE


@pytest.mark.parametrize("names,expected", [
    ([".github/copilot-instructions.md"], {
        "ai_tool_config_present": True, "tools": ["github-copilot"],
        "config_files": [".github/copilot-instructions.md"],
    }),
    ([], {"ai_tool_config_present": False, "tools": [], "config_files": []}),
])
def test_the_manifest_and_the_summary_carry_the_result(tmp_path, names, expected):
    meta = RepoMetadata(
        full_name="o/r", url="https://github.com/o/r", stars=10, contributors=3,
        last_commit_date="2024-05-01T00:00:00+00:00", default_branch="main", license_spdx=None,
        language="Python", collected_at="2025-01-01T00:00:00+00:00", topics=[],
    )

    def clone(_name, target):
        _write(target, ["a.py", *names])
        return True

    config = SIEVEConfig(language="Python", start_date=date(2024, 1, 1), end_date=date(2025, 1, 1),
                         output_dir=str(tmp_path / "out"))
    with patch("sieve.pipeline.discover_repos", return_value=iter([meta])), \
         patch("sieve.pipeline._fetch_quota", return_value=None), \
         patch("sieve.pipeline._clone_repo", side_effect=clone):
        summary = run_pipeline(config)

    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    (entry,) = manifest["repos"]
    assert entry["ai_tool_config"] == expected
    (stats,) = summary["repo_stats"]
    assert stats["ai_tool_config_present"] is expected["ai_tool_config_present"]
    # The repository is recorded, not dropped
    assert manifest["summary"]["total_functions"] == 1
