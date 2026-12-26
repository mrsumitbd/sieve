"""
core/style.py

Detects which linters and formatters a cloned repository is configured to use.
No code execution required: this only looks for configuration.

A tool counts when the repository holds
1. one of the tool's own configuration files,
2. a section for it in a shared file (pyproject.toml, setup.cfg, tox.ini,
   package.json, a Maven or Gradle build file), or
3. a hook for it in the pre-commit configuration.

Only tools for the language of the run are considered. A tool that is just a
dependency, or is run without any configuration, is not detected.
"""

import json
import os
import re
import tomllib
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from sieve.core.extraction import EXTRACTION_SKIP_DIRS, TEST_DIR_NAMES

LINTER = "linter"
FORMATTER = "formatter"

# A finding: (tool, LINTER or FORMATTER)
Finding = tuple[str, str]

_ESLINT_FILES = (
    ".eslintrc", ".eslintrc.js", ".eslintrc.cjs", ".eslintrc.json", ".eslintrc.yaml", ".eslintrc.yml",
    *(f"eslint.config.{ext}" for ext in ("js", "mjs", "cjs", "ts", "mts", "cts")),
)
_PRETTIER_FILES = (
    ".prettierrc",
    *(f".prettierrc.{ext}" for ext in ("json", "json5", "yaml", "yml", "toml")),
    *(f"{stem}.{ext}" for stem in (".prettierrc", "prettier.config")
      for ext in ("js", "mjs", "cjs", "ts", "mts", "cts")),
)

# Files whose presence is enough, per language.
CONFIG_FILES: dict[str, dict[str, Finding]] = {
    "Python": {
        ".flake8": ("flake8", LINTER),
        **dict.fromkeys(("pylintrc", ".pylintrc", "pylintrc.toml", ".pylintrc.toml"), ("pylint", LINTER)),
        **dict.fromkeys((".pydocstyle", ".pydocstyle.ini", ".pydocstylerc", ".pydocstylerc.ini"),
                        ("pydocstyle", LINTER)),
        ".isort.cfg": ("isort", FORMATTER),
        ".style.yapf": ("yapf", FORMATTER),
    },
    "JavaScript": {
        **dict.fromkeys(_ESLINT_FILES, ("eslint", LINTER)),
        ".jshintrc": ("jshint", LINTER),
        **dict.fromkeys((".jscsrc", ".jscs.json"), ("jscs", LINTER)),
        **dict.fromkeys(("xo.config.js", "xo.config.ts"), ("xo", LINTER)),
        **dict.fromkeys((".oxlintrc.json", ".oxlintrc.jsonc", "oxlint.config.ts", "oxlint.config.mts"),
                        ("oxlint", LINTER)),
        **dict.fromkeys(_PRETTIER_FILES, ("prettier", FORMATTER)),
        **dict.fromkeys((".oxfmtrc.json", ".oxfmtrc.jsonc", "oxfmt.config.ts", "oxfmt.config.mts"),
                        ("oxfmt", FORMATTER)),
        **dict.fromkeys(("dprint.json", "dprint.jsonc", ".dprint.json", ".dprint.jsonc"),
                        ("dprint", FORMATTER)),
    },
    "Java": dict.fromkeys(("checkstyle.xml", ".checkstyle", "google_checks.xml", "sun_checks.xml"),
                          ("checkstyle", LINTER)),
    "C++": {
        ".clang-tidy": ("clang-tidy", LINTER),
        "CPPLINT.cfg": ("cpplint", LINTER),
        **dict.fromkeys(("uncrustify.cfg", ".uncrustify.cfg"), ("uncrustify", FORMATTER)),
        **dict.fromkeys((".astylerc", "_astylerc"), ("astyle", FORMATTER)),
    },
}

# pre-commit hook ids, per language.
PRE_COMMIT_HOOKS: dict[str, dict[str, Finding]] = {
    "Python": {
        **dict.fromkeys(("ruff", "ruff-check"), ("ruff", LINTER)),
        "ruff-format": ("ruff", FORMATTER),
        **{name: (name, LINTER) for name in ("flake8", "pylint", "pycodestyle", "pydocstyle")},
        **{name: (name, FORMATTER) for name in ("black", "isort", "yapf", "autopep8")},
        "black-jupyter": ("black", FORMATTER),
    },
    "JavaScript": {
        **{name: (name, LINTER) for name in ("eslint", "jshint", "standard", "xo", "oxlint")},
        "biome-lint": ("biome", LINTER),
        "biome-format": ("biome", FORMATTER),
        "prettier": ("prettier", FORMATTER),
    },
    "Java": {
        **{name: (name, LINTER) for name in ("checkstyle", "pmd", "spotbugs")},
        **dict.fromkeys(("google-java-format", "pretty-format-java"), ("google-java-format", FORMATTER)),
    },
    "C++": {
        **{name: (name, LINTER) for name in ("clang-tidy", "cpplint", "cppcheck")},
        **{name: (name, FORMATTER) for name in ("clang-format", "uncrustify")},
    },
}

# Tables of pyproject.toml ([tool.<name>]) and sections of setup.cfg and tox.ini.
# Ruff is handled separately, because its table can cover both kinds.
_PYPROJECT_TOOLS: dict[str, Finding] = {
    "flake8": ("flake8", LINTER),
    "pylint": ("pylint", LINTER),
    "pydocstyle": ("pydocstyle", LINTER),
    "black": ("black", FORMATTER),
    "isort": ("isort", FORMATTER),
    "yapf": ("yapf", FORMATTER),
    "autopep8": ("autopep8", FORMATTER),
}
_INI_SECTIONS: dict[str, Finding] = {
    "flake8": ("flake8", LINTER),
    "pylint": ("pylint", LINTER),
    "pycodestyle": ("pycodestyle", LINTER),
    "pep8": ("pycodestyle", LINTER),
    "pydocstyle": ("pydocstyle", LINTER),
    "isort": ("isort", FORMATTER),
    "tool:isort": ("isort", FORMATTER),
    "yapf": ("yapf", FORMATTER),
}

# Keys of package.json.
_PACKAGE_JSON_KEYS: dict[str, Finding] = {
    "eslintConfig": ("eslint", LINTER),
    "jshintConfig": ("jshint", LINTER),
    "jscsConfig": ("jscs", LINTER),
    "standard": ("standard", LINTER),
    "xo": ("xo", LINTER),
    "prettier": ("prettier", FORMATTER),
}

# Maven plugins by artifactId, and Gradle plugins by id.
_MAVEN_PLUGINS: dict[str, Finding] = {
    "maven-checkstyle-plugin": ("checkstyle", LINTER),
    "maven-pmd-plugin": ("pmd", LINTER),
    "spotbugs-maven-plugin": ("spotbugs", LINTER),
    "findbugs-maven-plugin": ("spotbugs", LINTER),
    "spotless-maven-plugin": ("spotless", FORMATTER),
    "fmt-maven-plugin": ("google-java-format", FORMATTER),
    "formatter-maven-plugin": ("formatter-maven-plugin", FORMATTER),
    "spring-javaformat-maven-plugin": ("spring-javaformat", FORMATTER),
}
_GRADLE_PLUGINS: dict[str, Finding] = {
    "checkstyle": ("checkstyle", LINTER),
    "pmd": ("pmd", LINTER),
    "findbugs": ("spotbugs", LINTER),
    "com.github.spotbugs": ("spotbugs", LINTER),
    "com.diffplug.spotless": ("spotless", FORMATTER),
    "com.diffplug.gradle.spotless": ("spotless", FORMATTER),
    "com.github.sherter.google-java-format": ("google-java-format", FORMATTER),
    "io.spring.javaformat": ("spring-javaformat", FORMATTER),
}
# Names a Gradle script can also use bare: as a block (`spotless {`), as a
# Kotlin plugin accessor on its own line, or as an alias from a version catalog.
_GRADLE_NAMES: dict[str, Finding] = {
    "checkstyle": ("checkstyle", LINTER),
    "pmd": ("pmd", LINTER),
    "spotbugs": ("spotbugs", LINTER),
    "spotless": ("spotless", FORMATTER),
}

_INI_SECTION = re.compile(r"^\[([^\]\n]+)\]", re.MULTILINE)
_XML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_ARTIFACT_ID = re.compile(r"<artifactId>\s*([\w.-]+)\s*</artifactId>")
# A // comment only at the start of a line, so that "https://" is left alone
_GRADLE_COMMENT = re.compile(r"/\*.*?\*/|^[ \t]*//[^\n]*", re.DOTALL | re.MULTILINE)
_GRADLE_PLUGIN_ID = re.compile(r"\b(?:id|plugin)\b[\s(:=]*['\"]([\w.-]+)['\"]")
_GRADLE_NAME = re.compile(r"^[ \t]*(\w+)[ \t]*(?:\{|$)", re.MULTILINE)
_GRADLE_ALIAS = re.compile(r"\balias\s*\(\s*libs\.plugins\.([\w.]+)")
_HOOK_ID = re.compile(r"(?:^[ \t]*(?:-[ \t]+)?|[{,][ \t]*)id:[ \t]*['\"]?([\w.-]+)", re.MULTILINE)
_CLANG_FORMAT_OFF = re.compile(r"^[ \t]*DisableFormat:[ \t]*true\b", re.MULTILINE | re.IGNORECASE)
# A string, or something JSONC allows and JSON does not (comment, trailing comma)
_JSONC_EXTRA = re.compile(r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*.*?\*/', re.DOTALL)
_JSONC_TRAILING_COMMA = re.compile(r'("(?:\\.|[^"\\])*")|,(?=\s*[}\]])', re.DOTALL)


@dataclass
class StyleToolsReport:
    linters: list[str] = field(default_factory=list)
    formatters: list[str] = field(default_factory=list)
    config_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "linter_present": bool(self.linters),
            "formatter_present": bool(self.formatters),
            "linters": self.linters,
            "formatters": self.formatters,
            "config_files": self.config_files,
        }


# ─── Shared files ─────────────────────────────────────────────────────────────

def _load_json(text: str) -> dict:
    """The object in a JSON file that may use comments and trailing commas; {} if it cannot be parsed."""
    text = _JSONC_EXTRA.sub(lambda m: m.group(1) or "", text)
    text = _JSONC_TRAILING_COMMA.sub(lambda m: m.group(1) or "", text)
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _load_toml(text: str) -> dict:
    """The contents of a TOML file; {} if it cannot be parsed."""
    try:
        return tomllib.loads(text)
    except (ValueError, RecursionError):
        return {}


def _ruff(settings: dict) -> set[Finding]:
    """Ruff lints by default; it is a formatter here only when its format settings are present."""
    return {("ruff", LINTER)} | ({("ruff", FORMATTER)} if "format" in settings else set())


def _from_pyproject(text: str) -> set[Finding]:
    tools = _load_toml(text).get("tool", {})
    if not isinstance(tools, dict):
        return set()
    found = {finding for name, finding in _PYPROJECT_TOOLS.items() if name in tools}
    if isinstance(tools.get("ruff"), dict):
        found |= _ruff(tools["ruff"])
    return found


def _from_ini(text: str) -> set[Finding]:
    found = set()
    for section in _INI_SECTION.findall(text):
        name = "pylint" if section.lower().startswith("pylint.") else section
        if name in _INI_SECTIONS:
            found.add(_INI_SECTIONS[name])
    return found


def _from_package_json(text: str) -> set[Finding]:
    data = _load_json(text)
    return {finding for key, finding in _PACKAGE_JSON_KEYS.items() if data.get(key) not in (None, False)}


def _from_biome(text: str) -> set[Finding]:
    """Biome lints and formats unless a part is turned off, for all languages or for JavaScript."""
    data = _load_json(text)
    found = set()
    for kind in (LINTER, FORMATTER):
        scopes = [data, data.get("javascript")]
        parts = [scope.get(kind) for scope in scopes if isinstance(scope, dict)]
        if not any(isinstance(part, dict) and part.get("enabled") is False for part in parts):
            found.add(("biome", kind))
    return found


def _from_pom(text: str) -> set[Finding]:
    artifacts = _ARTIFACT_ID.findall(_XML_COMMENT.sub("", text))
    return {_MAVEN_PLUGINS[name] for name in artifacts if name in _MAVEN_PLUGINS}


def _from_gradle(text: str) -> set[Finding]:
    text = _GRADLE_COMMENT.sub("", text)
    found = {_GRADLE_PLUGINS[name] for name in _GRADLE_PLUGIN_ID.findall(text) if name in _GRADLE_PLUGINS}
    names = set(_GRADLE_NAME.findall(text))
    for alias in _GRADLE_ALIAS.findall(text):
        names.update(alias.split("."))
    return found | {_GRADLE_NAMES[name] for name in names if name in _GRADLE_NAMES}


def _from_clang_format(text: str) -> set[Finding]:
    return set() if _CLANG_FORMAT_OFF.search(text) else {("clang-format", FORMATTER)}


def _from_pre_commit(text: str, language: str) -> set[Finding]:
    ids = set(_HOOK_ID.findall(text))
    found = {finding for name, finding in PRE_COMMIT_HOOKS.get(language, {}).items() if name in ids}
    if language == "JavaScript" and ids & {"biome-check", "biome-ci"}:   # these two do both
        found |= {("biome", LINTER), ("biome", FORMATTER)}
    return found


# Files that must be read, because their name alone does not settle it.
_READERS = {
    "Python": {
        "pyproject.toml": _from_pyproject,
        "setup.cfg": _from_ini,
        "tox.ini": _from_ini,
        "ruff.toml": lambda text: _ruff(_load_toml(text)),
        ".ruff.toml": lambda text: _ruff(_load_toml(text)),
    },
    "JavaScript": {
        "package.json": _from_package_json,
        **dict.fromkeys(("biome.json", "biome.jsonc", ".biome.json", ".biome.jsonc"), _from_biome),
    },
    "Java": {"pom.xml": _from_pom},
    "C++": dict.fromkeys((".clang-format", "_clang-format"), _from_clang_format),
}


def _findings(path: Path, language: str) -> set[Finding]:
    """What one file configures."""
    name = path.name
    if name in CONFIG_FILES.get(language, {}):
        return {CONFIG_FILES[language][name]} if path.is_file() else set()

    if name == ".pre-commit-config.yaml":
        read = partial(_from_pre_commit, language=language)
    elif language == "Java" and name.endswith((".gradle", ".gradle.kts")):
        read = _from_gradle
    else:
        read = _READERS.get(language, {}).get(name)

    if read is None or not path.is_file():
        return set()
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return set()
    return read(text)


# ─── Public API ───────────────────────────────────────────────────────────────

def detect_style_tools(repo_path: str, language: str) -> StyleToolsReport:
    """
    Find the linters and formatters a cloned repo is configured to use.

    The whole repository is searched, not only its root, except for hidden
    directories and those that extraction skips (EXTRACTION_SKIP_DIRS and
    TEST_DIR_NAMES): configuration there does not cover the extracted code.

    Args:
        repo_path: Absolute path to the cloned repository
        language: Programming language; only its tools are considered

    Returns:
        StyleToolsReport with sorted tool names and the files, relative to
        the repository root, that configure them
    """
    root = Path(repo_path)
    found: set[Finding] = set()
    config_files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if not d.startswith(".") and d not in EXTRACTION_SKIP_DIRS and d not in TEST_DIR_NAMES
        ]
        for name in filenames:
            path = Path(dirpath) / name
            findings = _findings(path, language)
            if findings:
                found |= findings
                config_files.append(path.relative_to(root).as_posix())

    return StyleToolsReport(
        linters=sorted(tool for tool, kind in found if kind == LINTER),
        formatters=sorted(tool for tool, kind in found if kind == FORMATTER),
        config_files=sorted(config_files),
    )
