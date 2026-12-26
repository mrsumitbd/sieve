"""
tests/test_style_tools.py

detect_style_tools reports which linters and formatters a repository is
configured to use for the language of the run. It reads configuration only: a
tool that is merely a dependency, or mentioned in a comment, does not count.
"""

import json

import pytest

from sieve.core.style import detect_style_tools


def _write(root, files):
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


def _detect(root, language, files):
    """(linters, formatters) found in a repository holding these files."""
    _write(root, files)
    report = detect_style_tools(str(root), language)
    return report.linters, report.formatters


NONE = ([], [])


# ─── Python ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name,content,expected", [
    ("ruff.toml", "line-length = 100\n", (["ruff"], [])),
    (".ruff.toml", "[lint]\nselect = ['E']\n[format]\nquote-style = 'single'\n", (["ruff"], ["ruff"])),
    ("pyproject.toml", "[tool.ruff.lint]\nselect = ['E']\n", (["ruff"], [])),
    ("pyproject.toml", "[tool.ruff.format]\nquote-style = 'single'\n", (["ruff"], ["ruff"])),
    ("pyproject.toml", "[tool.black]\nline-length = 88\n[tool.isort]\nprofile = 'black'\n",
     ([], ["black", "isort"])),
    ("pyproject.toml", "[tool.black]\n", ([], ["black"])),
    ("pyproject.toml", "[tool]\nyapf = {based_on_style = 'pep8'}\n", ([], ["yapf"])),
    ("pyproject.toml", "[tool.pylint.main]\njobs = 2\n", (["pylint"], [])),
    (".flake8", "[flake8]\nmax-line-length = 100\n", (["flake8"], [])),
    ("setup.cfg", "[metadata]\nname = x\n\n[flake8]\nignore = E501\n", (["flake8"], [])),
    ("tox.ini", "[pycodestyle]\nmax-line-length = 100\n", (["pycodestyle"], [])),
    ("setup.cfg", "[pylint.MESSAGES CONTROL]\ndisable = all\n", (["pylint"], [])),
    ("setup.cfg", "[tool:isort]\nprofile = black\n", ([], ["isort"])),
    (".pylintrc", "[MASTER]\n", (["pylint"], [])),
    (".style.yapf", "[style]\n", ([], ["yapf"])),
])
def test_python_configuration(tmp_path, name, content, expected):
    assert _detect(tmp_path, "Python", {name: content}) == expected


@pytest.mark.parametrize("name,content", [
    ("pyproject.toml", "[project]\nname = 'x'\ndependencies = ['black', 'ruff']\n"),
    ("pyproject.toml", "# [tool.black]\n[tool.poetry]\nname = 'x'\n"),
    ("pyproject.toml", "[tool.mypy]\nstrict = true\n"),
    ("pyproject.toml", "[tool.black\nbroken"),
    ("setup.cfg", "[metadata]\ndescription = flake8 plugin\n# [flake8]\n"),
    ("tox.ini", "[testenv:flake8]\ncommands = flake8 src\n"),
    ("requirements-dev.txt", "black\nflake8\n"),
    (".editorconfig", "[*.py]\nindent_size = 4\n"),
])
def test_python_files_that_configure_nothing(tmp_path, name, content):
    assert _detect(tmp_path, "Python", {name: content}) == NONE


# ─── JavaScript ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name,content,expected", [
    (".eslintrc", "{}", (["eslint"], [])),
    (".eslintrc.json", "{}", (["eslint"], [])),
    ("eslint.config.mjs", "export default [];\n", (["eslint"], [])),
    (".jshintrc", "{}", (["jshint"], [])),
    (".prettierrc", "", ([], ["prettier"])),
    ("prettier.config.cjs", "module.exports = {};\n", ([], ["prettier"])),
    ("package.json", json.dumps({"eslintConfig": {"root": True}, "prettier": "@acme/style"}),
     (["eslint"], ["prettier"])),
    ("package.json", json.dumps({"standard": {"globals": []}}), (["standard"], [])),
    ("package.json", json.dumps({"xo": {"space": True}}), (["xo"], [])),
    ("biome.json", "{}", (["biome"], ["biome"])),
    ("biome.jsonc", '{\n  // ours, see https://biomejs.dev\n  "formatter": {"enabled": false,},\n}',
     (["biome"], [])),
    ("biome.json", '{"linter": {"enabled": false}}', ([], ["biome"])),
    ("biome.json", '{"javascript": {"formatter": {"enabled": false}}}', (["biome"], [])),
    ("biome.json", '{"json": {"formatter": {"enabled": false}}}', (["biome"], ["biome"])),
    ("biome.json", "not json", (["biome"], ["biome"])),
    (".oxlintrc.json", "{}", (["oxlint"], [])),
])
def test_javascript_configuration(tmp_path, name, content, expected):
    assert _detect(tmp_path, "JavaScript", {name: content}) == expected


@pytest.mark.parametrize("name,content", [
    ("package.json", json.dumps({"devDependencies": {"eslint": "9", "prettier": "3"},
                                 "scripts": {"lint": "eslint ."}})),
    ("package.json", "{broken"),
    ("package.json", "[]"),
    (".prettierignore", "dist\n"),
    (".eslintignore", "dist\n"),
])
def test_javascript_files_that_configure_nothing(tmp_path, name, content):
    assert _detect(tmp_path, "JavaScript", {name: content}) == NONE


# ─── Java ─────────────────────────────────────────────────────────────────────

def _pom(artifact):
    return f"<project><build><plugins><plugin>\n<artifactId>{artifact}</artifactId>\n</plugin></plugins></build></project>"


@pytest.mark.parametrize("name,content,expected", [
    ("config/checkstyle/checkstyle.xml", "<module/>", (["checkstyle"], [])),
    ("pom.xml", _pom("maven-checkstyle-plugin"), (["checkstyle"], [])),
    ("pom.xml", _pom("maven-pmd-plugin"), (["pmd"], [])),
    ("pom.xml", _pom("spotbugs-maven-plugin"), (["spotbugs"], [])),
    ("pom.xml", _pom("spotless-maven-plugin"), ([], ["spotless"])),
    ("pom.xml", _pom("fmt-maven-plugin"), ([], ["google-java-format"])),
    ("build.gradle", "apply plugin: 'checkstyle'\n", (["checkstyle"], [])),
    ("build.gradle", "plugins {\n  id 'pmd'\n  id 'com.diffplug.spotless' version '6.0.0'\n}\n",
     (["pmd"], ["spotless"])),
    ("build.gradle.kts", 'plugins {\n  checkstyle\n  id("com.github.spotbugs") version "6.0"\n}\n',
     (["checkstyle", "spotbugs"], [])),
    ("app/build.gradle.kts", "plugins {\n  alias(libs.plugins.spotless)\n}\n", ([], ["spotless"])),
    ("gradle/quality.gradle", "spotless {\n  java { googleJavaFormat() }\n}\n", ([], ["spotless"])),
])
def test_java_configuration(tmp_path, name, content, expected):
    assert _detect(tmp_path, "Java", {name: content}) == expected


@pytest.mark.parametrize("name,content", [
    ("pom.xml", "<project><!-- " + _pom("maven-checkstyle-plugin") + " --></project>"),
    ("pom.xml", "<project><name>checkstyle</name></project>"),
    ("build.gradle", "// apply plugin: 'checkstyle'\n/*\nspotless {\n}\n*/\n"),
    ("build.gradle", "dependencies { implementation 'com.puppycrawl.tools:checkstyle:10.0' }\n"),
])
def test_java_files_that_configure_nothing(tmp_path, name, content):
    assert _detect(tmp_path, "Java", {name: content}) == NONE


# ─── C++ ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name,content,expected", [
    (".clang-format", "BasedOnStyle: Google\n", ([], ["clang-format"])),
    ("_clang-format", "BasedOnStyle: Google\n", ([], ["clang-format"])),
    (".clang-format", "DisableFormat: true\n", NONE),
    (".clang-tidy", "Checks: '*'\n", (["clang-tidy"], [])),
    ("CPPLINT.cfg", "linelength=100\n", (["cpplint"], [])),
    ("uncrustify.cfg", "", ([], ["uncrustify"])),
    (".astylerc", "", ([], ["astyle"])),
])
def test_cpp_configuration(tmp_path, name, content, expected):
    assert _detect(tmp_path, "C++", {name: content}) == expected


# ─── pre-commit ───────────────────────────────────────────────────────────────

_HOOKS = """\
repos:
  - repo: https://github.com/psf/black
    rev: 24.1.0
    hooks:
      - id: black
      # - id: flake8
      - {id: ruff-check, args: [--fix]}
      - id: 'ruff-format'
  - repo: local
    hooks:
      - name: format
        id: clang-format
      - id: eslint
"""


@pytest.mark.parametrize("language,expected", [
    ("Python", (["ruff"], ["black", "ruff"])),
    ("JavaScript", (["eslint"], [])),
    ("C++", ([], ["clang-format"])),
    ("Java", NONE),
])
def test_pre_commit_hooks_count_for_their_language(tmp_path, language, expected):
    assert _detect(tmp_path, language, {".pre-commit-config.yaml": _HOOKS}) == expected


@pytest.mark.parametrize("hook,expected", [
    ("biome-check", (["biome"], ["biome"])), ("biome-lint", (["biome"], [])), ("biome-format", ([], ["biome"])),
])
def test_biome_hooks(tmp_path, hook, expected):
    assert _detect(tmp_path, "JavaScript", {".pre-commit-config.yaml": f"hooks:\n- id: {hook}\n"}) == expected


# ─── Scope and report ─────────────────────────────────────────────────────────

def test_tools_of_other_languages_are_ignored(tmp_path):
    assert _detect(tmp_path, "Python", {".eslintrc": "{}", ".clang-format": "", "checkstyle.xml": ""}) == NONE


@pytest.mark.parametrize("directory", [
    "node_modules/x", "vendor/x", "third_party", "build", "tests/fixtures", "src/__tests__", ".hidden",
])
def test_directories_that_are_not_searched(tmp_path, directory):
    assert _detect(tmp_path, "JavaScript", {f"{directory}/.eslintrc": "{}"}) == NONE


def test_names_above_the_repository_do_not_matter(tmp_path):
    root = tmp_path / "tests" / "vendor"
    assert _detect(root, "JavaScript", {".eslintrc": "{}"}) == (["eslint"], [])


def test_the_report_lists_each_tool_once_and_every_file(tmp_path):
    _write(tmp_path, {
        "packages/b/.eslintrc": "{}", "packages/a/.eslintrc": "{}", ".prettierrc": "{}",
        "package.json": '{"name": "x"}',
    })
    assert detect_style_tools(str(tmp_path), "JavaScript").to_dict() == {
        "linter_present": True,
        "formatter_present": True,
        "linters": ["eslint"],
        "formatters": ["prettier"],
        "config_files": [".prettierrc", "packages/a/.eslintrc", "packages/b/.eslintrc"],
    }


def test_an_empty_repository(tmp_path):
    assert detect_style_tools(str(tmp_path), "Python").to_dict() == {
        "linter_present": False, "formatter_present": False,
        "linters": [], "formatters": [], "config_files": [],
    }


def test_a_broken_link_and_a_directory_are_not_configuration(tmp_path):
    (tmp_path / ".prettierrc").symlink_to(tmp_path / "missing")
    (tmp_path / ".eslintrc").mkdir()
    assert _detect(tmp_path, "JavaScript", {}) == NONE


def test_a_file_that_is_not_utf8_is_still_read(tmp_path):
    (tmp_path / "setup.cfg").write_bytes(b"# caf\xe9\n[flake8]\n")
    assert _detect(tmp_path, "Python", {}) == (["flake8"], [])
