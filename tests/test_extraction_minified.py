"""
tests/test_extraction_minified.py

JavaScript that a tool generated is left out of the corpus: minified files and
bundles, recognised by name or by content. The rules apply to JavaScript only.
The files that were left out are counted in the manifest.

BUNDLES holds the parts of real bundler output that identify it. Each was made
by running the tool on a three-file project and then shortened; the project's
own function ``twice`` is in all of them, so a bundle that gets through shows up
as a record.
"""

import json
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest

from sieve.config import SIEVEConfig
from sieve.core import extraction as ex
from sieve.core.discovery import RepoMetadata
from sieve.pipeline import run_pipeline

BOTH = ["function", "class"]
PLAIN = "function twice(x) {\n  return x * 2;\n}\n"

BUNDLES = {
    "webpack 5 entry": (
        "/******/ (() => { // webpackBootstrap\n"
        "/******/ \tvar __webpack_modules__ = ([\n/* 0 */,\n/* 1 */\n/***/ ((module) => {\n\n"
        + PLAIN +
        "module.exports = { twice: twice };\n\n/***/ })\n/******/ \t]);\n/******/ })()\n;\n"
    ),
    "webpack UMD library": (
        "(function webpackUniversalModuleDefinition(root, factory) {\n"
        "\troot[\"lib\"] = factory();\n})(this, () => {\n"
        "return /******/ (() => { // webpackBootstrap\n"
        + PLAIN +
        "/******/ })()\n;\n});\n"
    ),
    "webpack loader function": (
        "(function(modules) {\n"
        "/******/ \t// The require function\n"
        "/******/ \tfunction __webpack_require__(moduleId) {\n"
        "/******/ \t\treturn modules[moduleId];\n/******/ \t}\n"
        "})([function(module, exports) {\n" + PLAIN + "}]);\n"
    ),
    "webpack 3 chunk": (
        "webpackJsonp([0],{\n\n/***/ 2:\n"
        "/***/ (function(module, __webpack_exports__, __webpack_require__) {\n\n"
        + PLAIN + "\n/***/ })\n\n});\n"
    ),
    "webpack 4 chunk": (
        "(window[\"webpackJsonp\"] = window[\"webpackJsonp\"] || []).push([[0],{\n\n"
        "/***/ \"./src/lazy.js\":\n"
        "/***/ (function(module, __webpack_exports__, __webpack_require__) {\n\n"
        + PLAIN + "\n/***/ })\n\n}]);\n"
    ),
    "webpack 5 chunk": (
        "\"use strict\";\n"
        "(Array.isArray(self[\"webpackChunkapp\"]) ? self[\"webpackChunkapp\"] : "
        "(self[\"webpackChunkapp\"] = [])).push([[1],{\n\n/***/ 2\n"
        "(__unused_webpack_module, __webpack_exports__, __webpack_require__) {\n\n"
        + PLAIN + "\n/***/ }\n\n}]);\n"
    ),
    "webpack chunk for Node": (
        "exports.ids = [0];\nexports.modules = {\n\n/***/ \"./src/lazy.js\":\n"
        "/***/ (function(module, __webpack_exports__, __webpack_require__) {\n\n"
        + PLAIN + "\n/***/ })\n\n};\n"
    ),
    "Browserify": (
        "(function(){function r(e,n,t){function o(i,f){if(!n[i]){if(!e[i]){"
        "var c=\"function\"==typeof require&&require;if(!f&&c)return c(i,!0);}"
        "var p=n[i]={exports:{}};e[i][0].call(p.exports,o,p,p.exports)}return n[i].exports}"
        "for(var i=0;i<t.length;i++)o(t[i]);return o}return r})()"
        "({1:[function(require,module,exports){\n"
        + PLAIN + "\n},{}]},{},[1]);\n"
    ),
    "Parcel": (
        "// modules are defined as an array\n// [ module function, map of requires ]\n//\n"
        "parcelRequire = (function (modules, cache, entry, globalName) {\n  return modules;\n"
        "})({\"a.js\":[function(require,module,exports) {\n" + PLAIN + "},{}]},{},[\"a.js\"], null)\n"
    ),
    "esbuild": (
        "(() => {\n  var __getOwnPropNames = Object.getOwnPropertyNames;\n"
        "  var __commonJS = (cb, mod) => function __require() {\n    return mod.exports;\n  };\n"
        + PLAIN + "})();\n"
    ),
    "Rolldown": (
        "var __commonJSMin = (cb, mod) => () => (mod || cb((mod = { exports: {} }).exports, mod), mod.exports);\n"
        "const a = __commonJSMin((exports, module) => {\n" + PLAIN + "});\n"
    ),
}

# Hand-written code that mentions a bundler or looks a little like its output.
HAND_WRITTEN = {
    "webpack config": (
        "// webpackBootstrap is added by webpack itself\n"
        "module.exports = {\n  output: { chunkLoadingGlobal: 'webpackChunkapp', library: 'webpackJsonp' },\n};\n"
    ),
    "reads __webpack_require__": (
        "const load = typeof __webpack_require__ === 'function' ? __non_webpack_require__ : require;\n"
        "if (load === __webpack_require__) load('a');\n"
    ),
    "generates a loader": (
        "const lines = [\n  'function __webpack_require__(moduleId) {',\n"
        "  \"/******/ (() => { // webpackBootstrap\",\n];\n"
    ),
    "browserify build script": "const browserify = require('browserify');\nbrowserify('a.js').bundle();\n",
    "exports ids": "exports.ids = [1, 2];\nexports.names = {};\n",
    "comment about modules": "// modules are defined as an array of paths\nconst modules = [];\n",
    "ordinary nested functions": "function a(b, c) {\n  if (!b[c]) {\n    if (!c[b]) { return 1; }\n  }\n}\n",
}

LONG_STRING = '"' + "x" * 3000 + '"'
LONG_LINE_FILES = {
    "Python": ("data.py", f"DATA = {LONG_STRING}\n\n\ndef twice(x):\n    return x * 2\n"),
    "Java": ("Data.java", f"class Data {{\n  String s = {LONG_STRING};\n  int twice(int x) {{ return x * 2; }}\n}}\n"),
    "C++": ("data.cpp", f"const char* s = {LONG_STRING};\nint twice(int x) {{ return x * 2; }}\n"),
}


def write(root: Path, rel: str, text: str) -> None:
    path = Path(root) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def names(root: Path, language: str = "JavaScript") -> list[str]:
    """Extracted function names, after checking that Pass 1 counts the same records."""
    funcs, classes = ex.extract_from_repo(str(root), language, "o/r", BOTH)
    assert ex.count_repo_contents(str(root), language, BOTH) == (len(funcs), len(classes))
    return [f.func_name for f in funcs]


class TestBundles:
    @pytest.mark.parametrize("ext", [".js", ".jsx"])
    @pytest.mark.parametrize("tool", BUNDLES)
    def test_unminified_bundle_is_skipped_by_both_passes(self, tmp_path, tool, ext):
        write(tmp_path, f"public/app{ext}", BUNDLES[tool])
        assert names(tmp_path) == []

    @pytest.mark.parametrize("tool", BUNDLES)
    def test_the_fixtures_are_not_caught_by_line_length(self, tool):
        assert not ex._looks_minified_js(BUNDLES[tool])

    @pytest.mark.parametrize("tool", BUNDLES)
    def test_windows_line_endings_make_no_difference(self, tmp_path, tool):
        (tmp_path / "app.js").write_bytes(BUNDLES[tool].replace("\n", "\r\n").encode())
        assert names(tmp_path) == []

    @pytest.mark.parametrize("what", HAND_WRITTEN)
    def test_hand_written_code_about_bundlers_is_kept(self, tmp_path, what):
        write(tmp_path, "src/app.js", HAND_WRITTEN[what] + PLAIN)
        assert "twice" in names(tmp_path)


class TestNames:
    @pytest.mark.parametrize("name", ["app.min.js", "app.bundle.js", "App.Bundle.js"])
    def test_skipped_by_name(self, tmp_path, name):
        write(tmp_path, f"lib/{name}", PLAIN)
        assert names(tmp_path) == []

    @pytest.mark.parametrize("name", ["bundle.js", "minify.js", "min.js", "buildBundle.js", "bundle/index.js"])
    def test_similar_names_are_kept(self, tmp_path, name):
        write(tmp_path, f"src/{name}", PLAIN)
        assert names(tmp_path) == ["twice"]


class TestOtherLanguages:
    @pytest.mark.parametrize("language", LONG_LINE_FILES)
    def test_a_long_line_does_not_drop_the_file(self, tmp_path, language):
        name, text = LONG_LINE_FILES[language]
        write(tmp_path, name, text)
        assert "twice" in names(tmp_path, language)
        assert ex.count_minified_files(str(tmp_path), language) == 0


def javascript_tree() -> dict[str, str]:
    """Four generated files that count, and others that are left out for another reason or kept."""
    return {
        "src/app.js": PLAIN,
        "lib/a.min.js": PLAIN,
        "lib/b.bundle.js": PLAIN,
        "public/long.js": "var a=1;" * 200 + "\n",
        "public/main.js": BUNDLES["webpack 5 entry"],
        "dist/c.min.js": PLAIN,                             # in a skipped directory
        "tests/d.min.js": PLAIN,                            # in a test directory
        "src/bundle.test.js": BUNDLES["Browserify"],        # a test file
    }


class TestCount:
    def test_counts_by_name_and_by_content(self, tmp_path):
        for rel, text in javascript_tree().items():
            write(tmp_path, rel, text)
        assert ex.count_minified_files(str(tmp_path), "JavaScript") == 4
        assert ex.count_skipped_files(str(tmp_path), "JavaScript") == 1
        assert names(tmp_path) == ["twice"]

    def test_zero_without_generated_files(self, tmp_path):
        write(tmp_path, "src/app.js", PLAIN)
        assert ex.count_minified_files(str(tmp_path), "JavaScript") == 0

    def test_manifest_has_the_count_per_repo_and_in_total(self, tmp_path):
        trees = {
            "o/one": javascript_tree(),
            "o/two": {"src/app.js": PLAIN, "x.min.js": PLAIN},
            "o/three": {"src/app.js": PLAIN},
        }

        def fake_discover(**kwargs):
            for name in trees:
                yield RepoMetadata(
                    full_name=name, url=f"https://github.com/{name}", stars=100, contributors=5,
                    last_commit_date="2024-01-01T00:00:00", default_branch="main", license_spdx="MIT",
                    language="JavaScript", collected_at="2024-06-01T00:00:00+00:00", topics=[],
                )

        def fake_clone(repo_full_name, target_dir):
            for rel, text in trees[repo_full_name].items():
                write(Path(target_dir), rel, text)
            return True

        config = SIEVEConfig(language="JavaScript", start_date=date(2024, 1, 1), end_date=date(2024, 12, 31),
                             output_dir=str(tmp_path / "out"), github_token="unused")
        with patch("sieve.pipeline.discover_repos", side_effect=fake_discover), \
             patch("sieve.pipeline._fetch_quota", return_value=None), \
             patch("sieve.pipeline._clone_repo", side_effect=fake_clone), \
             patch("sieve.pipeline.time.sleep"):
            run_pipeline(config)

        manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
        assert manifest["extraction"]["minified_files_skipped"] == 5
        assert manifest["extraction"]["files_skipped"] == 1
        per_repo = {r["full_name"]: r["extraction_minified_files_skipped"] for r in manifest["repos"]}
        assert per_repo == {"o/one": 4, "o/two": 1, "o/three": 0}
