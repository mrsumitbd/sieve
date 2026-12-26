"""
tests/test_extraction_jsx.py

contains_jsx says whether a JavaScript record holds JSX markup. It is read from
the parsed file, so text that only looks like markup does not count, and it is
None for every other language. JSX code itself is always kept, except in test
files.
"""

import json

import pytest

from sieve.core import extraction as ex
from sieve.core.export import export_dataset

BOTH = ["function", "class"]

SOURCE = """\
import React from 'react';

function Card({ title }) {
  return <div className="card">{title}</div>;
}

const Icon = () => <img src="a.png" />;

const Pair = () => (
  <>
    <Icon />
  </>
);

const List = ({ items }) => {
  return items.map((item) => <li key={item}>{item}</li>);
};

class Panel extends React.Component {
  size() {
    return this.props.size * 2;
  }

  render() {
    return <Card title="x" />;
  }
}

class Store {
  add(x) {
    return this.total + x;
  }
}

function html(name) {
  return '<div>' + name + '</div>';
}

const isTag = (s) => /<b>.*<\\/b>/.test(s);

// <Card /> is described here only.
function smaller(a, b) {
  return a < b && b > 0;
}
"""

EXPECTED = {
    "Card": True, "Icon": True, "Pair": True, "List": True,
    "Panel": True, "size": False, "render": True,
    "Store": False, "add": False, "html": False, "isTag": False, "smaller": False,
}


def flags(root, language="JavaScript"):
    funcs, classes = ex.extract_from_repo(str(root), language, "o/r", BOTH)
    found = {f.func_name: f.contains_jsx for f in funcs}
    found.update({c.class_name: c.contains_jsx for c in classes})
    return found


@pytest.mark.parametrize("name", ["app.js", "app.jsx"])
def test_the_flag_follows_the_code_not_the_extension(tmp_path, name):
    (tmp_path / name).write_text(SOURCE)
    assert flags(tmp_path) == EXPECTED


def test_neighbours_on_one_line_do_not_share_the_flag(tmp_path):
    (tmp_path / "a.js").write_text("function a() { return 1; } function b() { return <i/>; } function c() { return 2; }\n")
    assert flags(tmp_path) == {"a": False, "b": True, "c": False}


def test_a_file_without_markup_is_false_not_none(tmp_path):
    (tmp_path / "a.js").write_text("function a() { return 1; }\n")
    assert flags(tmp_path) == {"a": False}


@pytest.mark.parametrize("language,name,source", [
    ("Python", "a.py", "def a():\n    return '<b></b>'\n"),
    ("Java", "A.java", "class A { String a() { return \"<b></b>\"; } }\n"),
    ("C++", "a.cpp", "const char* a() { return \"<b></b>\"; }\n"),
])
def test_none_for_other_languages(tmp_path, language, name, source):
    (tmp_path / name).write_text(source)
    found = flags(tmp_path, language)
    assert found and set(found.values()) == {None}


@pytest.mark.parametrize("name", ["App.test.jsx", "App.spec.jsx"])
def test_jsx_test_files_are_left_out(tmp_path, name):
    (tmp_path / name).write_text(SOURCE)
    assert flags(tmp_path) == {}
    assert ex.count_repo_contents(str(tmp_path), "JavaScript", BOTH) == (0, 0)


def test_the_flag_is_exported(tmp_path):
    (tmp_path / "app.js").write_text(SOURCE)
    funcs, classes = ex.extract_from_repo(str(tmp_path), "JavaScript", "o/r", BOTH)
    export_dataset(functions=funcs, classes=classes, output_dir=str(tmp_path / "out"),
                   export_format="jsonl", config={}, repo_metadata_list=[])
    rows = [json.loads(line) for line in (tmp_path / "out" / "functions.jsonl").read_text().splitlines()]
    assert {r["func_name"]: r["contains_jsx"] for r in rows} == {
        f.func_name: EXPECTED[f.func_name] for f in funcs}
