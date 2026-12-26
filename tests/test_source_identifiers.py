"""
tests/test_source_identifiers.py

commit_swhid and blob_sha identify where a record comes from without GitHub:
the Software Heritage ID of the cloned commit, and the Git blob hash of the
record's source file. The hash is the one Git stores for the file at
commit_sha, which is not always the hash of the bytes on disk: a checkout can
convert line endings.

The repositories here are real Git repositories cloned from a local path, so
nothing touches the network.
"""

import hashlib
import json
import os
import subprocess
from datetime import date
from unittest.mock import patch

import pytest

from sieve import pipeline
from sieve.config import SIEVEConfig
from sieve.core.discovery import RepoMetadata
from sieve.core.export import export_dataset

PY = "def top():\n    return 1\n\n\nclass Box:\n    def size(self):\n        return 2\n"


def _git(cwd, *args):
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
         "-c", "core.autocrlf=false", *args],
        cwd=cwd, check=True, capture_output=True,
    )
    return done.stdout.decode().strip()


def _blob_hash(content: bytes) -> str:
    """Git's hash of a file, computed without Git."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


@pytest.fixture
def origin(tmp_path):
    """An empty Git repository; _commit adds files to it."""
    path = tmp_path / "origin"
    path.mkdir()
    _git(path, "init", "-q")
    return path


def _commit(origin, files=None):
    for name, content in (files or {}).items():
        path = origin / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    _git(origin, "add", "-A")
    _git(origin, "commit", "-q", "-m", "c")
    return _git(origin, "rev-parse", "HEAD")


def _process(origin, language="Python", **caps):
    """Run the pipeline's per-repository step on a clone of origin."""
    def clone(_name, target):
        _git(origin.parent, "clone", "-q", "--depth", "1", origin.as_uri(), target)
        return True

    config = SIEVEConfig(language=language, start_date=date(2024, 1, 1), end_date=date(2025, 1, 1))
    meta = RepoMetadata(
        full_name="o/r", url="https://github.com/o/r",
        stars=1, contributors=1, last_commit_date="2024-06-01", default_branch="main",
        license_spdx="MIT", language=language, collected_at="2024-06-02T00:00:00Z", topics=[],
    )
    with patch("sieve.pipeline._clone_repo", side_effect=clone):
        functions, classes, processed = pipeline._process_repo(meta, config, None, **caps)
    assert processed is not None
    return functions + classes


def test_every_record_names_its_commit_and_its_file(origin):
    other = PY.replace("top", "other")
    sha = _commit(origin, {"a.py": PY.encode(), "pkg/b.py": other.encode()})
    records = _process(origin)
    assert len(records) == 6
    assert {r.commit_sha for r in records} == {sha}
    assert {r.commit_swhid for r in records} == {f"swh:1:rev:{sha}"}
    assert {r.file_path: r.blob_sha for r in records} == {
        "a.py": _blob_hash(PY.encode()), "pkg/b.py": _blob_hash(other.encode())}


def test_the_hash_is_of_the_stored_file_when_checkout_converts_line_endings(origin):
    stored = PY.encode()
    _commit(origin, {".gitattributes": b"*.py text eol=crlf\n", "a.py": stored})
    records = _process(origin)
    # The offsets show that the file on disk did have the longer line endings.
    assert max(r.end_byte for r in records) > len(stored)
    assert {r.blob_sha for r in records} == {_blob_hash(stored)}


@pytest.mark.parametrize("name", ["with space.py", "caf\u00e9.py", "\u4f60\u597d/a.py"])
def test_file_names_that_git_would_quote(origin, name):
    _commit(origin, {name: PY.encode()})
    records = _process(origin)
    assert {r.file_path for r in records} == {name}
    assert {r.blob_sha for r in records} == {_blob_hash(PY.encode())}


def test_a_symbolic_link_gets_the_hash_of_the_file_it_points_to(origin):
    (origin / "link.py").symlink_to(os.path.join("pkg", "a.py"))
    _commit(origin, {"pkg/a.py": PY.encode()})
    records = _process(origin)
    assert {r.file_path for r in records} == {"link.py", "pkg/a.py"}
    assert {r.blob_sha for r in records} == {_blob_hash(PY.encode())}


def test_a_link_out_of_the_repository_has_no_hash(origin, tmp_path):
    (tmp_path / "outside.py").write_text(PY)
    (origin / "link.py").symlink_to(tmp_path / "outside.py")
    sha = _commit(origin)
    records = _process(origin)
    assert records
    assert {(r.commit_sha, r.blob_sha) for r in records} == {(sha, None)}


@pytest.mark.parametrize("language,name,source", [
    ("Java", "A.java", "class A { int a() { return 1; } }\n"),
    ("JavaScript", "a.js", "class A { a() { return 1; } }\n"),
    ("C++", "a.cpp", "class A { int a() { return 1; } };\n"),
])
def test_the_other_languages(origin, language, name, source):
    sha = _commit(origin, {name: source.encode()})
    records = _process(origin, language)
    assert len(records) == 2
    assert {(r.commit_swhid, r.blob_sha) for r in records} == {
        (f"swh:1:rev:{sha}", _blob_hash(source.encode()))}


def test_capped_records_are_identified_too(origin):
    _commit(origin, {"a.py": PY.encode()})
    records = _process(origin, func_cap=1, class_cap=0)
    assert [r.blob_sha for r in records] == [_blob_hash(PY.encode())]


def test_an_unreadable_commit_leaves_all_three_empty(origin):
    _commit(origin, {"a.py": PY.encode()})
    with patch("sieve.pipeline._read_commit_sha", return_value=None):
        records = _process(origin)
    assert records
    assert {(r.commit_sha, r.commit_swhid, r.blob_sha) for r in records} == {(None, None, None)}


def test_a_failed_file_listing_leaves_only_the_hash_empty(origin):
    sha = _commit(origin, {"a.py": PY.encode()})
    with patch("sieve.pipeline._read_blob_shas", return_value={}):
        records = _process(origin)
    assert records
    assert {(r.commit_sha, r.commit_swhid, r.blob_sha) for r in records} == {
        (sha, f"swh:1:rev:{sha}", None)}


def test_the_readers_report_failure_as_nothing(tmp_path):
    missing = str(tmp_path / "missing")
    assert pipeline._read_commit_sha(missing) is None
    assert pipeline._read_blob_shas(missing, "0" * 40) == {}


def test_both_fields_are_exported(origin, tmp_path):
    pl = pytest.importorskip("polars")
    sha = _commit(origin, {"a.py": PY.encode()})
    functions = [r for r in _process(origin) if hasattr(r, "func_name")]
    out = tmp_path / "out"
    export_dataset(functions=functions, classes=[], output_dir=str(out), export_format="both",
                   config={}, repo_metadata_list=[])
    expected = [(f"swh:1:rev:{sha}", _blob_hash(PY.encode()))] * len(functions)
    rows = [json.loads(line) for line in (out / "functions.jsonl").read_text().splitlines()]
    assert [(r["commit_swhid"], r["blob_sha"]) for r in rows] == expected
    assert pl.read_parquet(out / "functions.parquet").select("commit_swhid", "blob_sha").rows() == expected
