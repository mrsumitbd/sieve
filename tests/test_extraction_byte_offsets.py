"""
tests/test_extraction_byte_offsets.py

start_byte and end_byte locate a record in its source file: the file's bytes
[start_byte:end_byte], read as SIEVE reads them, are the record's source text
before its indentation is normalized. The offsets count bytes of the file on
disk, so they must survive everything that reading the file as text changes:
multi-byte characters, a byte order mark, CRLF and CR line endings, and bytes
that are not valid UTF-8.
"""

import json
from pathlib import Path

import pytest

from sieve.core import extraction as ex
from sieve.core.export import export_dataset

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "walk"
SAMPLES = {
    "Python": "sample.py",
    "Java": "Sample.java",
    "JavaScript": "sample.js",
    "C++": "sample.cpp",
}

# One small file per language: (file name, source, {record name: exact text}).
# Non-ASCII text comes before and inside the definitions, so character offsets
# and byte offsets differ.
FILES = {
    "Python": (
        "a.py",
        "# caf\u00e9 \u4f60\u597d\n"
        "@wraps\n"
        "def top(a):\n"
        "    return '\u00e9'\n"
        "\n"
        "class Box:\n"
        "    @property\n"
        "    def size(self):\n"
        "        return 1\n",
        {
            "top": "@wraps\ndef top(a):\n    return '\u00e9'",
            "Box": "class Box:\n    @property\n    def size(self):\n        return 1",
            "size": "@property\n    def size(self):\n        return 1",
        },
    ),
    "Java": (
        "A.java",
        "// caf\u00e9 \u4f60\u597d\n"
        "class Box {\n"
        "    Box() { }\n"
        "    /** Size. */\n"
        "    @Override\n"
        "    int size() {\n"
        "        return \"\u00e9\".length();\n"
        "    }\n"
        "}\n",
        {
            "size": "@Override\n    int size() {\n        return \"\u00e9\".length();\n    }",
        },
    ),
    "JavaScript": (
        "a.js",
        "// caf\u00e9 \u4f60\u597d\n"
        "export const twice = (x) => {\n"
        "  return '\u00e9' + x;\n"
        "};\n"
        "class Box {\n"
        "  size() { return 1; }\n"
        "}\n"
        "function last() { return 2; }\n",
        {
            "twice": "const twice = (x) => {\n  return '\u00e9' + x;\n};",
            "Box": "class Box {\n  size() { return 1; }\n}",
            "size": "size() { return 1; }",
            "last": "function last() { return 2; }",
        },
    ),
    "C++": (
        "a.cpp",
        "// caf\u00e9 \u4f60\u597d\n"
        "class Box {\n"
        "public:\n"
        "    int size() { return 1; }\n"
        "};\n"
        "template <typename T>\n"
        "T same(T v) {\n"
        "    return v; // \u00e9\n"
        "}\n",
        {
            "Box": "class Box {\npublic:\n    int size() { return 1; }\n}",
            "size": "int size() { return 1; }",
            "same": "T same(T v) {\n    return v; // \u00e9\n}",
        },
    ),
}

# How the same text can be stored on disk.
STORED_AS = {
    "lf": lambda text: text.encode("utf-8"),
    "crlf": lambda text: text.replace("\n", "\r\n").encode("utf-8"),
    "cr": lambda text: text.replace("\n", "\r").encode("utf-8"),
    "mixed-line-endings": lambda text: text.replace("\n", "\r\n", 2).encode("utf-8"),
    "byte-order-mark": lambda text: b"\xef\xbb\xbf" + text.encode("utf-8"),
    "byte-order-mark-crlf": lambda text: b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode("utf-8"),
    "latin-1": lambda text: text.replace("\u4f60\u597d", "\u00fc\u00df").encode("latin-1"),
    "latin-1-crlf": lambda text: (
        text.replace("\u4f60\u597d", "\u00fc\u00df").replace("\n", "\r\n").encode("latin-1")),
}


def _extract(tmp_path, language, name, raw):
    path = tmp_path / name
    path.write_bytes(raw)
    functions, classes = ex.extract_from_file(str(path), language, "o/r", relative_path=name)
    return functions + classes


def _name(record):
    return record.func_name if isinstance(record, ex.FunctionRecord) else record.class_name


def _as_read(raw):
    """Bytes as SIEVE reads them: UTF-8 with replacement characters and \\n line endings."""
    return raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


def _assert_slices_match(records, raw):
    assert records
    for record in records:
        assert 0 <= record.start_byte < record.end_byte <= len(raw)
        text = _as_read(raw[record.start_byte:record.end_byte])
        assert ex._clean_indentation(text) == record.source_code, _name(record)


class TestSlicingTheFile:
    @pytest.mark.parametrize("language", sorted(FILES))
    def test_the_slice_is_the_exact_text_of_the_definition(self, language, tmp_path):
        name, source, expected = FILES[language]
        raw = source.encode("utf-8")
        found = {_name(r): raw[r.start_byte:r.end_byte].decode("utf-8")
                 for r in _extract(tmp_path, language, name, raw)}
        assert {k: found[k] for k in expected} == expected

    @pytest.mark.parametrize("stored_as", sorted(STORED_AS))
    @pytest.mark.parametrize("language", sorted(FILES))
    def test_offsets_count_bytes_of_the_file_on_disk(self, language, stored_as, tmp_path):
        name, source, expected = FILES[language]
        raw = STORED_AS[stored_as](source)
        records = _extract(tmp_path, language, name, raw)
        assert set(expected) <= {_name(r) for r in records}
        _assert_slices_match(records, raw)

    @pytest.mark.parametrize("stored_as", sorted(STORED_AS))
    @pytest.mark.parametrize("language", sorted(SAMPLES))
    def test_every_record_of_the_rich_samples(self, language, stored_as, tmp_path):
        source = (FIXTURE_DIR / SAMPLES[language]).read_text(encoding="utf-8")
        raw = STORED_AS[stored_as](source)
        _assert_slices_match(_extract(tmp_path, language, SAMPLES[language], raw), raw)

    @pytest.mark.parametrize("bad", [b"\xff", b"\xe4\xbd", b"\xf0\x9f\x98", b"\xc3\xff\xe9\x80"])
    def test_invalid_bytes_on_the_same_line_before_inside_and_after(self, bad, tmp_path):
        """Each invalid sequence reads as one or more replacement characters of 3 bytes."""
        first = b"function a() { return '" + bad + b"'; }"
        second = b"function b() { return 2; }"
        raw = b"/* " + bad + b" */ " + first + b" /* " + bad + b" */ " + second + b"; // " + bad
        records = _extract(tmp_path, "JavaScript", "a.js", raw)
        assert [raw[r.start_byte:r.end_byte] for r in records] == [first, second]


class TestOffsetsOfNeighbors:
    def test_definitions_on_one_line_have_their_own_offsets(self, tmp_path):
        raw = b"function a() {} function b() {}\n"
        records = _extract(tmp_path, "JavaScript", "a.js", raw)
        assert [(r.start_line, r.start_byte, r.end_byte) for r in records] == [(1, 0, 15), (1, 16, 31)]

    @pytest.mark.parametrize("language", sorted(FILES))
    def test_a_method_lies_inside_its_class(self, language, tmp_path):
        name, source, _ = FILES[language]
        records = _extract(tmp_path, language, name, source.encode("utf-8"))
        box = next(r for r in records if isinstance(r, ex.ClassRecord))
        size = next(r for r in records if _name(r) == "size")
        assert box.start_byte < size.start_byte < size.end_byte <= box.end_byte


class TestExportedOffsets:
    def test_jsonl_and_parquet_carry_integer_offsets(self, tmp_path):
        import polars as pl

        name, source, _ = FILES["Python"]
        records = _extract(tmp_path, "Python", name, source.encode("utf-8"))
        functions = [r for r in records if isinstance(r, ex.FunctionRecord)]
        classes = [r for r in records if isinstance(r, ex.ClassRecord)]
        paths = export_dataset(functions, classes, str(tmp_path / "out"), "both", {}, [])
        for kind, expected in (("functions", functions), ("classes", classes)):
            spans = [(r.start_byte, r.end_byte) for r in expected]
            lines = Path(paths[f"{kind}_jsonl"]).read_text(encoding="utf-8").splitlines()
            assert [(row["start_byte"], row["end_byte"]) for row in map(json.loads, lines)] == spans
            frame = pl.read_parquet(paths[f"{kind}_parquet"])
            assert frame.select("start_byte", "end_byte").rows() == spans
