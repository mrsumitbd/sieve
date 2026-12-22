"""
tests/test_characteristics.py

The named characteristics the agent-authored code detector's tree models read.
They must give exactly the values the released tree models were trained on, so
tests/fixtures/characteristics/expected.json freezes them for handwritten
snippets in every language. The expected values were computed with the
training code itself; regenerate them only together with new tree models.
"""

import json
import math
from pathlib import Path

import pytest

from sieve.models.characteristics import align, characteristics

FIXTURES = Path(__file__).parent / "fixtures" / "characteristics"
SNIPPETS = json.loads((FIXTURES / "snippets.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))
LANGUAGES = ["Python", "Java", "JavaScript", "C++"]
COUNTS = {"Python": 35, "Java": 35, "JavaScript": 37, "C++": 37}


@pytest.mark.parametrize("language", LANGUAGES)
def test_values_match_the_training_characteristics(language):
    for code, expected in zip(SNIPPETS[language], EXPECTED[language]):
        got = characteristics(align(code, language), language)
        assert set(got) == set(expected)
        for name, value in expected.items():
            assert math.isclose(got[name], value, rel_tol=1e-12, abs_tol=1e-12), name


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_snippet_gets_the_same_finite_characteristics(language):
    names = None
    # Blank code never gets here: the detector skips it before measuring anything.
    for code in SNIPPETS[language] + ["x", "// only a comment", "a" * 5000]:
        values = characteristics(align(code, language), language)
        assert len(values) == COUNTS[language]
        assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in values.values())
        names = names or list(values)
        assert list(values) == names


def test_language_habits_are_measured():
    assert characteristics("def f(a: int) -> int:\n    return a", "Python")["type hints"] > 0
    assert characteristics("def f(a):\n    return a", "Python")["type hints"] == 0
    assert "type hints" not in characteristics("int f() { return 1; }", "C++")
    assert characteristics("# TODO: fix\nx = 1", "Python")["TODO or FIXME"] > 0
    assert characteristics("x = 1", "Python")["TODO or FIXME"] == 0


class TestAlign:
    def test_first_line_moves_to_column_zero_and_the_rest_follows(self):
        code = "    def f():\n        if x:\n            return 1\n"
        assert align(code, "Python") == "def f():\n    if x:\n        return 1"

    def test_braced_languages_use_the_closing_line_when_the_first_has_no_indent(self):
        code = "void f() {\n        g();\n    }"
        assert align(code, "Java") == "void f() {\n    g();\n}"

    def test_python_does_not_use_the_last_line(self):
        code = "def f():\n        return 1"
        assert align(code, "Python") == code

    def test_line_endings_and_tabs_are_normalised(self):
        assert align("\tdef f():\r\n\t\treturn 1\r\n", "Python") == "def f():\n    return 1"

    @pytest.mark.parametrize("language", LANGUAGES)
    def test_indentation_in_the_file_does_not_change_characteristics(self, language):
        for code in SNIPPETS[language]:
            shifted = "\n".join("        " + line if line else line for line in code.split("\n"))
            assert characteristics(align(shifted, language), language) == \
                characteristics(align(code, language), language)
