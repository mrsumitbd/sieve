"""
tests/test_agent_detector.py

AgentCodeDetector, run end to end on a tiny hermetic detector (tests/tiny_detector.py):
loading, the order and shape of results, truncation at 508 code tokens, that
padding does not change scores, the reasons and their arithmetic, the checked
Hub download and device validation. No network and no real weights.
"""

import hashlib
import math
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
pytest.importorskip("lightgbm")

import tiny_detector  # noqa: E402
from sieve.models import agent_detector  # noqa: E402
from sieve.models.agent_detector import (  # noqa: E402
    DEEP_MODEL_INPUT, DETECTOR_FILES, HF_REPO_ID, HF_REVISION, HF_SUBFOLDER, MAX_CODE_TOKENS,
    MAX_TOKENS, TOP_REASONS, AgentCodeDetector, AgentScore, Reason,
)

_PY = "def add(a: int, b: int) -> int:\n    # Add two numbers.\n    return a + b"
_JAVA = "public int add(int a, int b) {\n    return a + b;\n}"
_JS = "function add(a, b) {\n  // TODO: check types\n  return a + b;\n}"
_CPP = "int add(int a, int b) {\n    return a + b;\n}"


@pytest.fixture(scope="module")
def detector_dir(tmp_path_factory):
    return tiny_detector.build(tmp_path_factory.mktemp("detector") / "agent-detector")


@pytest.fixture(scope="module")
def detector(detector_dir):
    return AgentCodeDetector.load(model_dir=detector_dir, device="cpu")


def _score(detector, snippets, languages=None, kinds=None, **kw):
    languages = languages or ["Python"] * len(snippets)
    kinds = kinds or ["function"] * len(snippets)
    return detector.score_batch_detailed(snippets, languages=languages, kinds=kinds, **kw)


# ─── Loading ──────────────────────────────────────────────────────────────────

class TestLoading:
    def test_local_folder_is_used_without_downloading(self, detector_dir):
        with patch("huggingface_hub.hf_hub_download", side_effect=AssertionError("no download")):
            det = AgentCodeDetector.load(model_dir=detector_dir, device="cpu")
        assert det.is_available()
        assert det._trees_dir == detector_dir / "trees"

    def test_incomplete_local_folder_is_not_available(self, detector_dir, tmp_path):
        partial = tmp_path / "partial"
        shutil.copytree(detector_dir, partial)
        (partial / "trees" / "Cpp.txt").unlink()
        assert not AgentCodeDetector(partial).is_available()
        assert not AgentCodeDetector(None).is_available()

    @pytest.mark.parametrize("device", ["gpu", "cuda:x", "tpu", ""])
    def test_unknown_device_fails_before_anything_is_loaded(self, device):
        with patch.object(AgentCodeDetector, "_load", side_effect=AssertionError("loaded")):
            with pytest.raises(ValueError, match="Unknown device"):
                AgentCodeDetector.load(device=device)

    @pytest.mark.parametrize("device, name", [("CPU", "cpu"), (" cuda:1 ", "cuda:1"), ("mps", "mps")])
    def test_device_names_are_normalised(self, device, name):
        assert agent_detector._validated_device_name(device) == name

    def test_cpu_device_is_used_when_asked(self, detector):
        assert str(detector._device) == "cpu"


# ─── Hub download ─────────────────────────────────────────────────────────────

class TestHubDownload:
    @staticmethod
    def _fake_hub(source: Path, cache: Path, calls: list):
        """hf_hub_download stand-in that copies from `source` into a snapshot-like cache."""
        def download(repo_id, filename, revision, token):
            calls.append((repo_id, filename, revision, token))
            assert filename.startswith(f"{HF_SUBFOLDER}/")
            dst = cache / filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy(source / filename.split("/", 1)[1], dst)
            return str(dst)
        return download

    def test_pinned_revision_is_downloaded_and_checked(self, detector_dir, tmp_path):
        calls = []
        det = AgentCodeDetector(None)
        det._hf_token = agent_detector.SecretStr("hf_fake")
        with patch("huggingface_hub.hf_hub_download", self._fake_hub(detector_dir, tmp_path, calls)):
            root = det._files()
        assert root == tmp_path / HF_SUBFOLDER
        assert {f for _, f, _, _ in calls} == {f"{HF_SUBFOLDER}/{n}" for n in (*DETECTOR_FILES, "SHA256SUMS")}
        assert all(repo == HF_REPO_ID and rev == HF_REVISION for repo, _, rev, _ in calls)
        assert all(token == "hf_fake" for *_, token in calls)    # revealed, not the SecretStr

    def test_checksum_mismatch_raises(self, detector_dir, tmp_path):
        tampered = tmp_path / "tampered"
        shutil.copytree(detector_dir, tampered)
        with open(tampered / "trees" / "Python.txt", "a") as f:
            f.write("\n")
        with patch("huggingface_hub.hf_hub_download", self._fake_hub(tampered, tmp_path / "cache", [])):
            with pytest.raises(RuntimeError, match="Checksum mismatch for detector file trees/Python.txt"):
                AgentCodeDetector(None)._files()

    def test_checksum_listing_is_parsed(self, tmp_path):
        p = tmp_path / "SHA256SUMS"
        p.write_text("abc  ./config.json\n\ndef  trees/Cpp.txt\n")
        assert agent_detector._read_checksums(p) == {"config.json": "abc", "trees/Cpp.txt": "def"}

    def test_sha256_matches_hashlib(self, tmp_path):
        p = tmp_path / "f.bin"
        p.write_bytes(b"x" * 3_000_000)
        assert agent_detector._sha256(p) == hashlib.sha256(p.read_bytes()).hexdigest()


# ─── Results: shape and order ─────────────────────────────────────────────────

class TestResults:
    def test_every_language_is_scored(self, detector):
        results = _score(detector, [_PY, _JAVA, _JS, _CPP], ["Python", "Java", "JavaScript", "C++"])
        for r in results:
            assert isinstance(r, AgentScore)
            assert 0.0 <= r.score <= 1.0
            assert r.score == round(r.score, 4)
            assert r.truncated is False

    def test_blank_and_unsupported_snippets_get_none(self, detector):
        results = _score(
            detector, ["", "   \n\t", None, "package main", _PY],
            ["Python", "Java", "Python", "Go", "Python"],
        )
        assert results[:4] == [None, None, None, None]
        assert isinstance(results[4], AgentScore)

    def test_nothing_valid_returns_all_none_without_running_trees(self, detector):
        with patch("sieve.models.tree_worker.contributions", side_effect=AssertionError("ran")):
            assert _score(detector, ["", " "]) == [None, None]
        assert _score(detector, []) == []

    def test_lists_of_different_lengths_raise(self, detector):
        with pytest.raises(ValueError, match="same length"):
            detector.score_batch_detailed([_PY, _PY], languages=["Python"], kinds=["function", "function"])

    def test_results_keep_input_order(self, detector):
        snippets = [_PY, _JAVA, "", _JS, _CPP, _PY + "\n# more", "x" * 600]
        languages = ["Python", "Java", "Python", "JavaScript", "C++", "Python", "Python"]
        together = _score(detector, snippets, languages)
        alone = [_score(detector, [s], [lang])[0] for s, lang in zip(snippets, languages)]
        assert len(together) == len(snippets)
        for a, b in zip(together, alone):
            assert (a is None) == (b is None)
            if a is not None:
                assert a.score == pytest.approx(b.score, abs=2e-4)
                assert [r.characteristic for r in a.reasons] == [r.characteristic for r in b.reasons]

    def test_batch_size_does_not_change_scores(self, detector):
        snippets = [_PY, "def g():\n    pass", "a" * 300, _PY * 3, "x = 1"]
        one = _score(detector, snippets, batch_size=1)
        many = _score(detector, snippets, batch_size=32)
        for a, b in zip(one, many):
            assert a.score == pytest.approx(b.score, abs=2e-4)
            assert a.deep_model == pytest.approx(b.deep_model, abs=2e-4)

    def test_indentation_in_the_file_does_not_change_the_score(self, detector):
        indented = "\n".join("        " + line for line in _PY.splitlines())
        a, b = _score(detector, [_PY, indented])
        assert a == b


# ─── Inputs to the tree models ────────────────────────────────────────────────

class TestTreeInputs:
    def _matrices(self, detector, snippets, languages, kinds):
        seen = {}
        real = agent_detector.tree_worker.contributions

        def capture(trees_dir, matrices):
            seen.update(matrices)
            return real(trees_dir, matrices)

        with patch("sieve.models.tree_worker.contributions", side_effect=capture):
            detector.score_batch_detailed(snippets, languages=languages, kinds=kinds)
        return seen

    def test_rows_follow_feature_order_with_kind_and_deep_score(self, detector):
        seen = self._matrices(detector, [_PY, _PY, _CPP], ["Python", "Python", "C++"],
                              ["function", "class", "function"])
        assert set(seen) == {"Python", "Cpp"}                    # TREE_FILES names, only languages present
        order = detector._feature_order
        assert all(len(row) == len(order["Python"]) for row in seen["Python"])
        kind_col = order["Python"].index("is a class")
        assert [row[kind_col] for row in seen["Python"]] == [0.0, 1.0]
        deep_col = order["Python"].index(DEEP_MODEL_INPUT)
        assert all(0.0 < row[deep_col] < 1.0 for row in seen["Python"])

    def test_characteristic_columns_are_the_characteristics(self, detector):
        from sieve.models.characteristics import characteristics
        seen = self._matrices(detector, [_JS], ["JavaScript"], ["function"])
        names = detector._feature_order["JavaScript"]
        expected = characteristics(_JS, "JavaScript")
        row = dict(zip(names, seen["JavaScript"][0]))
        assert {k: row[k] for k in expected} == expected


# ─── Truncation ───────────────────────────────────────────────────────────────

class TestTruncation:
    def test_constants(self):
        assert MAX_TOKENS == 512 and MAX_CODE_TOKENS == 508

    @pytest.mark.parametrize("n, truncated", [(1, False), (508, False), (509, True), (5000, True)])
    def test_flag_is_set_past_508_code_tokens(self, detector, n, truncated):
        (r,) = _score(detector, ["a" * n])     # one byte is one token in the tiny tokenizer
        assert r.truncated is truncated

    def test_encoded_input_never_exceeds_512_and_keeps_the_layout(self, detector):
        ids, flags = detector._encode(["a" * 508, "a" * 509, "a" * 10_000, "ab"])
        assert [len(x) for x in ids] == [512, 512, 512, 6]
        assert flags == [False, True, True, False]
        prefix = detector._prefix
        assert prefix == [0, detector._tokenizer.convert_tokens_to_ids("<encoder-only>"), 2]
        assert all(x[:3] == prefix and x[-1] == 2 for x in ids)

    def test_characteristics_cover_the_whole_snippet(self, detector):
        short = "x = 1\n" * 10
        long = "x = 1\n" * 2000
        a, b = TestTreeInputs()._matrices(detector, [short, long], ["Python"] * 2, ["function"] * 2)["Python"]
        col = detector._feature_order["Python"].index("length in lines")
        assert b[col] > a[col]


# ─── Reasons and their arithmetic ─────────────────────────────────────────────

class TestExplain:
    _NAMES = ["a", "b", "c", DEEP_MODEL_INPUT, "d", "e", "f", "g"]

    def test_score_is_the_sigmoid_of_base_plus_every_point(self):
        values = {n: float(i) for i, n in enumerate(self._NAMES)}
        contributions = [0.3, -1.2, 0.05, 2.0, 0.7, -0.01, 0.4, -0.6, -0.25]     # last: base value
        r = AgentCodeDetector._explain(self._NAMES, values, contributions, truncated=True)
        assert r.score == round(1 / (1 + math.exp(-sum(contributions))), 4)
        assert r.deep_model == 2.0
        assert r.truncated is True

    def test_reasons_are_the_strongest_five_without_the_deep_model(self):
        values = {n: float(i) for i, n in enumerate(self._NAMES)}
        contributions = [0.3, -1.2, 0.05, 2.0, 0.7, -0.01, 0.4, -0.6, -0.25]
        r = AgentCodeDetector._explain(self._NAMES, values, contributions, truncated=False)
        assert len(r.reasons) == TOP_REASONS
        assert [x.characteristic for x in r.reasons] == ["b", "d", "g", "f", "a"]
        assert r.reasons[0] == Reason("b", 1.0, -1.2)
        assert all(x.characteristic != DEEP_MODEL_INPUT for x in r.reasons)

    def test_real_results_have_sorted_capped_reasons(self, detector):
        for r in _score(detector, [_PY, _JAVA, _JS, _CPP], ["Python", "Java", "JavaScript", "C++"]):
            assert len(r.reasons) == TOP_REASONS
            points = [abs(x.points) for x in r.reasons]
            assert points == sorted(points, reverse=True)
            assert all(isinstance(x, Reason) for x in r.reasons)

    def test_points_add_up_to_the_score(self, detector):
        """base + every characteristic's points + deep_model is the log-odds of the score."""
        from sieve.models.characteristics import characteristics

        code = _PY
        (r,) = _score(detector, [code])
        names = detector._feature_order["Python"]
        row = dict(characteristics(code, "Python"))
        row["is a class"] = 0.0
        row[DEEP_MODEL_INPUT] = detector._contrastive([code], 32)[0][0]
        (contrib,) = agent_detector.tree_worker.contributions(
            detector._trees_dir, {"Python": [[row[n] for n in names]]})["Python"]
        assert sum(contrib) == pytest.approx(math.log(r.score / (1 - r.score)), abs=2e-3)
        assert contrib[names.index(DEEP_MODEL_INPUT)] == pytest.approx(r.deep_model, abs=1e-4)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def test_length_sorted_order_is_longest_first_and_stable():
    assert agent_detector._length_sorted_order([3, 9, 3, 1, 9]) == [1, 4, 0, 2, 3]


def test_limitations_text_names_the_key_caveats():
    text = agent_detector.LIMITATIONS
    assert "P(agent-authored)" in text and "not a label" in text and "50/50" in text
