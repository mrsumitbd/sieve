"""
tests/test_tree_worker.py

The detector's tree models run in a separate Python process (torch and
lightgbm cannot share one on macOS). These tests check that the separate
process returns lightgbm's own TreeSHAP contributions, and that its failures
surface as errors. lightgbm is only ever imported in child processes here.
"""

import json
import subprocess
import sys
import textwrap

import numpy as np
import pytest

pytest.importorskip("lightgbm")

from sieve.models import tree_worker  # noqa: E402

_TRAIN = textwrap.dedent("""
    import sys
    import lightgbm, numpy as np
    rng = np.random.default_rng(0)
    x = rng.random((300, 4))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0.8).astype(int)
    b = lightgbm.train({"objective": "binary", "num_leaves": 5, "min_data_in_leaf": 5, "verbose": -1},
                       lightgbm.Dataset(x, y), num_boost_round=10)
    b.save_model(sys.argv[1] + "/Python.txt")
    b.save_model(sys.argv[1] + "/Cpp.txt")
""")

_REFERENCE = textwrap.dedent("""
    import json, sys
    import lightgbm, numpy as np
    b = lightgbm.Booster(model_file=sys.argv[1] + "/Python.txt")
    x = np.asarray(json.loads(sys.argv[2]), dtype=np.float64)
    print(json.dumps({"raw": b.predict(x, raw_score=True).tolist(),
                      "contrib": b.predict(x, pred_contrib=True).tolist()}))
""")


@pytest.fixture(scope="module")
def trees(tmp_path_factory):
    folder = tmp_path_factory.mktemp("trees")
    subprocess.run([sys.executable, "-c", _TRAIN, str(folder)], check=True, capture_output=True)
    return folder


def _reference(trees, rows):
    out = subprocess.run([sys.executable, "-c", _REFERENCE, str(trees), json.dumps(rows)],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)


ROWS = [[0.1, 0.2, 0.3, 0.4], [0.9, 0.8, 0.1, 0.0], [0.5, 0.5, 0.5, 0.5]]


def test_contributions_match_lightgbm_and_sum_to_the_raw_score(trees):
    got = tree_worker.contributions(trees, {"Python": ROWS})
    ref = _reference(trees, ROWS)
    assert got["Python"].shape == (3, 5)                    # 4 features + the base value
    np.testing.assert_allclose(got["Python"], ref["contrib"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(got["Python"].sum(axis=1), ref["raw"], atol=1e-9)


def test_several_models_in_one_call_keep_their_rows(trees):
    got = tree_worker.contributions(trees, {"Python": ROWS, "Cpp": ROWS[:1]})
    assert set(got) == {"Python", "Cpp"}
    assert got["Cpp"].shape == (1, 5)
    np.testing.assert_allclose(got["Cpp"][0], got["Python"][0])


def test_no_matrices_starts_no_process(trees, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("started a process"))
    assert tree_worker.contributions(trees, {}) == {}


def test_a_missing_model_raises_with_the_child_error(trees):
    with pytest.raises(RuntimeError, match="Tree model process failed"):
        tree_worker.contributions(trees, {"Java": ROWS})


def test_the_child_never_imports_torch(trees, tmp_path):
    src, dst = tmp_path / "in.npz", tmp_path / "out.npz"
    np.savez(src, Python=np.asarray(ROWS))
    probe = (
        "import sys, runpy; sys.argv = ['tree_worker', *sys.argv[1:]];\n"
        "try:\n    runpy.run_module('sieve.models.tree_worker', run_name='__main__')\n"
        "except SystemExit:\n    pass\n"
        "print('torch' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", probe, str(trees), str(src), str(dst)],
                         check=True, capture_output=True, text=True).stdout
    assert out.strip().splitlines()[-1] == "False"
    with np.load(dst) as result:
        assert result["Python"].shape == (3, 5)
