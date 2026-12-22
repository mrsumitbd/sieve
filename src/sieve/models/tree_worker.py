"""
sieve/models/tree_worker.py

Runs the agent-authored code detector's tree models in a separate Python
process and returns their TreeSHAP contributions.

Why a separate process: pip's torch and lightgbm wheels each ship their own
OpenMP runtime. On macOS, loading both into one process either crashes
(torch first) or deadlocks torch (lightgbm first). This process imports
lightgbm and numpy only, never torch.

    python -m sieve.models.tree_worker TREES_DIR INPUT.npz OUTPUT.npz

INPUT.npz holds one float64 matrix per tree model name (rows: snippets,
columns: that model's features in order). OUTPUT.npz holds, under the same
names, the matching `pred_contrib` matrices: one column per feature plus the
base value last.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path


def contributions_in_process(trees_dir: Path, matrices: dict) -> dict:
    """TreeSHAP contributions computed in this process. Do not call it where torch is loaded."""
    import lightgbm
    import numpy as np

    out = {}
    for name, matrix in matrices.items():
        booster = lightgbm.Booster(model_file=str(Path(trees_dir) / f"{name}.txt"))
        out[name] = np.asarray(booster.predict(np.asarray(matrix, dtype=np.float64), pred_contrib=True))
    return out


def contributions(trees_dir: Path, matrices: dict, timeout: float = 3600) -> dict:
    """TreeSHAP contributions for each matrix, computed in a fresh Python process."""
    import numpy as np

    if not matrices:
        return {}
    with tempfile.TemporaryDirectory(prefix="sieve-trees-") as tmp:
        src, dst = Path(tmp) / "in.npz", Path(tmp) / "out.npz"
        np.savez(src, **{name: np.asarray(m, dtype=np.float64) for name, m in matrices.items()})
        done = subprocess.run(
            [sys.executable, "-m", "sieve.models.tree_worker", str(trees_dir), str(src), str(dst)],
            capture_output=True, text=True, timeout=timeout,
        )
        if done.returncode != 0:
            detail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
            raise RuntimeError(f"Tree model process failed (exit {done.returncode}): {detail[0]}")
        with np.load(dst) as result:
            return {name: result[name] for name in matrices}


def main(argv: list[str]) -> int:
    import numpy as np

    trees_dir, src, dst = argv
    with np.load(src) as data:
        matrices = {name: data[name] for name in data.files}
    np.savez(dst, **contributions_in_process(Path(trees_dir), matrices))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
