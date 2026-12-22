"""
tests/tiny_detector.py

Builds a hermetic stand-in for the released agent-authored code detector: the
same file layout (DETECTOR_FILES plus SHA256SUMS), but a tiny randomly
initialised RoBERTa encoder, a byte-level tokenizer with no merges and small
LightGBM tree models trained on synthetic data. No network, no real weights.

Tokenizer contract: every byte of the code is exactly one token, so a test can
build a snippet with a precise token count ("a" * n is n tokens).

Imports of torch / transformers / lightgbm are lazy, so importing this module
never fails when they are absent; callers skip via pytest.importorskip. The
tree models are trained in a separate Python process, because torch and
lightgbm cannot share one on macOS.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path

_SPECIALS = ["<s>", "<pad>", "</s>", "<unk>"]   # ids 0, 1, 2, 3, as in RoBERTa


def _bytes_to_unicode() -> list[str]:
    """The 256 printable characters byte-level BPE uses for the 256 byte values."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
        + list(range(ord("®"), ord("ÿ") + 1))
    chars, extra = [], 0
    for b in range(256):
        if b in printable:
            chars.append(chr(b))
        else:
            chars.append(chr(256 + extra))
            extra += 1
    return chars


def _write_tokenizer(folder: Path) -> int:
    folder.mkdir(parents=True)
    vocab = {tok: i for i, tok in enumerate(_SPECIALS + _bytes_to_unicode() + ["<encoder-only>", "<mask>"])}
    (folder / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (folder / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    specials = {
        "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "sep_token": "</s>",
        "pad_token": "<pad>", "cls_token": "<s>", "mask_token": "<mask>",
    }
    (folder / "special_tokens_map.json").write_text(json.dumps(specials), encoding="utf-8")
    (folder / "tokenizer_config.json").write_text(json.dumps({
        **specials, "tokenizer_class": "RobertaTokenizer", "add_prefix_space": False,
        "errors": "replace", "model_max_length": 512,
    }), encoding="utf-8")
    return len(vocab)


def feature_order() -> dict[str, list[str]]:
    """The tree models' inputs per language, as config.json lists them."""
    from sieve.models.agent_detector import DEEP_MODEL_INPUT, TREE_FILES
    from sieve.models.characteristics import characteristics

    return {
        language: list(characteristics("x = 1", language)) + ["is a class", DEEP_MODEL_INPUT]
        for language in TREE_FILES
    }


_TRAIN_TREES = textwrap.dedent("""
    import json, sys
    import lightgbm, numpy as np

    folder, widths = sys.argv[1], json.loads(sys.argv[2])
    for seed, (name, width) in enumerate(sorted(widths.items())):
        rng = np.random.default_rng(seed)
        x = rng.random((400, width))
        # The label depends on the deep model's score (last column) and two characteristics,
        # so the trees really use several inputs.
        y = (x[:, -1] + 0.5 * x[:, 0] - 0.3 * x[:, 1] + 0.2 * rng.random(400) > 0.7).astype(int)
        booster = lightgbm.train(
            {"objective": "binary", "num_leaves": 7, "min_data_in_leaf": 5, "verbose": -1, "seed": seed},
            lightgbm.Dataset(x, y), num_boost_round=15,
        )
        booster.save_model(f"{folder}/{name}.txt")
""")


def build(folder: Path, seed: int = 0) -> Path:
    """Write a complete tiny detector into `folder` and return it."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModel, RobertaConfig

    from sieve.models.agent_detector import DETECTOR_FILES, TREE_FILES, _build_contrastive_module

    folder = Path(folder)
    vocab_size = _write_tokenizer(folder / "tokenizer")

    cfg = RobertaConfig(
        vocab_size=vocab_size, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=520, type_vocab_size=1,
        pad_token_id=1, bos_token_id=0, eos_token_id=2,
    )
    cfg.to_json_file(str(folder / "encoder_config.json"))

    torch.manual_seed(seed)
    model = _build_contrastive_module(AutoModel.from_config(cfg))
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.normal_(0.0, 0.6)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(folder / "contrastive.safetensors"))

    order = feature_order()
    (folder / "config.json").write_text(json.dumps({
        "feature_order": order, "threshold": 0.5, "max_tokens": 508, "label": "agent-authored",
    }), encoding="utf-8")

    (folder / "trees").mkdir()
    widths = {TREE_FILES[language]: len(names) for language, names in order.items()}
    subprocess.run(
        [sys.executable, "-c", _TRAIN_TREES, str(folder / "trees"), json.dumps(widths)],
        check=True, capture_output=True, text=True,
    )

    sums = [f"{hashlib.sha256((folder / name).read_bytes()).hexdigest()}  {name}" for name in DETECTOR_FILES]
    (folder / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return folder
