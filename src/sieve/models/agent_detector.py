"""
sieve/models/agent_detector.py

Scores each extracted snippet with P(agent-authored), the detector's estimate
that an AI coding agent wrote it, and explains each score.

The detector has two parts:

1. A contrastive model (UniXcoder, mean pooling, projector and classifier
   head) that reads the code and gives its own score.
2. One gradient-boosted tree model per language that combines about 35 named
   characteristics of the snippet (sieve.models.characteristics) with that
   score. The tree models run in a separate process (sieve.models.tree_worker),
   because torch and lightgbm cannot share one on macOS.

Each final score is split exactly into points per characteristic plus one
"deep model" share (TreeSHAP contributions on the log-odds scale):

    base + sum(points of every characteristic) + deep_model == log-odds of the score

so the reasons behind a score are the calculation itself. They explain the
detector's decision, not who wrote the code.

The files are downloaded from a pinned revision of the Hugging Face Hub repo on
first use (then cached) and checked against their SHA-256 sums. Only weights,
tree models and tokenizer files are downloaded; no code is.

Usage:
    from sieve.models.agent_detector import AgentCodeDetector

    detector = AgentCodeDetector.load()               # cuda, then mps, then cpu
    results = detector.score_batch_detailed(
        ["def foo(): ..."], languages=["Python"], kinds=["function"],
    )
    results[0].score        # P(agent-authored), rounded to 4 decimals
    results[0].reasons      # the characteristics that moved it most
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from pathlib import Path
from typing import NamedTuple, Optional, Sequence, Union

from pydantic import SecretStr

from sieve.config import reveal_secret

from sieve.models import tree_worker
from sieve.models.characteristics import align, characteristics

logger = logging.getLogger(__name__)

# Hugging Face Hub repo, folder and pinned revision of the released detector
HF_REPO_ID = "mrahman2025/sieve-llm-classifier"
HF_SUBFOLDER = "agent-detector"
HF_REVISION = "09c1cdf94177a8ba4a0404ccc8b737ca7feafaf0"

# Files the detector needs, relative to its folder. SHA256SUMS lists them all.
DETECTOR_FILES = (
    "config.json",
    "encoder_config.json",
    "contrastive.safetensors",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/tokenizer_config.json",
    "tokenizer/special_tokens_map.json",
    "trees/Python.txt",
    "trees/Java.txt",
    "trees/JavaScript.txt",
    "trees/Cpp.txt",
)

# Tree model file for each language SIEVE extracts
TREE_FILES = {"Python": "Python", "Java": "Java", "JavaScript": "JavaScript", "C++": "Cpp"}

# UniXcoder's context window, special tokens included: <s> <encoder-only> </s>, 508 code tokens, </s>
MAX_TOKENS = 512
_PREFIX_TOKENS = 3
MAX_CODE_TOKENS = MAX_TOKENS - _PREFIX_TOKENS - 1

# How many reasons each result keeps, strongest first
TOP_REASONS = 5

# Name of the contrastive model's score among the tree models' inputs
DEEP_MODEL_INPUT = "contrastive model"

# Snippets are tokenized this many at a time, so the transient Python lists stay small
_TOKENIZE_CHUNK = 1024

_DEVICE_PATTERN = re.compile(r"^(cpu|mps|cuda(:\d+)?)$")

LIMITATIONS = (
    "P(agent-authored) is the detector's estimate that an AI coding agent wrote the snippet. "
    "It is a probability, not a label: a high score does not mean an agent wrote the code, or "
    "wrote all of it. The detector was trained on equal numbers of human snippets (from "
    "commits before 29 June 2021) and agent-committed snippets (2025 onward), so scores assume "
    "a 50/50 mix and rank snippets rather than estimate the share of agent code in a corpus. "
    "Some characteristics, such as Python type hints, partly reflect when code was written. "
    "Accuracy on future agents is unknown. Do not use it to judge individuals."
)


class Reason(NamedTuple):
    """One characteristic behind a score: its value in the snippet and the points it added."""
    characteristic: str
    value: float
    points: float       # log-odds added (positive: towards agent-authored)


class AgentScore(NamedTuple):
    """A scored snippet with the reasons behind its score."""
    score: float                 # P(agent-authored), rounded to 4 decimals
    truncated: bool              # True if the contrastive model saw only the first 508 code tokens
    reasons: tuple[Reason, ...]  # the TOP_REASONS characteristics with the largest points, strongest first
    deep_model: float            # points from the contrastive model's score, not explained by the characteristics


def _resolve_device(device: Optional[str] = None):
    """
    Map a device request to a torch.device.

    None auto-detects (cuda, then mps, then cpu). Otherwise `device` must be
    "cpu", "mps", "cuda" or "cuda:N" (case-insensitive); anything else raises
    ValueError, and asking for an accelerator this machine lacks raises
    RuntimeError.
    """
    import torch

    if device is None:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    name = _validated_device_name(device)
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device {device!r} requested but CUDA is not available on this machine")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(f"device {device!r} requested but MPS is not available on this machine")
    return torch.device(name)


def _validated_device_name(device) -> str:
    """Normalise a device string, rejecting unknown ones. Needs no torch."""
    name = str(device).strip().lower()
    if not _DEVICE_PATTERN.match(name):
        raise ValueError(
            f"Unknown device {device!r}. Use 'cpu', 'cuda' (or 'cuda:N'), 'mps', "
            f"or None to auto-detect (cuda, then mps, then cpu)."
        )
    return name


def _length_sorted_order(lengths: Sequence[int]) -> list[int]:
    """
    Indices that visit `lengths` longest-first (ties keep input order).

    Batching consecutive items of this order keeps each batch's lengths close,
    so padding to the batch maximum wastes little; longest-first also surfaces
    an out-of-memory error on the first batch rather than after hours of work.
    """
    return sorted(range(len(lengths)), key=lambda i: -lengths[i])


def _build_contrastive_module(encoder):
    """
    The contrastive model's head on top of a RoBERTa-style encoder.

        encoder -> mean of last_hidden_state over real tokens -> projector -> linear(hidden, 2)

    Padding influences the score only through attention and the mean, both of
    which the attention_mask removes, so padding to the longest snippet in a
    batch gives the same scores as padding every snippet to 512.

    Attribute names (`enc`, `drop`, `proj`, `cls`) fix the keys of the released
    weights; do not rename them. `drop` is used only in training.
    """
    import torch.nn as nn

    class _ContrastiveClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            hidden = encoder.config.hidden_size
            self.enc = encoder
            self.drop = nn.Dropout(0.1)
            self.proj = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
            self.cls = nn.Linear(hidden, 2)

        def forward(self, input_ids, attention_mask):
            states = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(states.dtype)
            pooled = (states * mask).sum(1) / mask.sum(1)
            return self.cls(self.proj(pooled))

    return _ContrastiveClassifier()


def _read_checksums(path: Path) -> dict[str, str]:
    """Parse a `shasum -a 256` listing into {relative path: hex digest}."""
    sums = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.strip().removeprefix("./")] = digest
    return sums


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class AgentCodeDetector:
    """
    P(agent-authored) for Python, Java, JavaScript and C++ functions and classes,
    with the reasons behind each score.
    """

    def __init__(self, model_dir: Optional[Union[str, Path]] = None):
        self.model_dir = None if model_dir is None else Path(model_dir)
        self._requested_device: Optional[str] = None
        self._hf_token = None
        self._loaded = False

    # ── Loading ───────────────────────────────────────────────────────────────

    @classmethod
    def load(
        cls,
        model_dir: Optional[Union[str, Path]] = None,
        hf_token: Union[str, SecretStr, None] = None,
        device: Optional[str] = None,
    ) -> "AgentCodeDetector":
        """
        Load the detector.

        Args:
            model_dir: Optional local folder holding the detector files (the
                       layout of DETECTOR_FILES). Used if it has them all;
                       otherwise they are downloaded from the Hugging Face Hub
                       (pinned revision, cached after first use).
            hf_token:  Optional Hugging Face token. The repo is public.
            device:    Optional device override: "cpu", "cuda" (or "cuda:N"), or
                       "mps". Default None auto-detects (cuda, then mps, then cpu).
                       An unknown string raises ValueError immediately, before
                       anything is loaded or downloaded.
        """
        requested = None if device is None else _validated_device_name(device)
        instance = cls(model_dir)
        instance._hf_token = hf_token
        instance._requested_device = requested
        instance._load()
        return instance

    def is_available(self) -> bool:
        """True if model_dir holds every detector file (so nothing needs downloading)."""
        return self.model_dir is not None and all((self.model_dir / f).is_file() for f in DETECTOR_FILES)

    def _files(self) -> Path:
        """The folder holding the detector files: model_dir, or the Hub cache after a checked download."""
        if self.is_available():
            logger.info(f"Using local detector files in {self.model_dir}")
            return self.model_dir

        from huggingface_hub import hf_hub_download

        logger.info(f"Downloading the detector from the Hugging Face Hub ({HF_REPO_ID}@{HF_REVISION[:7]})...")
        token = reveal_secret(self._hf_token)

        def fetch(name: str) -> Path:
            return Path(hf_hub_download(
                repo_id=HF_REPO_ID, filename=f"{HF_SUBFOLDER}/{name}",
                revision=HF_REVISION, token=token,
            ))

        sums = _read_checksums(fetch("SHA256SUMS"))
        root = None
        for name in DETECTOR_FILES:
            path = fetch(name)
            if sums.get(name) != _sha256(path):
                raise RuntimeError(f"Checksum mismatch for detector file {name}; delete it from the Hugging Face cache and retry")
            root = path.parents[len(Path(name).parts) - 1]
        return root

    def _load(self):
        """Load the tokenizer and the contrastive model, and locate the tree models."""
        import torch
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        files = self._files()
        self._config = json.loads((files / "config.json").read_text(encoding="utf-8"))
        self._feature_order: dict[str, list[str]] = self._config["feature_order"]
        # The tree models run in their own process (see sieve.models.tree_worker).
        self._trees_dir = files / "trees"

        self._device = _resolve_device(self._requested_device)
        logger.info(f"AgentCodeDetector: using device {self._device}")

        self._tokenizer = AutoTokenizer.from_pretrained(str(files / "tokenizer"))
        self._prefix = [
            self._tokenizer.cls_token_id,
            self._tokenizer.convert_tokens_to_ids("<encoder-only>"),
            self._tokenizer.sep_token_id,
        ]
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(str(files / "encoder_config.json")))
        self._model = _build_contrastive_module(encoder)
        self._model.load_state_dict(load_file(str(files / "contrastive.safetensors")))
        self._model.to(self._device).eval()
        self._loaded = True
        logger.info("AgentCodeDetector: loaded and ready")

    # ── Scoring ───────────────────────────────────────────────────────────────

    def score_batch_detailed(
        self,
        snippets: list[str],
        languages: list[str],
        kinds: list[str],
        batch_size: int = 32,
    ) -> list[Optional[AgentScore]]:
        """
        Score snippets and explain each score.

        `languages` holds "Python", "Java", "JavaScript" or "C++" per snippet,
        and `kinds` "function" or "class". Returns one entry per input, in input
        order: an AgentScore, or None for a blank snippet or an unsupported
        language.
        """
        if not (len(snippets) == len(languages) == len(kinds)):
            raise ValueError("snippets, languages and kinds must have the same length")
        if not self._loaded:
            self._load()

        results: list[Optional[AgentScore]] = [None] * len(snippets)
        valid = [
            i for i, (code, language) in enumerate(zip(snippets, languages))
            if code and str(code).strip() and language in TREE_FILES
        ]
        if not valid:
            return results

        aligned = {i: align(str(snippets[i]), languages[i]) for i in valid}
        deep_scores, truncated = self._contrastive([aligned[i] for i in valid], batch_size)
        deep_score = dict(zip(valid, deep_scores))
        was_truncated = dict(zip(valid, truncated))

        values = {}
        for i in valid:
            v = characteristics(aligned[i], languages[i])
            v["is a class"] = float(kinds[i] == "class")
            v[DEEP_MODEL_INPUT] = deep_score[i]
            values[i] = v

        members = {
            language: [i for i in valid if languages[i] == language] for language in TREE_FILES
        }
        members = {language: rows for language, rows in members.items() if rows}
        matrices = {
            TREE_FILES[language]: [[values[i][name] for name in self._feature_order[language]] for i in rows]
            for language, rows in members.items()
        }
        contributions = tree_worker.contributions(self._trees_dir, matrices)
        for language, rows in members.items():
            names = self._feature_order[language]
            for i, row in zip(rows, contributions[TREE_FILES[language]]):
                results[i] = self._explain(names, values[i], row, was_truncated[i])
        return results

    @staticmethod
    def _explain(names, values, contributions, truncated) -> AgentScore:
        """Turn one row of TreeSHAP contributions (last entry: the base) into an AgentScore."""
        log_odds = float(sum(contributions))
        deep = float(contributions[names.index(DEEP_MODEL_INPUT)])
        reasons = sorted(
            (
                Reason(name, round(float(values[name]), 4), round(float(points), 4))
                for name, points in zip(names, contributions[:-1])
                if name != DEEP_MODEL_INPUT
            ),
            key=lambda r: -abs(r.points),
        )
        return AgentScore(
            score=round(1.0 / (1.0 + math.exp(-log_odds)), 4),
            truncated=truncated,
            reasons=tuple(reasons[:TOP_REASONS]),
            deep_model=round(deep, 4),
        )

    def _contrastive(self, codes: list[str], batch_size: int) -> tuple[list[float], list[bool]]:
        """The contrastive model's P(agent-authored) per code, and whether each was truncated."""
        import torch

        token_ids, truncated = self._encode(codes)
        order = _length_sorted_order([len(ids) for ids in token_ids])
        pad_id = self._tokenizer.pad_token_id
        scores = [0.0] * len(codes)

        with torch.inference_mode():
            for start in range(0, len(order), batch_size):
                members = order[start : start + batch_size]
                width = max(len(token_ids[j]) for j in members)
                input_ids = torch.full((len(members), width), pad_id, dtype=torch.long)
                attention_mask = torch.zeros((len(members), width), dtype=torch.long)
                for row, j in enumerate(members):
                    n = len(token_ids[j])
                    input_ids[row, :n] = torch.tensor(token_ids[j], dtype=torch.long)
                    attention_mask[row, :n] = 1
                logits = self._model(input_ids.to(self._device), attention_mask.to(self._device))
                probs = logits.softmax(-1)[:, 1].float().cpu().tolist()
                for j, p in zip(members, probs):
                    scores[j] = float(p)
        return scores, truncated

    def _encode(self, codes: list[str]) -> tuple[list[list[int]], list[bool]]:
        """
        Token ids per code, laid out as <s> <encoder-only> </s> code </s>, at most 512 in all.

        Code is tokenized with a limit of MAX_CODE_TOKENS + 1: one token past
        the window tells "fits" from "does not fit" without tokenizing a huge
        snippet in full.
        """
        token_ids: list[list[int]] = []
        truncated: list[bool] = []
        sep = self._tokenizer.sep_token_id
        for start in range(0, len(codes), _TOKENIZE_CHUNK):
            encoded = self._tokenizer(
                codes[start : start + _TOKENIZE_CHUNK],
                add_special_tokens=False,
                max_length=MAX_CODE_TOKENS + 1,
                truncation=True,
                return_attention_mask=False,
                verbose=False,
            )["input_ids"]
            for ids in encoded:
                truncated.append(len(ids) > MAX_CODE_TOKENS)
                token_ids.append(self._prefix + ids[:MAX_CODE_TOKENS] + [sep])
        return token_ids, truncated
