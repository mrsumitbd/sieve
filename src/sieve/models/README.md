# sieve/models/

`agent_detector.py` defines `AgentCodeDetector`, which returns P(agent-authored)
for a code snippet, the detector's estimated probability that an AI coding agent
wrote it, together with the reasons behind the score. It fills the
`agent_score`, `agent_score_reasons`, `agent_score_deep_model` and
`agent_score_truncated` fields on function and class records.

## Parts

- A contrastive model (UniXcoder encoder, mean pooling, projector and a
  two-class head) gives its own score.
- `characteristics.py` measures about 35 named characteristics of the snippet.
  Their values must match the ones the released tree models were trained on.
- One LightGBM tree model per language combines both. Its TreeSHAP values are
  the points behind each score.
- `tree_worker.py` runs the tree models in a separate Python process: on macOS,
  torch and lightgbm crash or hang when they share one.

## Files

- The detector's files are in the `agent-detector/` folder of the Hugging Face
  Hub repo `HF_REPO_ID = "mrahman2025/sieve-llm-classifier"`, at the pinned
  revision `HF_REVISION`.
- They are downloaded lazily with `hf_hub_download` on first use, cached by
  `huggingface_hub`, and checked against the folder's `SHA256SUMS`. Only
  weights, tree models and tokenizer files are downloaded, never code.
- If `artifacts/agent-detector/` holds every file in `DETECTOR_FILES`, it is
  used instead of downloading. The `artifacts/` folder is git-ignored.

## Interface

- `AgentCodeDetector.load(model_dir=None, hf_token=None, device=None)` loads
  the detector.
- `score_batch_detailed(snippets, languages, kinds)` returns one `AgentScore`
  per snippet (`score`, `truncated`, `reasons`, `deep_model`), or `None` for a
  blank snippet or an unsupported language.

## Pipeline use

Scoring is Phase 5 of `sieve/pipeline.py` and runs only when
`annotate_agent_score` is enabled (default `False`). A failure to load or score
is non-fatal: the error is reported through the progress callback and the run
continues. The four fields are `null` when annotation is off or failed.

`hf_token` is optional. It can be set in the config file or through the API, and
the CLI reads it from the `HF_TOKEN` environment variable when the config does
not set it (there is no `--hf-token` flag). The web UI does not read it.

## Dependencies

`torch`, `transformers`, `huggingface_hub`, `safetensors` and `lightgbm` are
listed in `requirements.txt`, not in the `dependencies` of `pyproject.toml`.
