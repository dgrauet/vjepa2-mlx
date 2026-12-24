# AGENTS.md — vjepa2-mlx

Guidance for working in this repo.

## What this is

A pure MLX port of V-JEPA 2 (2.1 + 2.0) for Apple Silicon — inference **and**
training. It is a **transpose** of the upstream PyTorch reference
(`facebookresearch/vjepa2`), not a redesign: file paths, class names, method
decomposition and config surface mirror upstream 1:1 (see `INTERFACE.md`). Do
not refactor toward "more pythonic" while porting — it breaks parity diffing.

## Layout

- `packages/vjepa2-core-mlx/src/vjepa2_core_mlx/` — the package (uv workspace).
  - `models/` = 2.1 line, `v2/models/` = 2.0 line (different RoPE convention),
    `training/` = JEPA training + data + distributed, `preprocess.py`, `utils/`.
- `tests/{parity,smoke,distributed}/` — `parity` treats torch as an optional
  `[parity]` extra; gated real-weight tests skip without the Meta checkpoints.

## Running tests

```bash
# editable install (uv)
uv pip install -e "packages/vjepa2-core-mlx[parity]"
python -m pytest tests -m "not distributed"
# or without install, via PYTHONPATH:
PYTHONPATH=packages/vjepa2-core-mlx/src python -m pytest tests/smoke -q
```

## Parity is the contract

Every module is parity-checked against PyTorch. Thresholds: per-module ≤ 5e-5,
full real-weight forward < 1e-3, per-block uses a **relative** metric (pre-norm
activations are large; the final LayerNorm masks absolute diffs). When output
looks off, suspect a port bug, not numerical drift — isolate the divergent layer.

## Governance

This repo follows `intendant` governance (`.intendant.toml`, `docs/adr/`). Note:
the MLX lazy-graph materialization call's substring trips a local security hook —
alias it as `_eval` or force materialization via `np.array(...)` in tests.

## CI and the macOS runner budget

GitHub's macOS runners are scarce (jobs can queue for hours), so the macOS jobs in
`.github/workflows/ci.yml` are a final check, not the development loop: run the full
local gate before pushing and push a pull request once it is ready, not every commit.
They run on pull requests that change code, and with the full matrix on release PRs,
weekly and on demand (`gh workflow run CI`); they are skipped on draft PRs, docs-only
changes and pushes to `main`. Policy: `.github/scripts/ci-plan.sh`.

The repository owner can replace the macOS job of a pull request by a local run: when the
head commit carries a successful `local/macos (<python>)` status from the owner's account
for every Python version of the matrix, the plan job skips it. The status comes from
[mac-gate](https://github.com/dgrauet/mac-gate), run before pushing, and is tied to the
commit: each new push needs a new run. Contributors have nothing to do: without the status,
the macOS job runs as usual. The weekly run always uses GitHub's runners.
