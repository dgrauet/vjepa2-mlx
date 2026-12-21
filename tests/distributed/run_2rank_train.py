"""Standalone script for real 2-rank distributed JEPA training validation.

Run under mlx.launch:
    /opt/homebrew/bin/mlx.launch -n 2 --backend ring --python <VENV_PY> \
        tests/distributed/run_2rank_train.py

Or directly (single-process, prints notice and exits 0):
    PYTHONPATH=packages/vjepa2-core-mlx/src .venv/bin/python \
        tests/distributed/run_2rank_train.py

Validates that:
  - Each rank gets different data (seeded by rank).
  - After N steps with grad all-reduce, encoder+predictor params are IDENTICAL
    across ranks (cross-rank max diff < 1e-5).
  - EMA target params are also identical across ranks.

Exits with sys.exit(0) on success, sys.exit(1) on assertion failure.
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path
from typing import cast

# ---------------------------------------------------------------------------
# Ensure package src is on sys.path regardless of how the script is invoked.
# When run via mlx.launch, the cwd is not guaranteed; derive from __file__.
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent  # tests/distributed/
_REPO_ROOT = _SCRIPT_DIR.parent.parent  # vjepa2-mlx/
_PKG_SRC = _REPO_ROOT / "packages" / "vjepa2-core-mlx" / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import mlx.core as mx
import mlx.nn as mx_nn
import mlx.optimizers as mx_opt
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from vjepa2_core_mlx.models.predictor import VisionTransformerPredictor
from vjepa2_core_mlx.models.vision_transformer import VisionTransformer
from vjepa2_core_mlx.training.distributed import broadcast_params, init_distributed
from vjepa2_core_mlx.training.trainer import ema_update, make_train_step

# ---------------------------------------------------------------------------
# Tiny geometry — matches test_train_step_parity.py / test_overfit_one_batch.py
# ---------------------------------------------------------------------------
_EMBED_DIM = 64
_DEPTH_ENC = 12
_N_HEADS_ENC = 2
_PATCH = 16
_NUM_FRAMES = 4
_TUBELET = 2
_IMG = (32, 32)
_BATCH = 1
_N_OUT_DIST = 1

_PRED_EMBED_DIM = 48
_PRED_DEPTH = 4
_PRED_HEADS = 2

_LR = 5e-3
_BETAS = (0.9, 0.999)
_EPS = 1e-8
_WD = 1e-4
_MOMENTUM = 0.996

_N_STEPS = 5

_CLIP_SHAPE = (_BATCH, 3, _NUM_FRAMES, _IMG[0], _IMG[1])

# Fixed masks — same on both ranks (context + target patch indices).
# 32x32 / patch16 -> 4 patches/side -> 2 temporal frames -> 8 total patches.
_MASKS_ENC_NP = np.array([[0, 2, 4, 6, 7]], dtype="int32")  # (1, 5)
_MASKS_PRED_NP = np.array([[1, 3, 5]], dtype="int32")  # (1, 3)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _enc_kwargs():
    return dict(
        img_size=_IMG,
        patch_size=_PATCH,
        embed_dim=_EMBED_DIM,
        depth=_DEPTH_ENC,
        num_heads=_N_HEADS_ENC,
        num_frames=_NUM_FRAMES,
        tubelet_size=_TUBELET,
        use_rope=True,
        qkv_bias=True,
        n_output_distillation=_N_OUT_DIST,
        norm_layer=partial(mx_nn.LayerNorm, eps=1e-6),
        modality_embedding=False,
    )


def _pred_kwargs():
    return dict(
        img_size=_IMG,
        patch_size=_PATCH,
        embed_dim=_EMBED_DIM,
        predictor_embed_dim=_PRED_EMBED_DIM,
        depth=_PRED_DEPTH,
        num_heads=_PRED_HEADS,
        num_frames=_NUM_FRAMES,
        tubelet_size=_TUBELET,
        use_rope=True,
        use_mask_tokens=True,
        num_mask_tokens=2,
        qkv_bias=True,
        n_output_distillation=1,
        return_all_tokens=False,
        norm_layer=partial(mx_nn.LayerNorm, eps=1e-6),
        modality_embedding=False,
    )


def _build_models(seed: int):
    """Build encoder+predictor+target with a fixed numpy seed for reproducibility."""
    np.random.seed(seed)
    enc = VisionTransformer(**_enc_kwargs())
    pred = VisionTransformerPredictor(**_pred_kwargs())
    target = VisionTransformer(**_enc_kwargs())
    # Force materialisation so lazy init is fully computed.
    dummy = mx.array(np.zeros(_CLIP_SHAPE, dtype="float32"))
    _ = enc(dummy, training=False)
    mx.eval(enc.parameters(), pred.parameters(), target.parameters())
    return enc, pred, target


def _copy_enc_to_target(enc, target):
    """Initialise target encoder = online encoder (fine-tune init)."""
    enc_params = dict(tree_flatten(enc.parameters()))
    copied = [(k, mx.array(np.array(v))) for k, v in enc_params.items()]
    target.update(tree_unflatten(copied))
    mx.eval(target.parameters())


def _get_data(rank: int):
    """Return (clips, masks_enc, masks_pred) seeded differently per rank."""
    rng = np.random.default_rng(100 + rank)
    clip_np = rng.standard_normal(_CLIP_SHAPE).astype("float32")
    clips = [mx.array(clip_np)]
    masks_enc = [mx.array(_MASKS_ENC_NP)]
    masks_pred = [mx.array(_MASKS_PRED_NP)]
    return clips, masks_enc, masks_pred


def _max_cross_rank_param_diff(model, group, rank, world_size):
    """Compute the max absolute cross-rank parameter difference.

    Strategy: all_sum(p) across ranks, then on rank 0 compare to world_size*p.
    For identical params: all_sum == world_size * p, so diff == 0.
    Returns the max diff (float), only meaningful on rank 0.
    """
    flat = tree_flatten(model.parameters())
    max_diff = 0.0
    for _key, p in flat:
        p_sum = mx.distributed.all_sum(cast(mx.array, p), group=group)
        mx.eval(p_sum)
        if rank == 0:
            expected = world_size * p
            mx.eval(expected)
            diff_arr = mx.max(mx.abs(p_sum - expected))
            mx.eval(diff_arr)
            diff = float(np.array(diff_arr))
            if diff > max_diff:
                max_diff = diff
    return max_diff


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    # Step 1: Init distributed.
    group, rank, world_size = init_distributed()

    if world_size == 1:
        print(
            "NOTICE: world_size=1 (not launched via mlx.launch -n 2). Real 2-rank check skipped. Exiting 0.",
            flush=True,
        )
        sys.exit(0)

    # Step 2: Build models — same numpy seed on all ranks so initial random
    # weights are IDENTICAL before broadcast_params.
    enc, pred, target = _build_models(seed=0)
    _copy_enc_to_target(enc, target)

    # Step 3: broadcast_params to guarantee rank-0 weights dominate
    # (belt-and-suspenders on top of the identical seed).
    broadcast_params(enc, group, rank=rank)
    broadcast_params(pred, group, rank=rank)
    broadcast_params(target, group, rank=rank)

    # Step 4: Each rank gets DIFFERENT data (different random batch).
    clips, masks_enc, masks_pred = _get_data(rank)

    # Step 5: Build optimizer and step function with distributed group.
    opt = mx_opt.AdamW(
        learning_rate=_LR,
        betas=list(_BETAS),
        eps=_EPS,
        weight_decay=_WD,
        bias_correction=True,
    )
    step_fn = make_train_step(enc, pred, target, opt, loss_exp=1.0, group=group)

    # Step 6: Run N steps.
    final_loss = None
    for step_i in range(_N_STEPS):
        loss_val, _ = step_fn(clips, masks_enc, masks_pred)
        ema_update(target, enc, _MOMENTUM)
        final_loss = loss_val
        if rank == 0:
            print(f"  step {step_i:2d}  rank={rank}  loss={loss_val:.6f}", flush=True)

    # Step 7: Cross-rank param sync check on encoder + predictor + target.
    # Params must be IDENTICAL across ranks (diff should be ~0).
    max_diff_enc = _max_cross_rank_param_diff(enc, group, rank, world_size)
    max_diff_pred = _max_cross_rank_param_diff(pred, group, rank, world_size)
    max_diff_target = _max_cross_rank_param_diff(target, group, rank, world_size)

    # Print from every rank so the pytest wrapper can detect both size=2 lines.
    print(
        f"rank={rank} size={world_size} final_loss={final_loss:.6f}",
        flush=True,
    )

    if rank == 0:
        print(
            f"cross-rank param diff: "
            f"encoder={max_diff_enc:.3e}  "
            f"predictor={max_diff_pred:.3e}  "
            f"target={max_diff_target:.3e}",
            flush=True,
        )
        tol = 1e-5
        if max_diff_enc >= tol or max_diff_pred >= tol or max_diff_target >= tol:
            print(
                f"ASSERTION FAILED: cross-rank param diff exceeds {tol}. "
                f"encoder={max_diff_enc:.3e} predictor={max_diff_pred:.3e} "
                f"target={max_diff_target:.3e}",
                flush=True,
            )
            sys.exit(1)
        print(
            f"PASS: params synced across {world_size} ranks. "
            f"Max diff: enc={max_diff_enc:.3e} pred={max_diff_pred:.3e} "
            f"tgt={max_diff_target:.3e}",
            flush=True,
        )

    sys.exit(0)


if __name__ == "__main__":
    main()
