"""Phase 4a smoke tests: JEPA training loop actually learns + resume/fine-tune path.

Two tests:

1. ``test_overfit_one_batch``
   Run N steps on ONE fixed batch with fixed masks.  Assert the final loss is
   strictly lower than the initial loss (e.g. < 50 % of step-0 loss), proving
   the loop can overfit a single batch.

2. ``test_resume_finetune_path``
   Build encoder + predictor, set target = copy of encoder (the fine-tuning
   initialisation: target starts identical to the online encoder).  Run ONE
   step + ema_update.  Assert:
     * loss is finite
     * target parameters moved toward the updated encoder (EMA applied)
   This exercises the resume / continue-training code path without needing real
   checkpoint weights.

Config: tiny geometry kept identical to test_train_step_parity.py so tests
run quickly on CPU (embed_dim=64, depth=12, img=32x32, 4 frames).

Run::

    PYTHONPATH=packages/vjepa2-core-mlx/src \\
        python3 -m pytest tests/smoke/test_overfit_one_batch.py -q -s
"""

from __future__ import annotations

import copy
import math
from functools import partial

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx_nn = pytest.importorskip("mlx.nn")
mx_opt = pytest.importorskip("mlx.optimizers")

from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402

# ---------------------------------------------------------------------------
# Tiny geometry — mirrors test_train_step_parity.py
# ---------------------------------------------------------------------------

_EMBED_DIM = 64
_DEPTH_ENC = 12          # must be 12/24/40/48 for reference PT (mlx ViT allowed values)
_N_HEADS_ENC = 2
_PATCH = 16
_NUM_FRAMES = 4
_TUBELET = 2
_IMG = (32, 32)
_BATCH = 1
_N_OUT_DIST = 1          # single hierarchical level -> D_hier = 64

_PRED_EMBED_DIM = 48
_PRED_DEPTH = 4
_PRED_HEADS = 2

# Fixed masks: 5 context + 3 target  (32x32 / patch16 -> 4 patches/side -> 2 temporal -> 8 total)
_MASKS_ENC_NP = np.array([[0, 2, 4, 6, 7]], dtype="int32")   # (1, 5)
_MASKS_PRED_NP = np.array([[1, 3, 5]], dtype="int32")          # (1, 3)

# Training hyper-params
_LR = 5e-3          # larger than production to speed up overfit
_BETAS = (0.9, 0.999)
_EPS = 1e-8
_WD = 1e-4
_MOMENTUM = 0.996

_CLIP_SHAPE = (_BATCH, 3, _NUM_FRAMES, _IMG[0], _IMG[1])

# ---------------------------------------------------------------------------
# Model construction helpers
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


def _build_models():
    """Return (encoder, predictor, target_encoder) with random-init weights."""
    from vjepa2_core_mlx.models.vision_transformer import VisionTransformer
    from vjepa2_core_mlx.models.predictor import VisionTransformerPredictor

    enc = VisionTransformer(**_enc_kwargs())
    pred = VisionTransformerPredictor(**_pred_kwargs())
    target = VisionTransformer(**_enc_kwargs())
    return enc, pred, target


def _copy_enc_to_target(enc, target):
    """Copy all encoder params into target (fine-tuning init: target = online encoder)."""
    enc_params = dict(tree_flatten(enc.parameters()))
    copied = [(k, mx.array(np.array(v))) for k, v in enc_params.items()]
    target.update(tree_unflatten(copied))
    # Materialize via side-effect (sum forces lazy graph, result discarded)
    _ = float(mx.sum(mx.concatenate([v.reshape(-1) for _, v in copied[:1]])))


def _make_step_fn(enc, pred, target, lr=_LR):
    """Build an AdamW optimizer + step function."""
    from vjepa2_core_mlx.training.trainer import make_train_step

    opt = mx_opt.AdamW(
        learning_rate=lr,
        betas=_BETAS,
        eps=_EPS,
        weight_decay=_WD,
        bias_correction=True,
    )
    step_fn = make_train_step(enc, pred, target, opt, loss_exp=1.0)
    return step_fn


def _fixed_inputs():
    """Return fixed (clips, masks_enc, masks_pred) for overfit loop."""
    rng = np.random.default_rng(42)
    clip_np = rng.standard_normal(_CLIP_SHAPE).astype("float32")
    clips = [mx.array(clip_np)]
    masks_enc = [mx.array(_MASKS_ENC_NP)]
    masks_pred = [mx.array(_MASKS_PRED_NP)]
    return clips, masks_enc, masks_pred


# ---------------------------------------------------------------------------
# Test 1: overfit one batch
# ---------------------------------------------------------------------------

@pytest.mark.smoke
def test_overfit_one_batch():
    """Training loop overfits a single fixed batch in <=50 steps.

    Asserts:
      * Every loss value is finite (no NaN/Inf explosion).
      * losses[-1] < 0.5 * losses[0]  (clear decrease, not just noise).
    """
    from vjepa2_core_mlx.training.trainer import ema_update

    N_STEPS = 40

    enc, pred, target = _build_models()
    _copy_enc_to_target(enc, target)

    step_fn = _make_step_fn(enc, pred, target)
    clips, masks_enc, masks_pred = _fixed_inputs()

    losses = []
    print()
    for i in range(N_STEPS):
        loss_val, _ = step_fn(clips, masks_enc, masks_pred)
        ema_update(target, enc, _MOMENTUM)
        losses.append(loss_val)
        if i % 5 == 0 or i == N_STEPS - 1:
            print(f"  step {i:3d}  loss = {loss_val:.6f}")

    print(f"\n  loss curve: {losses[0]:.4f} → {losses[-1]:.4f}")

    # All values must be finite
    for i, lv in enumerate(losses):
        assert math.isfinite(lv), f"loss at step {i} is not finite: {lv}"

    # Loss must have dropped by at least 50 %
    assert losses[-1] < 0.5 * losses[0], (
        f"Overfit failed: loss did not decrease sufficiently.\n"
        f"  losses[0]  = {losses[0]:.6f}\n"
        f"  losses[-1] = {losses[-1]:.6f}\n"
        f"  ratio      = {losses[-1] / losses[0]:.3f}  (expected < 0.5)"
    )


# ---------------------------------------------------------------------------
# Test 2: resume / fine-tune code path
# ---------------------------------------------------------------------------

@pytest.mark.smoke
def test_resume_finetune_path():
    """Fine-tuning init: target starts equal to the online encoder.

    Simulates the resume / fine-tune scenario where a checkpoint is loaded
    and the target encoder is initialised from the same weights as the online
    encoder (before any EMA divergence has occurred).

    Asserts after ONE step + EMA:
      * loss is finite
      * target params are NOT identical to encoder params (EMA was applied)
      * target params are NOT identical to original encoder params (encoder
        was updated by the optimiser step)
    """
    from vjepa2_core_mlx.training.trainer import ema_update

    enc, pred, target = _build_models()

    # Fine-tuning init: target starts as a copy of the online encoder.
    _copy_enc_to_target(enc, target)

    # Snapshot the initial encoder weights BEFORE the step
    enc_params_before = {
        k: np.array(v)
        for k, v in tree_flatten(enc.parameters())
    }
    target_params_before = {
        k: np.array(v)
        for k, v in tree_flatten(target.parameters())
    }

    # Verify target == encoder at init (sanity check for the test setup)
    for k in enc_params_before:
        diff = np.max(np.abs(enc_params_before[k] - target_params_before[k]))
        assert diff == 0.0, (
            f"Init failed: encoder and target diverge at '{k}' before any step "
            f"(max_abs={diff:.2e})"
        )

    step_fn = _make_step_fn(enc, pred, target)
    clips, masks_enc, masks_pred = _fixed_inputs()

    # ONE training step
    loss_val, _ = step_fn(clips, masks_enc, masks_pred)

    # EMA update
    ema_update(target, enc, _MOMENTUM)

    print(f"\n  resume/fine-tune step: loss = {loss_val:.6f}")

    # 1. Loss must be finite
    assert math.isfinite(loss_val), f"Loss is not finite: {loss_val}"

    # 2. Read back target params after EMA
    target_params_after = {
        k: np.array(v)
        for k, v in tree_flatten(target.parameters())
    }
    enc_params_after = {
        k: np.array(v)
        for k, v in tree_flatten(enc.parameters())
    }

    # 3. Target params must differ from their initial values (EMA moved them)
    max_target_delta = max(
        np.max(np.abs(target_params_after[k] - target_params_before[k]))
        for k in target_params_after
    )
    assert max_target_delta > 0.0, (
        "EMA update did not move target params (target is still identical to init)"
    )
    print(f"  target param max delta after EMA = {max_target_delta:.3e}")

    # 4. Target params must differ from the updated encoder (EMA is not a hard copy)
    max_enc_target_diff = max(
        np.max(np.abs(enc_params_after[k] - target_params_after[k]))
        for k in enc_params_after
    )
    assert max_enc_target_diff > 0.0, (
        "Target params are identical to encoder params after EMA — "
        "EMA behaved like a hard copy (momentum=1.0 would do this)"
    )
    print(f"  enc vs target max diff after EMA = {max_enc_target_diff:.3e}")

    print("  PASS: one-step + EMA on fine-tune init completed correctly.")
