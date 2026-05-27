"""Parity test: one JEPA training step (MLX vs PyTorch).

Validates three assertions after ONE step on identical inputs + weights:
  (a) loss matches < 1e-4
  (b) every encoder+predictor param post-optimizer-step matches < 1e-3
  (c) every target_encoder param post-EMA matches < 1e-5

Config: tiny geometry (depth=12, embed_dim=64, heads=2, img_size=32, frames=4)
so the test runs fast.  Encoder ``n_output_distillation=1`` -> single hierarchical
level (D_hier=64).  Predictor ``depth=4``, ``predictor_embed_dim=48``,
``return_all_tokens=False``.

Weight copy: exact byte-copy of PyTorch state_dict -> MLX.  Conv3d in
``patch_embed.proj`` requires (O,I,D,H,W) -> (O,D,H,W,I) transpose.

Masks: fixed int32 arrays -- identical indices injected into both sides.

Failure isolation: if any assertion fails we compare h_target, z_pred, and
loss in order to identify the first diverging stage.

Run:
    PYTHONPATH=packages/vjepa2-core-mlx/src:.reference \\
        python3 -m pytest tests/parity/test_train_step_parity.py -q -s
"""

from __future__ import annotations

import copy
from functools import partial

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

import mlx.nn as mx_nn
import mlx.optimizers as mx_opt
import torch.nn as torch_nn
import torch.nn.functional as F
from _helpers import make_seeded_input  # ty: ignore[unresolved-import]
from mlx.utils import tree_flatten, tree_unflatten

# ---------------------------------------------------------------------------
# Tiny geometry config
# ---------------------------------------------------------------------------

_EMBED_DIM = 64
_DEPTH_ENC = 12  # must be 12/24/40/48 for reference PT
_N_HEADS_ENC = 2
_PATCH = 16
_NUM_FRAMES = 4
_TUBELET = 2
_IMG = (32, 32)
_BATCH = 1
_N_OUT_DIST = 1  # single hierarchical level -> D_hier = 64

_PRED_EMBED_DIM = 48
_PRED_DEPTH = 4
_PRED_HEADS = 2

# Masks: 5 context + 3 target = 8 = all patches (disjoint)
_MASKS_ENC_NP = np.array([[0, 2, 4, 6, 7]], dtype="int32")  # (1, 5)
_MASKS_PRED_NP = np.array([[1, 3, 5]], dtype="int32")  # (1, 3)

# Training hyperparams (matching upstream defaults from init_opt)
_LR = 1e-3
_BETAS = (0.9, 0.999)
_EPS = 1e-8
_WD = 1e-4
_MOMENTUM = 0.996

_CLIP_SHAPE = (_BATCH, 3, _NUM_FRAMES, _IMG[0], _IMG[1])


# ---------------------------------------------------------------------------
# Model construction helpers
# ---------------------------------------------------------------------------


def _enc_kwargs(norm_layer):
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
        norm_layer=norm_layer,
        modality_embedding=False,
    )


def _pred_kwargs(norm_layer):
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
        norm_layer=norm_layer,
        modality_embedding=False,
    )


def _build_pt():
    from app.vjepa_2_1.models.predictor import VisionTransformerPredictor as PTPRED  # ty: ignore[unresolved-import]
    from app.vjepa_2_1.models.vision_transformer import VisionTransformer as PTVIT  # ty: ignore[unresolved-import]

    pt_enc = PTVIT(**_enc_kwargs(partial(torch_nn.LayerNorm, eps=1e-6)))
    pt_enc.train(False)
    pt_target = copy.deepcopy(pt_enc)
    pt_target.train(False)
    pt_pred = PTPRED(**_pred_kwargs(partial(torch_nn.LayerNorm, eps=1e-6)))
    pt_pred.train(False)
    return pt_enc, pt_pred, pt_target


def _build_mx():
    from vjepa2_core_mlx.models.predictor import VisionTransformerPredictor as MXPRED
    from vjepa2_core_mlx.models.vision_transformer import VisionTransformer as MXVIT

    mx_enc = MXVIT(**_enc_kwargs(partial(mx_nn.LayerNorm, eps=1e-6)))
    mx_target = MXVIT(**_enc_kwargs(partial(mx_nn.LayerNorm, eps=1e-6)))
    mx_pred = MXPRED(**_pred_kwargs(partial(mx_nn.LayerNorm, eps=1e-6)))
    return mx_enc, mx_pred, mx_target


def _copy_pt_to_mx(pt_model, mx_model, conv3d_keys=None):
    """Byte-copy PyTorch state_dict into MLX model. Conv3d weights transposed."""
    sd = pt_model.state_dict()
    conv3d_keys = conv3d_keys or set()
    flat = []
    for k, v in sd.items():
        arr = np.ascontiguousarray(v.detach().cpu().float().numpy())
        if k in conv3d_keys:
            arr = arr.transpose(0, 2, 3, 4, 1)  # (O,I,D,H,W) -> (O,D,H,W,I)
        flat.append((k, mx.array(arr)))
    mx_model.update(tree_unflatten(flat))
    mx.eval(mx_model.parameters())


def _sync_weights(pt_enc, pt_pred, mx_enc, mx_pred, mx_target):
    """PT weights -> MLX encoder, predictor, target (target = copy of encoder)."""
    conv3d = {"patch_embed.proj.weight"}
    _copy_pt_to_mx(pt_enc, mx_enc, conv3d_keys=conv3d)
    _copy_pt_to_mx(pt_enc, mx_target, conv3d_keys=conv3d)
    _copy_pt_to_mx(pt_pred, mx_pred)


# ---------------------------------------------------------------------------
# PyTorch reference forward + step
# ---------------------------------------------------------------------------


def _pt_run_step(pt_enc, pt_pred, pt_target, clip_np):
    """Run one full PT step. Returns (loss_float, enc_params, pred_params, tgt_params)."""
    from src.masks.utils import apply_masks as pt_apply_masks  # ty: ignore[unresolved-import]

    clip_t = torch.from_numpy(clip_np)
    masks_enc_t = [torch.from_numpy(_MASKS_ENC_NP)]
    masks_pred_t = [torch.from_numpy(_MASKS_PRED_NP)]

    # forward_target (levels_predictor=1, stop-grad)
    with torch.no_grad():
        h = pt_target(clip_t, masks=None, training=True)  # (B, N, D)
        h_norm = F.layer_norm(h, (h.size(-1),))

    # forward_context
    pt_enc.train(True)
    pt_pred.train(True)

    # Build optimizer over enc+pred only (target excluded)
    pt_opt = torch.optim.AdamW(
        list(pt_enc.parameters()) + list(pt_pred.parameters()),
        lr=_LR,
        betas=_BETAS,
        eps=_EPS,
        weight_decay=_WD,
    )
    pt_opt.zero_grad()

    z = pt_enc(clip_t, masks=masks_enc_t, training=True)
    z_pred_raw, _ = pt_pred(z, masks_enc_t, masks_pred_t, mod="video")

    # loss_fn (d_weights=None, cls_loss=False)
    B = _BATCH
    n_masks = len(masks_pred_t)
    z_split = [z_pred_raw[i * B : (i + 1) * B] for i in range(n_masks)]
    h_masked = pt_apply_masks(h_norm, masks_pred_t, concat=False)
    loss = torch.tensor(0.0)
    n = 0
    for zij, hij in zip(z_split, h_masked, strict=False):
        loss = loss + torch.mean(torch.abs(zij - hij)) / 1.0
        n += 1
    loss = loss / n if n > 0 else loss

    loss.backward()
    pt_opt.step()

    # EMA update
    with torch.no_grad():
        for p_q, p_k in zip(pt_enc.parameters(), pt_target.parameters(), strict=False):
            p_k.data.mul_(_MOMENTUM).add_(p_q.data, alpha=1.0 - _MOMENTUM)

    enc_p = {k: v.detach().float().numpy() for k, v in pt_enc.named_parameters()}
    pred_p = {k: v.detach().float().numpy() for k, v in pt_pred.named_parameters()}
    tgt_p = {k: v.detach().float().numpy() for k, v in pt_target.named_parameters()}
    return float(loss.item()), enc_p, pred_p, tgt_p


# ---------------------------------------------------------------------------
# MLX step
# ---------------------------------------------------------------------------


def _mx_run_step(mx_enc, mx_pred, mx_target, clip_np):
    """Run one full MLX step. Returns (loss_float, enc_params, pred_params, tgt_params)."""
    from vjepa2_core_mlx.training.trainer import ema_update, make_train_step

    mx_opt_inst = mx_opt.AdamW(
        learning_rate=_LR,
        betas=_BETAS,
        eps=_EPS,
        weight_decay=_WD,
        bias_correction=True,  # matches PyTorch AdamW bias correction
    )
    step_fn = make_train_step(mx_enc, mx_pred, mx_target, mx_opt_inst, loss_exp=1.0)

    clips = [mx.array(clip_np)]
    masks_enc = [mx.array(_MASKS_ENC_NP)]
    masks_pred = [mx.array(_MASKS_PRED_NP)]

    loss_val, _ = step_fn(clips, masks_enc, masks_pred)

    # EMA update (caller's responsibility per trainer.py docstring)
    ema_update(mx_target, mx_enc, _MOMENTUM)

    enc_p = {k: np.array(v) for k, v in tree_flatten(mx_enc.parameters())}
    pred_p = {k: np.array(v) for k, v in tree_flatten(mx_pred.parameters())}
    tgt_p = {k: np.array(v) for k, v in tree_flatten(mx_target.parameters())}
    return float(loss_val), enc_p, pred_p, tgt_p


# ---------------------------------------------------------------------------
# Isolation helper (called on failure)
# ---------------------------------------------------------------------------


def _isolate(pt_enc, pt_pred, pt_target, mx_enc, mx_pred, mx_target, clip_np):
    """Compare h_target, z_pred, loss individually and print diagnostics."""
    from src.masks.utils import apply_masks as pt_apply_masks  # ty: ignore[unresolved-import]

    from vjepa2_core_mlx.masks.utils import apply_masks as mx_apply_masks

    print("\n--- ISOLATION ---")

    clip_t = torch.from_numpy(clip_np)
    masks_enc_t = [torch.from_numpy(_MASKS_ENC_NP)]
    masks_pred_t = [torch.from_numpy(_MASKS_PRED_NP)]

    # h_target
    with torch.no_grad():
        h_pt = pt_target(clip_t, masks=None, training=True)
        h_pt_norm = F.layer_norm(h_pt, (h_pt.size(-1),))

    h_mx_raw = mx_target(mx.array(clip_np), training=True)
    h_mx_norm = mx.fast.layer_norm(h_mx_raw, None, None, 1e-5)
    mx.eval(h_mx_norm)
    h_diff = float(np.max(np.abs(h_pt_norm.detach().numpy() - np.array(h_mx_norm))))
    print(f"  h_target   max_abs = {h_diff:.3e}")

    # z_pred
    with torch.no_grad():
        z_pt_enc = pt_enc(clip_t, masks=masks_enc_t, training=True)
        z_pt_pred, _ = pt_pred(z_pt_enc, masks_enc_t, masks_pred_t, mod="video")

    z_mx_enc = mx_enc(mx.array(clip_np), masks=[mx.array(_MASKS_ENC_NP)], training=True)
    z_mx_pred, _ = mx_pred(
        z_mx_enc,
        [mx.array(_MASKS_ENC_NP)],
        [mx.array(_MASKS_PRED_NP)],
        mod="video",
    )
    mx.eval(z_mx_pred)
    z_diff = float(np.max(np.abs(z_pt_pred.detach().numpy() - np.array(z_mx_pred))))
    print(f"  z_pred     max_abs = {z_diff:.3e}")

    # loss
    B = _BATCH
    n_masks = len(masks_pred_t)
    z_split_pt = [z_pt_pred[i * B : (i + 1) * B] for i in range(n_masks)]
    h_masked_pt = pt_apply_masks(h_pt_norm, masks_pred_t, concat=False)
    pt_loss_check = 0.0
    n = 0
    with torch.no_grad():
        for zij, hij in zip(z_split_pt, h_masked_pt, strict=False):
            pt_loss_check += float(torch.mean(torch.abs(zij - hij)).item())
            n += 1
    pt_loss_check /= n

    z_split_mx = [np.array(z_mx_pred)[i * B : (i + 1) * B] for i in range(n_masks)]
    h_mx_masked = mx_apply_masks(h_mx_norm, [mx.array(_MASKS_PRED_NP)], concat=False)
    mx.eval(h_mx_masked)
    mx_loss_check = 0.0
    n = 0
    for zij, hij in zip(z_split_mx, [np.array(h_mx_masked[0])], strict=False):
        mx_loss_check += float(np.mean(np.abs(zij - hij)))
        n += 1
    mx_loss_check /= n

    print(f"  loss check: pt={pt_loss_check:.6f}  mx={mx_loss_check:.6f}")
    print("--- END ISOLATION ---\n")


# ---------------------------------------------------------------------------
# Main test
# ---------------------------------------------------------------------------


@pytest.mark.parity
def test_train_step_parity():
    """One JEPA training step: (a) loss <1e-4, (b) params <1e-3, (c) EMA <1e-5."""
    clip_np = make_seeded_input(_CLIP_SHAPE, seed=42)

    pt_enc, pt_pred, pt_target = _build_pt()
    mx_enc, mx_pred, mx_target = _build_mx()
    _sync_weights(pt_enc, pt_pred, mx_enc, mx_pred, mx_target)

    pt_loss, pt_enc_p, pt_pred_p, pt_tgt_p = _pt_run_step(pt_enc, pt_pred, pt_target, clip_np)
    mx_loss, mx_enc_p, mx_pred_p, mx_tgt_p = _mx_run_step(mx_enc, mx_pred, mx_target, clip_np)

    print(f"\n  PT  loss = {pt_loss:.8f}")
    print(f"  MLX loss = {mx_loss:.8f}")

    # -----------------------------------------------------------------------
    # (a) Loss parity  < 1e-4
    # -----------------------------------------------------------------------
    loss_diff = abs(pt_loss - mx_loss)
    print(f"  loss delta = {loss_diff:.3e}")
    if loss_diff >= 1e-4:
        _isolate(pt_enc, pt_pred, pt_target, mx_enc, mx_pred, mx_target, clip_np)
    assert loss_diff < 1e-4, f"(a) loss diverges: pt={pt_loss:.8f} mx={mx_loss:.8f} delta={loss_diff:.3e}"

    # -----------------------------------------------------------------------
    # (b) Post-step param parity: encoder  < 1e-3
    # Conv3d weights: PT=(O,I,D,H,W), MLX=(O,D,H,W,I) -- transpose MLX back.
    # -----------------------------------------------------------------------
    _CONV3D_KEYS = {"patch_embed.proj.weight"}

    def _max_param_diff(pt_dict, mx_dict, conv3d_keys):
        max_d = 0.0
        worst = ""
        for k in pt_dict:
            if k not in mx_dict:
                continue
            mx_arr = mx_dict[k]
            if k in conv3d_keys:
                # MLX stored as (O,D,H,W,I); transpose to (O,I,D,H,W) for compare
                mx_arr = mx_arr.transpose(0, 4, 1, 2, 3)
            d = float(np.max(np.abs(pt_dict[k] - mx_arr)))
            if d > max_d:
                max_d = d
                worst = k
        return max_d, worst

    max_enc_diff, worst_enc = _max_param_diff(pt_enc_p, mx_enc_p, _CONV3D_KEYS)
    print(f"  encoder  param max_abs = {max_enc_diff:.3e}  (worst: {worst_enc})")
    assert max_enc_diff < 1e-3, f"(b) encoder param diverges: max_abs={max_enc_diff:.3e} key={worst_enc}"

    # -----------------------------------------------------------------------
    # (b) Post-step param parity: predictor  < 1e-3
    # Predictor has no conv weights.
    # -----------------------------------------------------------------------
    max_pred_diff, worst_pred = _max_param_diff(pt_pred_p, mx_pred_p, set())
    print(f"  predictor param max_abs = {max_pred_diff:.3e}  (worst: {worst_pred})")
    assert max_pred_diff < 1e-3, f"(b) predictor param diverges: max_abs={max_pred_diff:.3e} key={worst_pred}"

    # -----------------------------------------------------------------------
    # (c) Post-EMA target parity  < 1e-5
    # -----------------------------------------------------------------------
    max_tgt_diff, worst_tgt = _max_param_diff(pt_tgt_p, mx_tgt_p, _CONV3D_KEYS)
    print(f"  target   EMA  max_abs = {max_tgt_diff:.3e}  (worst: {worst_tgt})")
    assert max_tgt_diff < 1e-5, f"(c) EMA target diverges: max_abs={max_tgt_diff:.3e} key={worst_tgt}"

    print("\n  PASS: (a) loss, (b) params, (c) EMA all within spec.")
