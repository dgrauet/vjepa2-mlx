"""Full-encoder PyTorch <-> MLX parity for the V-JEPA 2.1 ViT RoPE shell.

Exercises the WHOLE forward path of ``VisionTransformer`` end-to-end:

    PatchEmbed3D (Conv3d) -> +video_mod_embed -> 12x RoPE Block -> norms_block

at a small-but-complete ViT geometry so every code path the released ViT-L
encoder uses is hit, just at a tiny width:

    img_size=(32, 32), patch_size=16        -> 2x2 spatial grid
    num_frames=4, tubelet_size=2            -> T' = 2 temporal positions
    embed_dim=128, num_heads=2              -> head_dim = 64 (matches ViT-L)
    depth=12, use_rope=True                 -> hierarchical_layers = [2,5,8,11]

  => N = T' * H_patches * W_patches = 2 * 2 * 2 = 8 tokens.

head_dim=64 reproduces the ViT-L per-axis RoPE split (20/20/20 + 4 unrotated
tail dims, INTERFACE trap #2). depth=12 is in the MLX-allowed depth set and
gives the same hierarchical bookkeeping shape (4 levels) as the real encoder.

Two cases:
  * default forward  -> compares the global output ``norms_block[-1](x)``,
    shape (1, N, embed_dim).
  * return_hierarchical=True -> compares the dense concat of the 4 normed
    hierarchical levels, shape (1, N, 4*embed_dim).

The upstream PyTorch ``VisionTransformer`` (imported from the vendored
``.reference/app/vjepa_2_1/...``) is the oracle. We seed the input ONCE in
numpy and inject it into both sides (MLX RNG != torch RNG). PT weights are
copied into MLX after construction, so the random ``_init_weights`` /
``_rescale_blocks`` that upstream runs at construction are mirrored exactly.

INPUT LAYOUT: both sides take CHANNELS-FIRST (1, 3, 4, 32, 32) -- the MLX
encoder transposes to channels-last internally right before the conv, exactly
as documented at the top of ``vision_transformer.py``.

Threshold: fp32, ~12 layers deep -> max_abs < 1e-3. On failure we ISOLATE the
divergent stage (patch_embed+modality, then per-block) and report rather than
relax the bound.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

pytestmark = pytest.mark.parity

pytest.importorskip("torch")

import mlx.core as mx
import torch
from _helpers import (  # ty: ignore[unresolved-import]
    assert_parity,
    make_seeded_input,
    mx_to_np,
)

mx_vit_mod = pytest.importorskip(
    "vjepa2_core_mlx.models.vision_transformer",
    reason="MLX vision_transformer.py not ported yet",
)

import mlx.nn as mlx_nn
import torch.nn as torch_nn
from app.vjepa_2_1.models.vision_transformer import (  # ty: ignore[unresolved-import]
    VisionTransformer as PTVisionTransformer,
)

MXVisionTransformer = mx_vit_mod.VisionTransformer

_eval = mx.eval  # MLX lazy-graph materialization (not Python eval)


# --------------------------------------------------------------------------- #
# Small-but-full config.
# --------------------------------------------------------------------------- #

_EMBED_DIM = 128
_DEPTH = 12
_NUM_HEADS = 2
_PATCH = 16
_NUM_FRAMES = 4
_TUBELET = 2
_IMG = (32, 32)

# Derived token geometry: T' * (32/16) * (32/16) = 2 * 2 * 2 = 8.
_N = (_NUM_FRAMES // _TUBELET) * (_IMG[0] // _PATCH) * (_IMG[1] // _PATCH)

_INPUT_SHAPE = (1, 3, _NUM_FRAMES, _IMG[0], _IMG[1])  # channels-first video

_THRESHOLD = 1e-3


def _common_kwargs(norm_layer):
    return dict(
        img_size=_IMG,
        patch_size=_PATCH,
        embed_dim=_EMBED_DIM,
        depth=_DEPTH,
        num_heads=_NUM_HEADS,
        num_frames=_NUM_FRAMES,
        tubelet_size=_TUBELET,
        use_rope=True,
        qkv_bias=True,
        norm_layer=norm_layer,
    )


def _build_pair(copy_pt_into_mx):
    """Construct both encoders and transplant PT weights -> MLX.

    The Conv3d ``patch_embed.proj.weight`` needs the (O,I,D,H,W)->(O,D,H,W,I)
    transpose; everything else (Linear/LayerNorm, the bare img/video_mod_embed
    params, the blocks.* and norms_block.* lists) is byte-identical layout and
    copies straight across by name -- the MLX param tree keys already match the
    PT state_dict keys 1:1 (verified: 156 params each side).
    """
    pt = PTVisionTransformer(**_common_kwargs(partial(torch_nn.LayerNorm, eps=1e-6)))
    pt.train(False)

    mxm = MXVisionTransformer(**_common_kwargs(partial(mlx_nn.LayerNorm, eps=1e-6)))

    copy_pt_into_mx(
        pt,
        mxm,
        conv_ndim_by_key={"patch_embed.proj.weight": 3},  # Conv3d (num_frames>1)
    )
    return pt, mxm


def _run_pt(pt, x_np, return_hierarchical=False):
    pt.return_hierarchical = return_hierarchical
    with torch.no_grad():
        out = pt(torch.from_numpy(x_np))
    return out


def _run_mx(mxm, x_np, return_hierarchical=False):
    mxm.return_hierarchical = return_hierarchical
    out = mxm(mx.array(x_np))
    _eval(out)
    return out


def test_encoder_global_parity(copy_pt_into_mx):
    """Default (global) encoder output: norms_block[-1](x)."""
    x_np = make_seeded_input(_INPUT_SHAPE, seed=1234)
    pt, mxm = _build_pair(copy_pt_into_mx)

    pt_out = _run_pt(pt, x_np, return_hierarchical=False)
    mx_out = _run_mx(mxm, x_np, return_hierarchical=False)

    assert tuple(pt_out.shape) == (1, _N, _EMBED_DIM), pt_out.shape

    try:
        assert_parity(pt_out, mx_out, threshold=_THRESHOLD, name="encoder.global")
    except AssertionError:
        _isolate_and_report(copy_pt_into_mx, x_np)
        raise


def test_encoder_hierarchical_parity(copy_pt_into_mx):
    """Dense hierarchical output: concat of 4 normed levels -> (1, N, 4*D)."""
    x_np = make_seeded_input(_INPUT_SHAPE, seed=1234)
    pt, mxm = _build_pair(copy_pt_into_mx)

    pt_out = _run_pt(pt, x_np, return_hierarchical=True)
    mx_out = _run_mx(mxm, x_np, return_hierarchical=True)

    assert tuple(pt_out.shape) == (1, _N, 4 * _EMBED_DIM), pt_out.shape

    try:
        assert_parity(pt_out, mx_out, threshold=_THRESHOLD, name="encoder.hierarchical")
    except AssertionError:
        _isolate_and_report(copy_pt_into_mx, x_np)
        raise


# --------------------------------------------------------------------------- #
# Divergence isolation: only runs if a parity assertion above fails. Walks the
# forward path in lockstep and reports the FIRST stage whose max_abs exceeds the
# threshold, so a regression points straight at the broken layer instead of just
# "the encoder is wrong".
# --------------------------------------------------------------------------- #


def _isolate_and_report(copy_pt_into_mx, x_np):
    pt, mxm = _build_pair(copy_pt_into_mx)
    pt.train(False)

    lines = ["", "=== encoder divergence isolation (max_abs per stage) ==="]

    def cmp(name, pt_t, mx_t):
        a = pt_t.detach().cpu().float().numpy()
        b = mx_to_np(mx_t)
        if a.shape != b.shape:
            lines.append(f"  {name:28s} SHAPE MISMATCH pt={a.shape} mx={b.shape}")
            return
        m = float(np.abs(a - b).max())
        flag = "  <-- FIRST DIVERGENCE" if m >= _THRESHOLD else ""
        lines.append(f"  {name:28s} max_abs={m:.3e}{flag}")

    T = _NUM_FRAMES // _TUBELET
    H_patches = _IMG[0] // _PATCH
    W_patches = _IMG[1] // _PATCH

    with torch.no_grad():
        # --- patch_embed + modality embed ---
        x_pt = pt.patch_embed(torch.from_numpy(x_np))
        x_pt = x_pt + pt.video_mod_embed.repeat(x_pt.shape[0], 1, 1)

        x_mx = mxm.patch_embed(mx.transpose(mx.array(x_np), (0, 2, 3, 4, 1)))
        x_mx = x_mx + mxm.video_mod_embed
        cmp("patch_embed+modality", x_pt, x_mx)

        # --- per-block ---
        for i in range(_DEPTH):
            x_pt, _ = pt.blocks[i](
                x_pt,
                mask=None,
                T=T,
                H_patches=H_patches,
                W_patches=W_patches,
                return_attn=False,
                mode="video",
            )
            x_mx, _ = mxm.blocks[i](
                x_mx,
                mask=None,
                T=T,
                H_patches=H_patches,
                W_patches=W_patches,
                return_attn=False,
                mode="video",
            )
            _eval(x_mx)
            cmp(f"after block {i}", x_pt, x_mx)

        # --- final global norm ---
        g_pt = pt.norms_block[-1](x_pt)
        g_mx = mxm.norms_block[-1](x_mx)
        _eval(g_mx)
        cmp("norms_block[-1] (global)", g_pt, g_mx)

    print("\n".join(lines))
