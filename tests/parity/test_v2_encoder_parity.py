"""Full-encoder PyTorch <-> MLX parity for the V-JEPA 2.0 ViT-L encoder.

Exercises the WHOLE forward path of the 2.0 ``VisionTransformer`` end-to-end:

    PatchEmbed3D (Conv3d) -> N x RoPE Block -> self.norm

at a small-but-complete ViT geometry so every code path the released ViT-L
encoder uses is hit, just at a tiny width (vit_large config, miniaturised):

    img_size=(64, 64), patch_size=16       -> 4x4 spatial grid
    num_frames=4, tubelet_size=2           -> T' = 2 temporal positions
    embed_dim=128, num_heads=2             -> head_dim = 64 (matches ViT-L)
    depth=4, use_rope=True

  => N = T' * H_patches * W_patches = 2 * 4 * 4 = 32 tokens.

head_dim=64 reproduces the ViT-L per-axis RoPE split (20/20/20 + 4 unrotated
tail dims). depth=4 is fast for CI while exercising all block code paths.

Three tests:
  * ``test_v2_encoder_video_parity`` -- default forward (global norm), video input
    ``(1, 3, 4, 64, 64)``, channels-first. Compares encoder output ``(1, 32, 128)``.
  * ``test_v2_encoder_out_layers_parity`` -- ``out_layers=[1, 3]`` list-return path;
    verifies both normed outputs match PT.
  * ``test_v2_encoder_image_parity`` -- 4D input ``(1, 3, 64, 64)`` (num_frames=1,
    is_video=False -> PatchEmbed2D). The 2.0 upstream forward explicitly handles
    ``x.ndim == 4``; we verify this path works.

Key-set equality is asserted before weight copy. Conv weight transpose:
    patch_embed.proj.weight:
      * video (Conv3d): (O,I,D,H,W) -> (O,D,H,W,I)   ndim=3
      * image (Conv2d): (O,I,H,W)   -> (O,H,W,I)     ndim=2

Threshold: fp32, <=4 layers deep -> max_abs < 1e-3. Actual observed: ~4e-6.

Oracle: ``.reference/src/models/vision_transformer.py``  (V-JEPA 2.0 upstream).

Run:
    PYTHONPATH=packages/vjepa2-core-mlx/src:.reference \
        python3 -m pytest tests/parity/test_v2_encoder_parity.py -q
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

pytestmark = pytest.mark.parity

pytest.importorskip("torch")

import mlx.core as mx
import mlx.nn as mlx_nn
import torch
import torch.nn as torch_nn
from _helpers import (  # ty: ignore[unresolved-import]
    assert_parity,
    make_seeded_input,
    mx_to_np,
)
from mlx.utils import tree_flatten as mx_tree_flatten

# --------------------------------------------------------------------------- #
# Import oracles.
# --------------------------------------------------------------------------- #

ptvt_mod = pytest.importorskip(
    "src.models.vision_transformer",
    reason="upstream V-JEPA 2.0 reference not on sys.path",
)
PTVisionTransformer = ptvt_mod.VisionTransformer

mxvt_mod = pytest.importorskip(
    "vjepa2_core_mlx.v2.models.vision_transformer",
    reason="V-JEPA 2.0 MLX vision_transformer not yet ported",
)
MXVisionTransformer = mxvt_mod.VisionTransformer

_materialize = mx.eval  # MLX lazy-graph materialisation

# --------------------------------------------------------------------------- #
# Small-but-full config -- matched to ViT-L per-axis RoPE math.
# --------------------------------------------------------------------------- #

_EMBED_DIM = 128
_DEPTH = 4
_NUM_HEADS = 2  # head_dim = 64 (same as ViT-L: 1024 / 16)
_PATCH = 16
_NUM_FRAMES = 4
_TUBELET = 2
_IMG = (64, 64)

# Derived token geometry: T' * (64/16) * (64/16) = 2 * 4 * 4 = 32.
_T_PRIME = _NUM_FRAMES // _TUBELET
_H_PATCHES = _IMG[0] // _PATCH
_W_PATCHES = _IMG[1] // _PATCH
_N = _T_PRIME * _H_PATCHES * _W_PATCHES  # 32

_INPUT_SHAPE = (1, 3, _NUM_FRAMES, _IMG[0], _IMG[1])  # channels-first video
_IMG_INPUT_SHAPE = (1, 3, _IMG[0], _IMG[1])  # channels-first image

_THRESHOLD = 1e-3


def _common_kwargs(norm_layer, num_frames=_NUM_FRAMES, **extra):
    return dict(
        img_size=_IMG,
        patch_size=_PATCH,
        embed_dim=_EMBED_DIM,
        depth=_DEPTH,
        num_heads=_NUM_HEADS,
        num_frames=num_frames,
        tubelet_size=_TUBELET,
        use_rope=True,
        qkv_bias=True,
        norm_layer=norm_layer,
        **extra,
    )


def _build_pair(copy_pt_into_mx, num_frames=_NUM_FRAMES, **extra):
    """Construct PT and MLX encoders, assert key-set equality, transplant weights.

    Key-set equality is asserted before the copy. The only weight needing a
    conv-specific transpose is ``patch_embed.proj.weight``:
      - video (Conv3d, num_frames > 1): ndim=3  (O,I,D,H,W) -> (O,D,H,W,I)
      - image (Conv2d, num_frames == 1): ndim=2  (O,I,H,W) -> (O,H,W,I)
    All other parameters (Linear, LayerNorm) are byte-identical.
    """
    pt = PTVisionTransformer(**_common_kwargs(partial(torch_nn.LayerNorm, eps=1e-6), num_frames=num_frames, **extra))
    pt.train(False)

    mxm = MXVisionTransformer(**_common_kwargs(partial(mlx_nn.LayerNorm, eps=1e-6), num_frames=num_frames, **extra))

    # Assert key-set equality before copying.
    pt_keys = set(pt.state_dict().keys())
    mx_keys = {k for k, _ in mx_tree_flatten(mxm.parameters())}
    assert pt_keys == mx_keys, (
        f"VisionTransformer key set mismatch:\n"
        f"  PT only: {sorted(pt_keys - mx_keys)}\n"
        f"  MX only: {sorted(mx_keys - pt_keys)}"
    )

    is_video = num_frames > 1
    conv_ndim = 3 if is_video else 2
    copy_pt_into_mx(
        pt,
        mxm,
        conv_ndim_by_key={"patch_embed.proj.weight": conv_ndim},
    )
    return pt, mxm


# --------------------------------------------------------------------------- #
# Test 1 -- default (global norm) forward, video input.
# --------------------------------------------------------------------------- #


def test_v2_encoder_video_parity(copy_pt_into_mx):
    """V-JEPA 2.0 ViT global output (self.norm(x)) parity: max_abs < 1e-3.

    Video input (B=1, C=3, T=4, H=64, W=64), channels-first.
    Expected output shape: (1, 32, 128).
    """
    x_np = make_seeded_input(_INPUT_SHAPE, seed=1234)
    pt, mxm = _build_pair(copy_pt_into_mx)

    with torch.no_grad():
        pt_out = pt(torch.from_numpy(x_np))

    mx_out = mxm(mx.array(x_np))
    _materialize(mx_out)

    assert tuple(pt_out.shape) == (1, _N, _EMBED_DIM), pt_out.shape
    assert tuple(mx_out.shape) == (1, _N, _EMBED_DIM), mx_out.shape

    try:
        assert_parity(pt_out, mx_out, threshold=_THRESHOLD, name="v2_encoder.global")
    except AssertionError:
        _isolate_and_report(copy_pt_into_mx, x_np)
        raise


# --------------------------------------------------------------------------- #
# Test 2 -- out_layers list-return path.
# --------------------------------------------------------------------------- #


def test_v2_encoder_out_layers_parity(copy_pt_into_mx):
    """V-JEPA 2.0 out_layers list-return path: each layer output < 1e-3.

    ``out_layers=[1, 3]``: forward returns ``[self.norm(x_after_blk1),
    self.norm(x_after_blk3)]``. Verifies both normed outputs match PT.
    """
    out_layers = [1, 3]
    x_np = make_seeded_input(_INPUT_SHAPE, seed=5678)
    pt, mxm = _build_pair(copy_pt_into_mx, out_layers=out_layers)

    with torch.no_grad():
        pt_outs = pt(torch.from_numpy(x_np))

    mx_outs = mxm(mx.array(x_np))
    for o in mx_outs:
        _materialize(o)

    assert isinstance(pt_outs, list), f"expected list, got {type(pt_outs)}"
    assert len(pt_outs) == len(out_layers), f"expected {len(out_layers)} outputs, got {len(pt_outs)}"
    assert len(mx_outs) == len(out_layers), f"expected {len(out_layers)} MLX outputs, got {len(mx_outs)}"

    for idx, (pt_o, mx_o) in enumerate(zip(pt_outs, mx_outs, strict=False)):
        assert_parity(
            pt_o,
            mx_o,
            threshold=_THRESHOLD,
            name=f"v2_encoder.out_layers[{out_layers[idx]}]",
        )


# --------------------------------------------------------------------------- #
# Test 3 -- image (4D input, num_frames=1 -> PatchEmbed2D).
# --------------------------------------------------------------------------- #


def test_v2_encoder_image_parity(copy_pt_into_mx):
    """V-JEPA 2.0 encoder with 4D image input (num_frames=1, PatchEmbed2D).

    The 2.0 upstream forward explicitly handles ``x.ndim == 4`` with ``T=1``.
    Token count: (64/16) * (64/16) = 16. Output shape: (1, 16, 128).
    """
    x_np = make_seeded_input(_IMG_INPUT_SHAPE, seed=9999)
    pt, mxm = _build_pair(copy_pt_into_mx, num_frames=1)

    n_image = _H_PATCHES * _W_PATCHES  # 16

    with torch.no_grad():
        pt_out = pt(torch.from_numpy(x_np))

    mx_out = mxm(mx.array(x_np))
    _materialize(mx_out)

    assert tuple(pt_out.shape) == (1, n_image, _EMBED_DIM), pt_out.shape
    assert tuple(mx_out.shape) == (1, n_image, _EMBED_DIM), mx_out.shape

    try:
        assert_parity(pt_out, mx_out, threshold=_THRESHOLD, name="v2_encoder.image")
    except AssertionError:
        _isolate_image_and_report(copy_pt_into_mx, x_np)
        raise


# --------------------------------------------------------------------------- #
# Divergence isolation helpers -- only run when a parity assertion fails.
# --------------------------------------------------------------------------- #


def _isolate_and_report(copy_pt_into_mx, x_np):
    """Walk the video-encoder forward path block-by-block and report first divergence."""
    pt, mxm = _build_pair(copy_pt_into_mx)
    pt.train(False)

    lines = ["", "=== v2 encoder (video) divergence isolation ==="]

    def cmp(name, pt_t, mx_t):
        a = pt_t.detach().cpu().float().numpy()
        b = mx_to_np(mx_t)
        if a.shape != b.shape:
            lines.append(f"  {name:30s}  SHAPE MISMATCH pt={a.shape} mx={b.shape}")
            return
        m = float(np.abs(a - b).max())
        flag = "  <-- FIRST DIVERGENCE" if m >= _THRESHOLD else ""
        lines.append(f"  {name:30s}  max_abs={m:.3e}{flag}")

    with torch.no_grad():
        # patch_embed
        x_pt = pt.patch_embed(torch.from_numpy(x_np))
        x_mx = mxm.patch_embed(mx.transpose(mx.array(x_np), (0, 2, 3, 4, 1)))
        _materialize(x_mx)
        cmp("patch_embed", x_pt, x_mx)

        # per-block
        for i in range(_DEPTH):
            x_pt = pt.blocks[i](
                x_pt,
                mask=None,
                attn_mask=None,
                T=_T_PRIME,
                H_patches=_H_PATCHES,
                W_patches=_W_PATCHES,
            )
            x_mx = mxm.blocks[i](
                x_mx,
                mask=None,
                attn_mask=None,
                T=_T_PRIME,
                H_patches=_H_PATCHES,
                W_patches=_W_PATCHES,
            )
            _materialize(x_mx)
            cmp(f"after block {i}", x_pt, x_mx)

        # final norm
        g_pt = pt.norm(x_pt)
        g_mx = mxm.norm(x_mx)
        _materialize(g_mx)
        cmp("norm (global)", g_pt, g_mx)

    print("\n".join(lines))


def _isolate_image_and_report(copy_pt_into_mx, x_np):
    """Walk the image-encoder forward path block-by-block and report first divergence."""
    pt, mxm = _build_pair(copy_pt_into_mx, num_frames=1)
    pt.train(False)

    lines = ["", "=== v2 encoder (image) divergence isolation ==="]

    def cmp(name, pt_t, mx_t):
        a = pt_t.detach().cpu().float().numpy()
        b = mx_to_np(mx_t)
        if a.shape != b.shape:
            lines.append(f"  {name:30s}  SHAPE MISMATCH pt={a.shape} mx={b.shape}")
            return
        m = float(np.abs(a - b).max())
        flag = "  <-- FIRST DIVERGENCE" if m >= _THRESHOLD else ""
        lines.append(f"  {name:30s}  max_abs={m:.3e}{flag}")

    with torch.no_grad():
        # patch_embed (Conv2d, 4D input)
        x_pt = pt.patch_embed(torch.from_numpy(x_np))
        x_mx = mxm.patch_embed(mx.transpose(mx.array(x_np), (0, 2, 3, 1)))
        _materialize(x_mx)
        cmp("patch_embed (2D)", x_pt, x_mx)

        T_img = 1
        for i in range(_DEPTH):
            x_pt = pt.blocks[i](
                x_pt,
                mask=None,
                attn_mask=None,
                T=T_img,
                H_patches=_H_PATCHES,
                W_patches=_W_PATCHES,
            )
            x_mx = mxm.blocks[i](
                x_mx,
                mask=None,
                attn_mask=None,
                T=T_img,
                H_patches=_H_PATCHES,
                W_patches=_W_PATCHES,
            )
            _materialize(x_mx)
            cmp(f"after block {i}", x_pt, x_mx)

        g_pt = pt.norm(x_pt)
        g_mx = mxm.norm(x_mx)
        _materialize(g_mx)
        cmp("norm (global)", g_pt, g_mx)

    print("\n".join(lines))
