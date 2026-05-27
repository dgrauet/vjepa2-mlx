"""Parity for the full ``RoPEAttention.forward`` pass.

Config: dim=128, num_heads=2 -> head_dim=64. This reproduces the ViT-L per-head
geometry (head_dim=64 -> per-axis split 20/20/20 with 4 UNROTATED tail dims,
trap #2) while keeping the matmuls tiny. The 3-way QKV reshape nesting
``(3, num_heads, head_dim)`` (trap #3) and the frame-major position ids
(trap #4) are both exercised by running a real 3D grid.

Grid: T=2, H_patches=4, W_patches=4 -> N = 2*4*4 = 32 tokens.
``interpolate_rope=False`` (current ViT-L checkpoints).

Weights are copied PT -> MLX via the ``copy_pt_into_mx`` fixture (qkv/proj are
plain nn.Linear, identical layout, no transpose). Threshold: max_abs < 5e-5.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import mlx.core as mx
import torch
from _helpers import assert_parity, make_seeded_input  # ty: ignore[unresolved-import]

mx_modules = pytest.importorskip(
    "vjepa2_core_mlx.models.utils.modules",
    reason="MLX modules.py not ported yet",
)

from vjepa_2_1.models.utils import modules as pt_modules  # ty: ignore[unresolved-import]

# ViT-L per-head geometry at a tiny width: head_dim = 128 // 2 = 64.
_DIM = 128
_NUM_HEADS = 2
_T, _H, _W = 2, 4, 4
_N = _T * _H * _W  # 32
_B = 2

_ATTN_KWARGS = dict(
    num_heads=_NUM_HEADS,
    qkv_bias=True,
    use_sdpa=True,
    is_causal=False,
    n_registers=0,
    has_cls_first=False,
    interpolate_rope=False,
    patch_size=16,
    grid_size=14,
)


def test_rope_attention_forward_parity(copy_pt_into_mx):
    x_np = make_seeded_input((_B, _N, _DIM), seed=7)

    pt_attn = pt_modules.RoPEAttention(_DIM, **_ATTN_KWARGS)
    pt_attn.train(False)
    mx_attn = mx_modules.RoPEAttention(_DIM, **_ATTN_KWARGS)

    # qkv / proj are nn.Linear on both sides -> no conv transpose, no rename.
    copy_pt_into_mx(pt_attn, mx_attn)

    with torch.no_grad():
        pt_out, _ = pt_attn(
            torch.from_numpy(x_np),
            T=_T,
            H_patches=_H,
            W_patches=_W,
        )

    mx_out, _ = mx_attn(
        mx.array(x_np),
        T=_T,
        H_patches=_H,
        W_patches=_W,
    )

    assert_parity(pt_out, mx_out, threshold=5e-5, name="RoPEAttention.forward")
