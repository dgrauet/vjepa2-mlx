"""Parity tests for V-JEPA 2.0 modules (``vjepa2_core_mlx.v2``).

Tests mirror the upstream reference at ``.reference/src/models/utils/modules.py``.

Markers
-------
``@pytest.mark.parity`` -- requires both torch and MLX.

Run
---
    PYTHONPATH=packages/vjepa2-core-mlx/src:.reference python3 -m pytest tests/parity/test_v2_modules_parity.py -q
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import mlx.core as mx
import numpy as np
import torch
from _helpers import assert_parity, make_seeded_input  # ty: ignore[unresolved-import]
from mlx.utils import tree_flatten as mx_tree_flatten

v2_mx = pytest.importorskip(
    "vjepa2_core_mlx.v2.models.utils.modules",
    reason="V-JEPA 2.0 MLX modules not yet ported",
)

from src.models.utils import modules as pt  # ty: ignore[unresolved-import]

# ---------------------------------------------------------------------------
# Test 1 -- rotate_queries_or_keys (2-arg, 2.0 tile semantics)
# ---------------------------------------------------------------------------


@pytest.mark.parity
def test_rotate_queries_or_keys_values():
    """MLX output matches PyTorch reference within 1e-5 max_abs."""
    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((2, 2, 8, 20)).astype(np.float32)
    pos_np = rng.standard_normal(8).astype(np.float32)

    x_pt = torch.from_numpy(x_np)
    pos_pt = torch.from_numpy(pos_np)

    x_mx = mx.array(x_np)
    pos_mx = mx.array(pos_np)

    with torch.no_grad():
        out_pt = pt.rotate_queries_or_keys(x_pt, pos_pt)

    out_mx = v2_mx.rotate_queries_or_keys(x_mx, pos_mx)
    mx.eval(out_mx)

    assert_parity(out_pt, out_mx, threshold=1e-5, name="rotate_queries_or_keys")


@pytest.mark.parity
def test_rotate_queries_or_keys_differs_from_interleave():
    """2.0 tile-RoPE must produce a different result from interleave (repeat_interleave) RoPE.

    The 2.1 port uses mx.repeat (interleave), the 2.0 port uses mx.concatenate (tile).
    This guard catches regressions where the two conventions get swapped.
    """
    rng = np.random.default_rng(99)
    x_np = rng.standard_normal((1, 1, 4, 8)).astype(np.float32)
    pos_np = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

    x_mx = mx.array(x_np)
    pos_mx = mx.array(pos_np)

    # 2.0 tile result (the implementation under test)
    out_tile = v2_mx.rotate_queries_or_keys(x_mx, pos_mx)
    mx.eval(out_tile)

    # Build the interleave variant inline (repeat_interleave: [s0,s0,s1,s1,...])
    D = 8
    omega = mx.arange(D // 2, dtype=mx.float32) / (D / 2.0)
    omega = 1.0 / 10000**omega
    freq = pos_mx[..., None] * omega  # (N, D/2)
    emb_sin_il = mx.repeat(mx.sin(freq), 2, axis=-1)  # (N, D)
    emb_cos_il = mx.repeat(mx.cos(freq), 2, axis=-1)
    y = x_mx.reshape(*x_mx.shape[:-1], -1, 2)
    y1 = y[..., 0]
    y2 = y[..., 1]
    y_rot = mx.stack((-y2, y1), axis=-1)
    y_rot = y_rot.reshape(*y_rot.shape[:-2], -1)
    out_interleave = (x_mx * emb_cos_il) + (y_rot * emb_sin_il)
    mx.eval(out_interleave)

    diff = float(mx.abs(out_tile - out_interleave).max().item())
    assert diff > 1e-4, (
        f"Tile and interleave RoPE produced identical results (max_abs_diff={diff:.3e}); "
        "the tile/interleave convention guard is not exercising any difference."
    )


# ---------------------------------------------------------------------------
# Test 2 -- RoPEAttention.__call__ (small config, position-index path)
# ---------------------------------------------------------------------------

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
    grid_size=14,
)


@pytest.mark.parity
def test_rope_attention_v2_forward_parity(copy_pt_into_mx):
    """RoPEAttention (2.0) forward parity: max_abs < 5e-5.

    Uses the position-index path (mask=None, explicit T/H_patches/W_patches).
    Verifies key-set equality before copying weights.
    """
    x_np = make_seeded_input((_B, _N, _DIM), seed=7)

    pt_attn = pt.RoPEAttention(_DIM, **_ATTN_KWARGS)
    pt_attn.train(False)
    mx_attn = v2_mx.RoPEAttention(_DIM, **_ATTN_KWARGS)

    # Verify key sets match before copying
    pt_keys = set(pt_attn.state_dict().keys())
    mx_keys = {k for k, _ in mx_tree_flatten(mx_attn.parameters())}
    assert pt_keys == mx_keys, (
        f"RoPEAttention key set mismatch:\n"
        f"  PT only: {sorted(pt_keys - mx_keys)}\n"
        f"  MX only: {sorted(mx_keys - pt_keys)}"
    )

    copy_pt_into_mx(pt_attn, mx_attn)

    with torch.no_grad():
        pt_out = pt_attn(
            torch.from_numpy(x_np),
            T=_T,
            H_patches=_H,
            W_patches=_W,
        )

    mx_out = mx_attn(
        mx.array(x_np),
        T=_T,
        H_patches=_H,
        W_patches=_W,
    )

    assert_parity(pt_out, mx_out, threshold=5e-5, name="RoPEAttention v2 forward")


# ---------------------------------------------------------------------------
# Test 3 -- CrossAttentionBlock (exercises xattn.q / xattn.kv key mapping)
# ---------------------------------------------------------------------------

_XATTN_DIM = 128
_XATTN_HEADS = 4


@pytest.mark.parity
def test_cross_attention_block_parity(copy_pt_into_mx):
    """CrossAttentionBlock (2.0) forward parity: max_abs < 5e-5.

    Exercises the .xattn.q / .xattn.kv attribute layout expected by the
    SSv2 attentive-probe checkpoint keys.
    """
    rng = np.random.default_rng(13)
    q_np = rng.standard_normal((1, 1, _XATTN_DIM)).astype(np.float32)
    x_np = rng.standard_normal((1, 16, _XATTN_DIM)).astype(np.float32)

    pt_blk = pt.CrossAttentionBlock(_XATTN_DIM, num_heads=_XATTN_HEADS)
    pt_blk.train(False)
    mx_blk = v2_mx.CrossAttentionBlock(_XATTN_DIM, num_heads=_XATTN_HEADS)

    # Verify key sets match
    pt_keys = set(pt_blk.state_dict().keys())
    mx_keys = {k for k, _ in mx_tree_flatten(mx_blk.parameters())}
    assert pt_keys == mx_keys, (
        f"CrossAttentionBlock key mismatch:\n"
        f"  PT only: {sorted(pt_keys - mx_keys)}\n"
        f"  MX only: {sorted(mx_keys - pt_keys)}"
    )

    # Verify the xattn.q / xattn.kv attribute layout
    assert hasattr(mx_blk, "xattn"), "CrossAttentionBlock must expose .xattn"
    assert hasattr(mx_blk.xattn, "q"), "CrossAttention must expose .q (Linear)"
    assert hasattr(mx_blk.xattn, "kv"), "CrossAttention must expose .kv (Linear)"

    copy_pt_into_mx(pt_blk, mx_blk)

    with torch.no_grad():
        pt_out = pt_blk(torch.from_numpy(q_np), torch.from_numpy(x_np))

    mx_out = mx_blk(mx.array(q_np), mx.array(x_np))

    assert_parity(pt_out, mx_out, threshold=5e-5, name="CrossAttentionBlock v2")
