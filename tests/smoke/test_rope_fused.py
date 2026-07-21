"""Fused 3D-RoPE rotation (vjepa2 dogfood 2026-07-21).

The per-block RoPE did 6 rotate_queries_or_keys calls (q/k x d/h/w axes)
plus 2 concatenates, each materializing strided copies on (B,16,18432,~20)
tensors, and recomputed the sin/cos tables at every call although they only
depend on the grid: 65% of forward GPU time was gg2_copyfloat32float32
(smeltr session vjepa2-dogfood). The fused path builds one (N_ctx, head_dim)
COS/SIN pair per grid (cos=1/sin=0 on the un-rotated tail => exact
passthrough) and applies ONE rotation per q/k. Value-identical by
construction; these tests pin exact equality against the original ops.
"""

import mlx.core as mx
import numpy as np
import pytest

from vjepa2_core_mlx.models.utils.modules import (
    _ROPE_TABLE_CACHE,
    _fused_rope_tables,
    rotate_queries_or_keys,
)


def _reference_six_rotations(q, dims, masks, n_registers, has_cls):
    """The original call-site sequence, kept as ground truth."""
    s, outs = 0, []
    for dim, pos in zip(dims, masks):
        outs.append(
            rotate_queries_or_keys(
                q[..., s : s + dim], pos=pos, n_registers=n_registers, has_cls_first=has_cls
            )
        )
        s += dim
    if s < q.shape[-1]:
        outs.append(q[..., s:])
    return mx.concatenate(outs, axis=-1)


def _apply_fused(x, cos, sin, n_registers, has_cls):
    n_cls = 1 if has_cls else 0
    end_ctx = x.shape[-2] - n_registers
    x_ctx = x[..., n_cls:end_ctx, :]
    y = x_ctx.reshape(*x_ctx.shape[:-1], -1, 2)
    y = mx.stack((-y[..., 1], y[..., 0]), axis=-1).reshape(x_ctx.shape)
    out_ctx = x_ctx * cos + y * sin
    parts = []
    if n_cls:
        parts.append(x[..., :n_cls, :])
    parts.append(out_ctx)
    if n_registers:
        parts.append(x[..., end_ctx:, :])
    return mx.concatenate(parts, axis=-2)


@pytest.mark.parametrize("n_registers,has_cls", [(0, False), (0, True), (4, False), (4, True)])
def test_fused_equals_six_rotations_exactly(n_registers, has_cls):
    mx.random.seed(0)
    T, H, W = 2, 4, 4
    n_ctx = T * H * W
    N = n_ctx + (1 if has_cls else 0) + n_registers
    head_dim, dims = 64, (20, 20, 20)
    q = mx.random.normal((1, 2, N, head_dim), dtype=mx.float32)

    ids = mx.arange(n_ctx)
    d = 1.0 * (ids // (H * W))
    h = 1.0 * ((ids - (H * W) * (ids // (H * W))) // W)
    w = 1.0 * (ids - (H * W) * (ids // (H * W)) - W * ((ids - (H * W) * (ids // (H * W))) // W))

    want = _reference_six_rotations(q, dims, (d, h, w), n_registers, has_cls)

    cos, sin = _fused_rope_tables((d, h, w), dims, head_dim, mx.float32)
    got = _apply_fused(q, cos, sin, n_registers, has_cls)

    assert got.shape == want.shape
    assert np.array_equal(np.array(got), np.array(want)), (
        f"max abs diff {float(mx.abs(got - want).max())}"
    )


def test_tables_shape_and_tail():
    d = mx.zeros((8,))
    cos, sin = _fused_rope_tables((d, d, d), (20, 20, 20), 64, mx.float32)
    assert cos.shape == (8, 64) and sin.shape == (8, 64)
    assert np.array_equal(np.array(cos[:, 60:]), np.ones((8, 4), dtype=np.float32))
    assert np.array_equal(np.array(sin[:, 60:]), np.zeros((8, 4), dtype=np.float32))


def test_grid_tables_are_cached():
    _ROPE_TABLE_CACHE.clear()
    d = mx.arange(8).astype(mx.float32)
    c1, s1 = _fused_rope_tables((d, d, d), (20, 20, 20), 64, mx.float32, cache_key=("g", 8))
    c2, s2 = _fused_rope_tables((d, d, d), (20, 20, 20), 64, mx.float32, cache_key=("g", 8))
    assert c1 is c2 and s1 is s2
    _ROPE_TABLE_CACHE.clear()
