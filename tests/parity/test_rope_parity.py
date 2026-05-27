"""Parity for the standalone ``rotate_queries_or_keys`` rotary embedding.

Covers RoPE trap #1 (INTERLEAVED / adjacent-pair rotation, NOT split-half):

  - ``test_rotate_queries_or_keys_parity`` compares the MLX port against the
    PyTorch oracle on a random ``(B, num_heads, N, D)`` tensor with an explicit
    fractional ``pos`` vector. Threshold: max_abs < 1e-5.
  - ``test_interleaved_not_split_half`` builds a *split-half* rotation of the
    SAME input (rotate halves [d/2 first, d/2 second] instead of adjacent
    pairs) and asserts the real MLX output differs from it materially. If a port
    accidentally used the split-half convention, the parity test alone could
    pass with a symmetric input but this guard would catch the wrong pairing.

Both sides are seeded from the same numpy arrays (MLX RNG != torch RNG).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

import mlx.core as mx
import torch
from _helpers import (  # ty: ignore[unresolved-import]
    assert_parity,
    make_seeded_input,
    mx_to_np,
)

# MLX port under test (may not exist yet -- that is expected mid-flight).
mx_modules = pytest.importorskip(
    "vjepa2_core_mlx.models.utils.modules",
    reason="MLX modules.py not ported yet",
)

from vjepa_2_1.models.utils import modules as pt_modules  # ty: ignore[unresolved-import]

# (B, num_heads, N, D). D=20 matches the per-axis split width for head_dim=64.
_B, _NUM_HEADS, _N, _D = 2, 2, 8, 20
_N_REGISTERS = 0
_HAS_CLS_FIRST = False


def _make_inputs():
    """Identical numpy x + a deterministic fractional pos vector of length N."""
    x_np = make_seeded_input((_B, _NUM_HEADS, _N, _D), seed=42)
    # Fractional, non-integer positions exercise the omega/freq path fully.
    pos_np = (np.arange(_N, dtype=np.float32) * 0.5) + 0.25
    return x_np, pos_np


def _split_half_rotate(x_np: np.ndarray, pos_np: np.ndarray) -> np.ndarray:
    """Reference SPLIT-HALF rotary (the WRONG convention for this model).

    Pairs dim i with dim i + D/2 (the GPT-NeoX / Llama style) rather than the
    interleaved adjacent-pair convention V-JEPA uses. Used only as a negative
    control in the guard test.
    """
    D = x_np.shape[-1]
    half = D // 2
    omega = np.arange(half, dtype=np.float32)
    omega /= D / 2.0
    omega = 1.0 / (10000.0**omega)
    freq = pos_np[:, None] * omega[None, :]  # (N, half)
    cos = np.cos(freq)
    sin = np.sin(freq)
    # broadcast over (B, num_heads, N, half)
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    x1 = x_np[..., :half]
    x2 = x_np[..., half:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return np.concatenate([out1, out2], axis=-1)


def test_rotate_queries_or_keys_parity():
    x_np, pos_np = _make_inputs()

    pt_out = pt_modules.rotate_queries_or_keys(
        torch.from_numpy(x_np),
        torch.from_numpy(pos_np),
        n_registers=_N_REGISTERS,
        has_cls_first=_HAS_CLS_FIRST,
    )

    mx_out = mx_modules.rotate_queries_or_keys(
        mx.array(x_np),
        mx.array(pos_np),
        n_registers=_N_REGISTERS,
        has_cls_first=_HAS_CLS_FIRST,
    )

    assert_parity(pt_out, mx_out, threshold=1e-5, name="rotate_queries_or_keys")


def test_interleaved_not_split_half():
    """Guard: the real (interleaved) output must NOT equal a split-half rotation.

    Proves the port uses the adjacent-pair convention (trap #1). The two
    conventions produce materially different tensors for the same input.
    """
    x_np, pos_np = _make_inputs()

    mx_out = mx_modules.rotate_queries_or_keys(
        mx.array(x_np),
        mx.array(pos_np),
        n_registers=_N_REGISTERS,
        has_cls_first=_HAS_CLS_FIRST,
    )
    mx_np = mx_to_np(mx_out)

    split_half_np = _split_half_rotate(x_np, pos_np)

    assert mx_np.shape == split_half_np.shape
    max_abs = float(np.abs(mx_np - split_half_np).max())
    # Materially different -- not just numerical drift. (pos>0 guarantees a real
    # rotation so the two conventions genuinely disagree.)
    assert max_abs > 1e-2, (
        "MLX rotate_queries_or_keys output matches a SPLIT-HALF rotation "
        f"(max_abs={max_abs:.3e}); the port likely uses the wrong (split-half) "
        "pairing instead of the interleaved adjacent-pair convention (trap #1)."
    )
