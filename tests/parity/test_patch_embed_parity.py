"""Parity for ``PatchEmbed`` (2D image) and ``PatchEmbed3D`` (video).

Upstream PyTorch path (channels-first):
    PatchEmbed.forward:   (B, C, H, W)    -> proj(x).flatten(2).transpose(1,2) -> (B, N, embed_dim)
    PatchEmbed3D.forward: (B, C, T, H, W) -> proj(x).flatten(2).transpose(1,2) -> (B, N, embed_dim)

MLX conv is CHANNELS-LAST. The conv weight gets the (O,I,*K) -> (O,*K,I)
transpose handled by ``copy_pt_into_mx`` (conv_ndim 2 for 2D, 3 for 3D). The
output token ordering must match upstream's ``flatten(2).transpose(1,2)`` so
RoPE position ids line up downstream -- this test checks exactly that.

INPUT-LAYOUT ASSUMPTION (integrator: confirm against the docstring at the top
of the MLX patch_embed.py once it lands):
    This test feeds the MLX modules CHANNELS-LAST input
    -- PatchEmbed:   (B, H, W, C)
    -- PatchEmbed3D: (B, T, H, W, C)
If the MLX modules instead accept channels-first (B,C,H,W)/(B,C,T,H,W) and
transpose internally, drop the ``_to_channels_last_*`` calls below and pass the
same array as the PyTorch side.

Thresholds: max_abs < 1e-5 (single layer).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

import mlx.core as mx  # noqa: E402

from _helpers import assert_parity, make_seeded_input  # noqa: E402

mx_patch_embed = pytest.importorskip(
    "vjepa2_core_mlx.models.utils.patch_embed",
    reason="MLX patch_embed.py not ported yet",
)

from vjepa_2_1.models.utils import patch_embed as pt_patch_embed  # noqa: E402


_PATCH = 16
_IN_CHANS = 3
_EMBED_DIM = 64  # tiny embed dim keeps the conv cheap; layout logic unchanged.
_B = 2


def _to_channels_last_2d(x_np: np.ndarray) -> np.ndarray:
    # (B, C, H, W) -> (B, H, W, C)
    return np.ascontiguousarray(x_np.transpose(0, 2, 3, 1))


def _to_channels_last_3d(x_np: np.ndarray) -> np.ndarray:
    # (B, C, T, H, W) -> (B, T, H, W, C)
    return np.ascontiguousarray(x_np.transpose(0, 2, 3, 4, 1))


def test_patch_embed_2d_parity(copy_pt_into_mx):
    # (B, C, H, W) channels-first for the PyTorch oracle.
    x_np = make_seeded_input((_B, _IN_CHANS, 64, 64), seed=11)

    pt_pe = pt_patch_embed.PatchEmbed(
        patch_size=_PATCH, in_chans=_IN_CHANS, embed_dim=_EMBED_DIM
    )
    pt_pe.train(False)
    mx_pe = mx_patch_embed.PatchEmbed(
        patch_size=_PATCH, in_chans=_IN_CHANS, embed_dim=_EMBED_DIM
    )

    # proj is Conv2d -> weight needs (O,I,H,W) -> (O,H,W,I) transpose.
    copy_pt_into_mx(pt_pe, mx_pe, conv_ndim_by_key={"proj.weight": 2})

    with torch.no_grad():
        pt_out = pt_pe(torch.from_numpy(x_np))  # (B, N, embed_dim)

    mx_out = mx_pe(mx.array(_to_channels_last_2d(x_np)))

    assert_parity(pt_out, mx_out, threshold=1e-5, name="PatchEmbed(2D)")


def test_patch_embed_3d_parity(copy_pt_into_mx):
    tubelet = 2
    # (B, C, T, H, W) channels-first for the PyTorch oracle.
    x_np = make_seeded_input((_B, _IN_CHANS, 4, 64, 64), seed=13)

    pt_pe = pt_patch_embed.PatchEmbed3D(
        patch_size=_PATCH,
        tubelet_size=tubelet,
        in_chans=_IN_CHANS,
        embed_dim=_EMBED_DIM,
    )
    pt_pe.train(False)
    mx_pe = mx_patch_embed.PatchEmbed3D(
        patch_size=_PATCH,
        tubelet_size=tubelet,
        in_chans=_IN_CHANS,
        embed_dim=_EMBED_DIM,
    )

    # proj is Conv3d -> weight needs (O,I,D,H,W) -> (O,D,H,W,I) transpose.
    copy_pt_into_mx(pt_pe, mx_pe, conv_ndim_by_key={"proj.weight": 3})

    with torch.no_grad():
        pt_out = pt_pe(torch.from_numpy(x_np))  # (B, N, embed_dim)

    mx_out = mx_pe(mx.array(_to_channels_last_3d(x_np)))

    assert_parity(pt_out, mx_out, threshold=1e-5, name="PatchEmbed3D")
