# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""MLX transpose of upstream ``models/utils/patch_embed.py``.

Faithful 1:1 port of the V-JEPA 2.1 patch-embedding layers. Class names,
attribute names (``patch_size`` / ``tubelet_size`` / ``proj``), and forward
structure mirror upstream so the conversion recipe can map weights directly and
so the encoder shell wires up identically.

Input tensor layout (CHANNELS-LAST — differs from upstream's channels-first):
    MLX convolutions are channels-last, so each forward expects the input in the
    channels-last layout the encoder must provide:

    * ``PatchEmbed.forward``       expects ``(B, H, W, C)``
                                   (upstream channels-first: ``(B, C, H, W)``)
    * ``PatchEmbed3D.forward``     expects ``(B, T, H, W, C)``
                                   (upstream channels-first: ``(B, C, T, H, W)``)
    * ``AudioPatchEmbed.forward``  expects ``(B, T, F, C)``
                                   (upstream takes ``(b, t, c, f)`` and applies
                                   ``rearrange("b t c f -> b c f t")`` before the
                                   channels-first conv; in channels-last that
                                   rearranged conv input is ``(B, F, T, C)``).

Conv weights are stored MLX-style ``(O, *K, I)`` (vs PyTorch ``(O, I, *K)``);
the transpose itself is performed in the weight-conversion recipe — this module
only assumes the channels-last layout documented above.

Output token ordering (identical to upstream ``proj(x).flatten(2).transpose(1,2)``):
    * 2D    : row-major over (H', W')           -> n = h * W' + w
    * audio : row-major over (F', T')           -> n = f * T' + t
    * 3D    : frame-major then row-major over    -> n = t * (H'*W') + h * W' + w
              (T', H', W')
    The 3D ordering is what the downstream 3D-RoPE position ids assume
    (frame-major, then row-major). In MLX, ``proj`` already yields the spatial
    axes in trailing-channel form ``(B, *spatial, embed_dim)``, so a plain
    ``reshape(B, N, embed_dim)`` produces exactly this ordering — no transpose
    of the spatial axes is needed.
"""

import mlx.core as mx
import mlx.nn as nn


class AudioPatchEmbed(nn.Module):
    """
    Audio to Patch Embedding
    """

    def __init__(self, freq_bands=128, tubelet_size=2, embed_dim=768):
        super().__init__()
        self.freq_bands = freq_bands
        self.tubelet_size = tubelet_size
        self.proj = nn.Conv2d(1, embed_dim, kernel_size=(freq_bands, tubelet_size), stride=(freq_bands, tubelet_size))

    def __call__(self, x):
        # Channels-last equivalent of upstream's
        #   rearrange("b t c f -> b c f t"); proj(x).flatten(2).transpose(1, 2)
        # Expects x already as (B, F, T, C) (the channels-last form of the
        # rearranged channels-first conv input (b, c, f, t)).
        x = self.proj(x)  # (B, F', T', embed_dim)
        B, F, T, E = x.shape
        x = x.reshape(B, F * T, E)
        return x


class PatchEmbed(nn.Module):
    """
    Image to Patch Embedding
    """

    def __init__(self, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def __call__(self, x):
        # Expects x as (B, H, W, C) (channels-last).
        x = self.proj(x)  # (B, H', W', embed_dim)
        B, H, W, E = x.shape
        x = x.reshape(B, H * W, E)
        return x


class PatchEmbed3D(nn.Module):
    """
    Image to Patch Embedding
    """

    def __init__(
        self,
        patch_size=16,
        tubelet_size=2,
        in_chans=3,
        embed_dim=768,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size

        self.proj = nn.Conv3d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )

    def __call__(self, x, **kwargs):
        # Expects x as (B, T, H, W, C) (channels-last).
        x = self.proj(x)  # (B, T', H', W', embed_dim)
        B, T, H, W, E = x.shape
        x = x.reshape(B, T * H * W, E)
        return x
