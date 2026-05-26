"""MLX transpose of upstream ``src/models/utils/patch_embed.py`` (V-JEPA **2.0**).

Faithful 1:1 port of the 2.0 PatchEmbed (2D) and PatchEmbed3D (3D) layers.
Class names, attribute names (``patch_size`` / ``tubelet_size`` / ``proj``),
and forward structure mirror upstream exactly so the weight-conversion recipe
can map checkpoint keys directly.

This module is separate from ``vjepa2_core_mlx.models.utils.patch_embed``
(the 2.1 patch-embed layers). The 2.0 reference does NOT include
``AudioPatchEmbed``.

Input tensor layout (CHANNELS-LAST — differs from upstream's channels-first):
    MLX convolutions are channels-last, so each forward expects the input in
    the channels-last layout the encoder provides:

    * ``PatchEmbed.__call__``      expects ``(B, H, W, C)``
                                   (upstream channels-first: ``(B, C, H, W)``)
    * ``PatchEmbed3D.__call__``    expects ``(B, T, H, W, C)``
                                   (upstream channels-first: ``(B, C, T, H, W)``)

Conv weights are stored MLX-style ``(O, *K, I)`` (vs PyTorch ``(O, I, *K)``);
the transpose is performed in the parity-test weight-copy / conversion recipe —
this module only assumes the channels-last layout documented above.

Output token ordering (identical to upstream ``proj(x).flatten(2).transpose(1,2)``):
    * 2D : row-major over (H', W')              -> n = h * W' + w
    * 3D : frame-major then row-major over      -> n = t * (H'*W') + h * W' + w
             (T', H', W')
    In MLX, ``proj`` yields spatial axes in trailing-channel form
    ``(B, *spatial, embed_dim)``, so a plain ``reshape(B, N, embed_dim)``
    produces exactly this ordering — no additional transpose needed.
"""

import mlx.nn as nn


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
