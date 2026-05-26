"""MLX transpose of upstream ``src/models/vision_transformer.py`` (V-JEPA **2.0**).

Faithful 1:1 port of the V-JEPA 2.0 VisionTransformer encoder shell. Class
names, method decomposition, the ``out_layers`` bookkeeping, and the forward
call order mirror upstream exactly so the weight-conversion recipe can map
checkpoint keys directly and parity tests can validate end-to-end.

V-JEPA 2.0 vs 2.1 differences (handled here):
  * Single ``self.norm`` (LayerNorm), NOT the hierarchical ``norms_block`` list
    used by the 2.1 encoder.
  * ``out_layers`` list-return path: when ``out_layers`` is not None, forward
    returns ``[self.norm(x) for each block i in out_layers]``.
  * NO modality embeddings (``img_mod_embed`` / ``video_mod_embed``).
  * NO ``img_temporal_dim_size`` / dual patch-embed.
  * NO ``n_registers`` / ``has_cls_first`` / ``interpolate_rope``.
  * ``use_rope=True`` path only — the sinusoidal ``pos_embed`` path requires
    ``interpolate_pos_encoding`` which is not ported; ``use_rope=False`` raises
    ``NotImplementedError``.
  * Blocks are called with ``mask=masks, attn_mask=None, T=T,
    H_patches=H_patches, W_patches=W_patches`` (exactly as in upstream forward).
  * ``Block.__call__`` returns a single tensor (no attention tuple).
  * ``masks`` (JEPA training) raises ``NotImplementedError`` — encoder feature
    extraction runs with ``masks=None``.

Input layout: channels-first like upstream — ``(B, C, H, W)`` for images,
``(B, C, T, H, W)`` for video. The channels-last transpose required by MLX
convolutions is performed internally right before ``patch_embed``.

Weight init (``_init_weights`` / ``_rescale_blocks``):
  These are construction-time operations in upstream. An inference port loads
  pretrained weights from a checkpoint AFTER construction, so they are NOT
  invoked here — calling them would corrupt loaded weights.
"""

from functools import partial

import mlx.core as mx
import mlx.nn as nn

from vjepa2_core_mlx.v2.models.utils.modules import Block
from vjepa2_core_mlx.v2.models.utils.patch_embed import PatchEmbed, PatchEmbed3D


class VisionTransformer(nn.Module):
    """Vision Transformer"""

    def __init__(
        self,
        img_size=(224, 224),
        patch_size=16,
        num_frames=1,
        tubelet_size=2,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        init_std=0.02,
        out_layers=None,
        uniform_power=False,
        use_silu=False,
        wide_silu=True,
        use_sdpa=True,
        use_activation_checkpointing=False,
        use_rope=False,
        handle_nonsquare_inputs=True,
        **kwargs,
    ):
        super().__init__()
        if not use_rope:
            raise NotImplementedError(
                "vjepa2-mlx v2 currently ports only the use_rope=True encoders. "
                "The sinusoidal pos_embed path (interpolate_pos_encoding) is not ported."
            )

        self.num_features = self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.out_layers = out_layers
        self.handle_nonsquare_inputs = handle_nonsquare_inputs

        if type(img_size) is int:
            img_size = (img_size, img_size)
        self.img_height, self.img_width = img_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.is_video = num_frames > 1

        self.use_activation_checkpointing = use_activation_checkpointing

        # linspace(0, drop_path_rate, depth) stochastic depth decay rule.
        dpr = [drop_path_rate * i / max(depth - 1, 1) for i in range(depth)]

        # Tokenize pixels with convolution.
        if self.is_video:
            self.patch_embed = PatchEmbed3D(
                patch_size=patch_size,
                tubelet_size=tubelet_size,
                in_chans=in_chans,
                embed_dim=embed_dim,
            )
            self.num_patches = (
                (num_frames // tubelet_size)
                * (img_size[0] // patch_size)
                * (img_size[1] // patch_size)
            )
        else:
            self.patch_embed = PatchEmbed(
                patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim
            )
            self.num_patches = (img_size[0] // patch_size) * (img_size[1] // patch_size)

        # Position embedding: None when use_rope=True (already guarded above).
        self.uniform_power = uniform_power
        self.use_rope = use_rope

        # Attention Blocks
        self.blocks = [
            Block(
                use_rope=use_rope,
                grid_size=img_size[0] // patch_size,
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                use_sdpa=use_sdpa,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                act_layer=nn.SiLU if use_silu else nn.GELU,
                wide_silu=wide_silu,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
            )
            for i in range(depth)
        ]

        self.norm = norm_layer(embed_dim)

        self.init_std = init_std
        # NOTE: upstream calls self.apply(self._init_weights) and
        # self._rescale_blocks() here. This inference port loads pretrained
        # weights from a checkpoint after construction, so they are NOT invoked.

    def get_num_layers(self):
        return len(self.blocks)

    def no_weight_decay(self):
        return {}

    def __call__(self, x, masks=None):
        """
        :param x: input image/video, channels-first (B, C, H, W) or (B, C, T, H, W).
        :param masks: indices of patch tokens to mask (remove). Inference uses None.
        """
        if masks is not None:
            raise NotImplementedError(
                "masked forward (apply_masks) is not ported; encoder feature "
                "extraction runs with masks=None."
            )

        # Tokenize input
        # Image
        if x.ndim == 4:
            _, _, H, W = x.shape
            T = 1
        # Video
        elif x.ndim == 5:
            _, _, T, H, W = x.shape
            T = T // self.tubelet_size
        else:
            raise ValueError(f"expected 4D image or 5D video, got ndim={x.ndim}")

        H_patches = H // self.patch_size
        W_patches = W // self.patch_size
        if not self.handle_nonsquare_inputs:
            T = H_patches = W_patches = None

        # MLX convolutions are channels-last; transpose right before patch_embed.
        # use_rope=True path only (pos_embed add not needed).
        if x.ndim == 5:
            x = mx.transpose(x, (0, 2, 3, 4, 1))  # (B,C,T,H,W) -> (B,T,H,W,C)
        else:
            x = mx.transpose(x, (0, 2, 3, 1))  # (B,C,H,W) -> (B,H,W,C)
        x = self.patch_embed(x)

        # Fwd prop
        outs = []
        for i, blk in enumerate(self.blocks):
            x = blk(x, mask=masks, attn_mask=None, T=T, H_patches=H_patches, W_patches=W_patches)
            if self.out_layers is not None and i in self.out_layers:
                outs.append(self.norm(x))

        if self.out_layers is not None:
            return outs

        if self.norm is not None:
            x = self.norm(x)

        return x


def vit_large(patch_size=16, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_huge(patch_size=16, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=1280,
        depth=32,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_giant(patch_size=16, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=1408,
        depth=40,
        num_heads=16,
        mlp_ratio=48 / 11,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_large_rope(patch_size=16, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        use_rope=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_huge_rope(patch_size=16, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=1280,
        depth=32,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        use_rope=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_giant_rope(patch_size=16, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=1408,
        depth=40,
        num_heads=16,
        mlp_ratio=48 / 11,
        qkv_bias=True,
        use_rope=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


VIT_EMBED_DIMS = {
    "vit_tiny": 192,
    "vit_small": 384,
    "vit_base": 768,
    "vit_large": 1024,
    "vit_huge": 1280,
    "vit_giant": 1408,
    "vit_gigantic": 1664,
}
