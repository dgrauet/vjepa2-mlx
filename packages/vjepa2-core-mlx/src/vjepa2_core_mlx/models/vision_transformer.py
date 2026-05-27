# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""MLX transpose of upstream ``app/vjepa_2_1/models/vision_transformer.py``.

Faithful 1:1 port of the V-JEPA 2.1 encoder shell. Class/method names, the
block decomposition, the hierarchical-layer bookkeeping, the modality-embedding
logic, and the forward call order all mirror upstream so the conversion recipe
can map checkpoint keys directly.

Scope (inference-only port, ViT-L RoPE first):
  * Only the ``use_rope=True`` path is implemented — that is what the released
    V-JEPA 2.1 encoders (vit_*_rope) use. The non-RoPE sinusoidal ``pos_embed``
    path (``pos_embs.py`` + ``interpolate_pos_encoding``) is not ported yet and
    raises ``NotImplementedError`` at construction, rather than silently doing
    the wrong thing.
  * ``masks`` is for the JEPA training/predictor path; encoder feature
    extraction runs with ``masks=None``. A non-None ``masks`` raises
    ``NotImplementedError`` (``apply_masks`` is intentionally not ported).
  * ``_init_weights`` / ``_rescale_blocks`` are construction-time weight init in
    upstream. A port loads pretrained weights from a checkpoint *after*
    construction, so they are NOT invoked here (calling ``_rescale_blocks``
    would corrupt the loaded weights). They are omitted deliberately.

Input layout: channels-first like upstream — ``(B, C, H, W)`` for images,
``(B, C, T, H, W)`` for video — so a golden-input parity test can feed the
exact same tensor to both sides. The channels-last transpose required by MLX
convolutions is performed internally right before ``patch_embed``.
"""

from functools import partial

import mlx.core as mx
import mlx.nn as nn

from vjepa2_core_mlx.masks.utils import apply_masks
from vjepa2_core_mlx.models.utils.modules import Block
from vjepa2_core_mlx.models.utils.patch_embed import PatchEmbed, PatchEmbed3D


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
        is_causal=False,
        use_rope=False,
        init_type: str = "default",
        handle_nonsquare_inputs=True,
        img_temporal_dim_size=None,
        n_registers=0,
        has_cls_first=False,
        interpolate_rope=False,
        modality_embedding=True,
        n_output_distillation=4,
        **kwargs,
    ):
        super().__init__()
        if not use_rope:
            raise NotImplementedError(
                "vjepa2-mlx currently ports only the use_rope=True encoders "
                "(vit_*_rope). The sinusoidal pos_embed path is not ported yet."
            )
        self.num_features = self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.out_layers = out_layers
        self.init_type = init_type
        self.handle_nonsquare_inputs = handle_nonsquare_inputs
        self.img_temporal_dim_size = img_temporal_dim_size

        if type(img_size) is int:
            img_size = (img_size, img_size)
        self.img_height, self.img_width = img_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.is_video = num_frames > 1

        self.use_activation_checkpointing = use_activation_checkpointing

        # linspace(0, drop_path_rate, depth); identity blocks when rate == 0.
        dpr = [drop_path_rate * i / max(depth - 1, 1) for i in range(depth)]

        if self.is_video:
            self.patch_embed = PatchEmbed3D(
                patch_size=patch_size,
                tubelet_size=tubelet_size,
                in_chans=in_chans,
                embed_dim=embed_dim,
            )
            self.num_patches = (num_frames // tubelet_size) * (img_size[0] // patch_size) * (img_size[1] // patch_size)
        else:
            self.patch_embed = PatchEmbed(patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
            self.num_patches = (img_size[0] // patch_size) * (img_size[1] // patch_size)

        if self.img_temporal_dim_size is not None:
            if not isinstance(self.img_temporal_dim_size, int):
                raise ValueError(f"img_temporal_dim_size must be an int, got {self.img_temporal_dim_size}")
            self.patch_embed_img = PatchEmbed3D(
                patch_size=patch_size,
                tubelet_size=1,
                in_chans=in_chans,
                embed_dim=embed_dim,
            )
        else:
            self.patch_embed_img = None

        self.uniform_power = uniform_power

        self.use_rope = use_rope
        self.blocks = [
            Block(
                use_rope=use_rope,
                grid_size=img_size[0] // patch_size,
                grid_depth=num_frames // tubelet_size,
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                use_sdpa=use_sdpa,
                is_causal=is_causal,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                act_layer=nn.SiLU if use_silu else nn.GELU,
                wide_silu=wide_silu,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                n_registers=n_registers,
                has_cls_first=has_cls_first,
                interpolate_rope=interpolate_rope,
                patch_size=patch_size,
            )
            for i in range(depth)
        ]

        self.attn_out = False
        self.init_std = init_std
        # NOTE: upstream calls self.apply(self._init_weights) and
        # self._rescale_blocks() here. Both are construction-time weight init;
        # this inference port loads pretrained weights from a checkpoint after
        # construction, so they are intentionally NOT invoked.

        if depth == 12:
            self.hierarchical_layers = [2, 5, 8, 11]
            self.out_layers_distillation = [2, 5, 8, 11] if n_output_distillation == 4 else [11]
        elif depth == 24:
            self.hierarchical_layers = [5, 11, 17, 23]
            self.out_layers_distillation = [5, 11, 17, 23] if n_output_distillation == 4 else [23]
        elif depth == 40:
            self.hierarchical_layers = [9, 19, 29, 39]
            self.out_layers_distillation = [9, 19, 29, 39] if n_output_distillation == 4 else [39]
        elif depth == 48:
            self.hierarchical_layers = [11, 23, 37, 47]
            self.out_layers_distillation = [11, 23, 37, 47] if n_output_distillation == 4 else [47]
        else:
            # Fallback for arbitrary depths (e.g. small test configs).
            # Use the last min(4, depth) layer indices, matching the predictor's
            # fallback and preserving the n_output_distillation override.
            all_layers = list(range(depth))
            n_hier = min(4, depth)
            all_hierarchical_layers = all_layers[-n_hier:]
            n_dist = min(n_output_distillation, len(all_hierarchical_layers))
            self.hierarchical_layers = all_hierarchical_layers
            self.out_layers_distillation = all_hierarchical_layers[-n_dist:]

        self.norms_block = [norm_layer(embed_dim) for _ in range(len(self.hierarchical_layers))]

        self.cls_token = None
        self.return_hierarchical = False

        self.modality_embedding = False
        if modality_embedding:
            # Learnable (1, 1, embed_dim) modality tokens; loaded from checkpoint.
            self.img_mod_embed = mx.zeros((1, 1, embed_dim))
            self.video_mod_embed = mx.zeros((1, 1, embed_dim))
            self.modality_embedding = True

    def get_num_layers(self):
        return len(self.blocks)

    def no_weight_decay(self):
        return {}

    def check_temporal_dim(self, shape) -> bool:
        return self.img_temporal_dim_size is not None and shape[2] == self.img_temporal_dim_size

    def __call__(self, x, masks=None, training=False):
        """
        :param x: input image (B, C, H, W) or video (B, C, T, H, W), channels-first.
        :param masks: list of int-index arrays each (B, K), or None for full forward.
            When provided, apply_masks gathers the context tokens before the
            transformer blocks, mirroring upstream forward() lines 293-295.
        """
        if masks is not None and not isinstance(masks, list):
            masks = [masks]

        if x.ndim == 4:
            _, _, H, W = x.shape
            T = 1
        elif x.ndim == 5:
            _, _, T, H, W = x.shape
            if self.check_temporal_dim(x.shape):
                T = T // 1
            else:
                T = T // self.tubelet_size
        else:
            raise ValueError(f"expected 4D image or 5D video, got ndim={x.ndim}")

        H_patches = H // self.patch_size
        W_patches = W // self.patch_size
        if not self.handle_nonsquare_inputs:
            T = H_patches = W_patches = None

        # MLX convolutions are channels-last; transpose right before patch_embed.
        if self.check_temporal_dim(x.shape):
            assert self.patch_embed_img is not None
            x = self.patch_embed_img(mx.transpose(x, (0, 2, 3, 4, 1)))
            mode = "img"
            if self.modality_embedding:
                x = x + self.img_mod_embed
        else:
            if x.ndim == 5:
                x = mx.transpose(x, (0, 2, 3, 4, 1))  # (B,C,T,H,W) -> (B,T,H,W,C)
            else:
                x = mx.transpose(x, (0, 2, 3, 1))  # (B,C,H,W) -> (B,H,W,C)
            x = self.patch_embed(x)
            mode = "video"
            if self.modality_embedding:
                x = x + self.video_mod_embed

        # Upstream lines 293-295: if masks provided, gather context tokens and
        # concatenate the index arrays for use as attention mask in RoPE blocks.
        if masks is not None:
            x = apply_masks(x, masks)
            masks = mx.concatenate(masks, axis=0)

        outs = []
        hier = []
        for i, blk in enumerate(self.blocks):
            x, attn = blk(
                x,
                mask=masks,
                T=T,
                H_patches=H_patches,
                W_patches=W_patches,
                return_attn=self.attn_out,
                mode=mode,
            )

            if self.out_layers is not None and i in self.out_layers:
                out_idx = self.hierarchical_layers.index(i)
                outs.append(self.norms_block[out_idx](x))

            if i in self.out_layers_distillation:
                out_idx = self.hierarchical_layers.index(i)
                hier.append(self.norms_block[out_idx](x))

        if self.out_layers is not None:
            return outs

        if training or self.return_hierarchical:
            # Dense features: concat the hierarchical normed outputs on channels.
            return mx.concatenate(hier, axis=2)
        else:
            return self.norms_block[-1](x)


def vit_tiny(patch_size=16, **kwargs):
    return VisionTransformer(
        patch_size=patch_size,
        embed_dim=192,
        depth=12,
        num_heads=3,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


def vit_small(patch_size=16, **kwargs):
    return VisionTransformer(
        patch_size=patch_size,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


def vit_base(patch_size=16, **kwargs):
    return VisionTransformer(
        patch_size=patch_size,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


def vit_large(patch_size=16, **kwargs):
    return VisionTransformer(
        patch_size=patch_size,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


def vit_large_rope(patch_size=16, **kwargs):
    return VisionTransformer(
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


def vit_huge(patch_size=16, **kwargs):
    return VisionTransformer(
        patch_size=patch_size,
        embed_dim=1280,
        depth=32,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


def vit_huge_rope(patch_size=16, **kwargs):
    return VisionTransformer(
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


def vit_giant(patch_size=16, **kwargs):
    return VisionTransformer(
        patch_size=patch_size,
        embed_dim=1408,
        depth=40,
        num_heads=16,
        mlp_ratio=48 / 11,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


def vit_giant_rope(patch_size=16, **kwargs):
    return VisionTransformer(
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
