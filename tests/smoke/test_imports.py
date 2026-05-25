"""MLX-only smoke tests: import + instantiate + forward at ViT-L config.

No torch. Skips gracefully if the MLX modules are not ported yet (mid-flight).
Checks that the public classes exist, accept the ViT-L constructor kwargs, and
produce correctly shaped outputs on random MLX input.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.smoke

mx = pytest.importorskip("mlx.core", reason="mlx not installed")

mx_modules = pytest.importorskip(
    "vjepa2_core_mlx.models.utils.modules",
    reason="MLX modules.py not ported yet",
)
mx_patch_embed = pytest.importorskip(
    "vjepa2_core_mlx.models.utils.patch_embed",
    reason="MLX patch_embed.py not ported yet",
)


# ViT-L target config (see INTERFACE.md).
_EMBED_DIM = 1024
_NUM_HEADS = 16
_PATCH = 16
_TUBELET = 2


def test_rope_attention_forward_shape():
    dim = _EMBED_DIM
    attn = mx_modules.RoPEAttention(
        dim,
        num_heads=_NUM_HEADS,
        qkv_bias=True,
        use_sdpa=True,
        is_causal=False,
        n_registers=0,
        has_cls_first=False,
        interpolate_rope=False,
        patch_size=_PATCH,
        grid_size=14,
    )

    T, H, W = 2, 4, 4
    N = T * H * W
    B = 1
    mx.random.seed(0)
    x = mx.random.normal((B, N, dim))

    out, attn_weights = attn(x, T=T, H_patches=H, W_patches=W)
    mx.eval(out)

    assert tuple(out.shape) == (B, N, dim), f"unexpected RoPEAttention shape {out.shape}"
    assert attn_weights is None  # use_sdpa=True returns None for attn


def test_patch_embed_3d_forward_shape():
    embed_dim = _EMBED_DIM
    pe = mx_patch_embed.PatchEmbed3D(
        patch_size=_PATCH,
        tubelet_size=_TUBELET,
        in_chans=3,
        embed_dim=embed_dim,
    )

    B, T, H, W, C = 1, 4, 64, 64, 3
    mx.random.seed(1)
    # Channels-last MLX conv input (see test_patch_embed_parity for the
    # layout assumption the integrator must confirm).
    x = mx.random.normal((B, T, H, W, C))

    out = pe(x)
    mx.eval(out)

    expected_n = (T // _TUBELET) * (H // _PATCH) * (W // _PATCH)  # 2 * 4 * 4 = 32
    assert tuple(out.shape) == (B, expected_n, embed_dim), (
        f"unexpected PatchEmbed3D shape {out.shape}, expected "
        f"{(B, expected_n, embed_dim)}"
    )
