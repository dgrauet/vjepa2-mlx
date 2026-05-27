"""MLX-only smoke tests for the V-JEPA 2.1 encoder shell (vision_transformer)."""

import math

import pytest

mx = pytest.importorskip("mlx.core")
vt = pytest.importorskip("vjepa2_core_mlx.models.vision_transformer")


def _force(out):
    """Materialize the lazy MLX graph so compute errors / NaNs surface here."""
    s = float(mx.sum(out))
    assert math.isfinite(s)


def _vit_l(**kw):
    # small grid (64px / patch16 -> 4x4) keeps the 24-layer forward cheap.
    return vt.vit_large_rope(img_size=(64, 64), **kw)


def test_encoder_image_global_features():
    model = _vit_l(num_frames=1)
    x = mx.random.normal((1, 3, 64, 64))  # channels-first image
    out = model(x)
    assert out.shape == (1, 16, 1024)  # 4x4 patches, embed_dim 1024
    _force(out)


def test_encoder_video_global_features():
    model = _vit_l(num_frames=4, tubelet_size=2)
    x = mx.random.normal((1, 3, 4, 64, 64))  # channels-first video
    out = model(x)
    # T'=4//2=2, 4x4 spatial -> 2*16 = 32 tokens
    assert out.shape == (1, 32, 1024)
    _force(out)


def test_encoder_dense_features_concat():
    model = _vit_l(num_frames=4, tubelet_size=2)
    model.return_hierarchical = True
    x = mx.random.normal((1, 3, 4, 64, 64))
    out = model(x)
    # 4 hierarchical levels concatenated on channels -> 4 * 1024
    assert out.shape == (1, 32, 4096)
    _force(out)


def test_non_rope_rejected():
    with pytest.raises(NotImplementedError):
        vt.vit_large(img_size=(64, 64), num_frames=1)


def test_masks_supported():
    """Masked forward pass: apply_masks selects K context tokens, returns (B, K, D)."""
    model = _vit_l(num_frames=1)
    x = mx.random.normal((1, 3, 64, 64))
    # 4x4 = 16 total patches; select 8 context tokens
    masks = [mx.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=mx.int32)]
    out = model(x, masks=masks)
    # With masks: apply_masks returns (B, K, D), then torch.cat(masks,0)->(B,K).
    # Result shape: (1, 8, 1024)
    assert out.shape == (1, 8, 1024), f"expected (1,8,1024) got {out.shape}"
    _force(out)
