"""Smoke: raw pixels -> preprocessor -> encoder forward (wiring + shapes)."""

import math

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
vt = pytest.importorskip("vjepa2_core_mlx.models.vision_transformer")
from vjepa2_core_mlx.preprocess import make_preprocessor


@pytest.mark.smoke
def test_preprocess_then_encode_image():
    pre = make_preprocessor(crop_size=384)
    img = np.random.RandomState(0).randint(0, 256, (1, 240, 320, 3), dtype=np.uint8)  # 1-frame clip
    x = pre(img)  # (1, 3, 1, 384, 384)
    assert x.shape == (1, 3, 1, 384, 384)
    model = vt.vit_large_rope(
        img_size=(384, 384),
        num_frames=64,
        tubelet_size=2,
        img_temporal_dim_size=1,
        interpolate_rope=True,
    )
    out = model(x)
    assert out.shape[0] == 1 and out.shape[-1] == 1024
    assert math.isfinite(float(mx.sum(out)))  # not NaN/inf
