# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("torch")  # upstream Normalize uses torch


def _upstream(clip, crop=384):
    from src.datasets.utils.video import transforms as T  # ty: ignore[unresolved-import]
    from src.datasets.utils.video import volume_transforms as V  # ty: ignore[unresolved-import]

    comp = T.Compose(
        [
            T.Resize(int(crop * 256 / 224), interpolation="bilinear"),
            T.CenterCrop(size=(crop, crop)),
            V.ClipToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return comp(clip).numpy()  # (C, T, H, W)


@pytest.mark.parity
def test_preprocess_matches_upstream_video():
    from vjepa2_core_mlx.preprocess import make_preprocessor

    rng = np.random.RandomState(0)
    clip = [rng.randint(0, 256, (220, 300, 3), dtype=np.uint8) for _ in range(4)]
    ref = _upstream(clip)  # (3, 4, 384, 384)
    out = np.array(make_preprocessor(crop_size=384)(clip))  # (1, 3, 4, 384, 384)
    assert out.shape == (1, *ref.shape), f"shape mismatch: {out.shape} vs (1,){ref.shape}"
    # fp32 round-trip through cv2; expect exact match within fp32 precision
    d = float(np.max(np.abs(out[0] - ref)))
    assert d == 0.0, f"preprocess diverges: max_abs={d:.3e}"


@pytest.mark.parity
def test_preprocess_matches_upstream_single_image():
    """A single HWC uint8 ndarray is treated as a 1-frame clip → (1, 3, 1, crop, crop)."""
    from vjepa2_core_mlx.preprocess import make_preprocessor

    rng = np.random.RandomState(42)
    frame = rng.randint(0, 256, (220, 300, 3), dtype=np.uint8)

    # Build upstream reference from a 1-element list
    ref = _upstream([frame])  # (3, 1, 384, 384)
    out = np.array(make_preprocessor(crop_size=384)(frame))  # (1, 3, 1, 384, 384)
    assert out.shape == (1, *ref.shape), f"shape mismatch: {out.shape} vs (1,){ref.shape}"
    # fp32 round-trip through cv2; expect exact match within fp32 precision
    d = float(np.max(np.abs(out[0] - ref)))
    assert d == 0.0, f"single-image preprocess diverges: max_abs={d:.3e}"
