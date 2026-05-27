# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Smoke tests for training-time video transforms.

Run with:
    cd /Users/dgrauet/Work/mlx/ports/vjepa2-mlx && \\
    PYTHONPATH=packages/vjepa2-core-mlx/src \\
    .venv/bin/python -m pytest tests/smoke/test_train_transforms.py -v
"""

import numpy as np
import pytest

from vjepa2_core_mlx.training.data.transforms import make_train_transforms, VideoTransform


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

CLIP_T, CLIP_H, CLIP_W, CLIP_C = 8, 80, 100, 3
CROP_SIZE = 64


@pytest.fixture
def uint8_clip() -> np.ndarray:
    """Reproducible (T,H,W,C) uint8 clip."""
    rng = np.random.RandomState(42)
    return rng.randint(0, 256, (CLIP_T, CLIP_H, CLIP_W, CLIP_C), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Basic shape / dtype / range
# ---------------------------------------------------------------------------

def test_output_shape(uint8_clip):
    """Output must be (C, T, crop_size, crop_size) float32."""
    np.random.seed(0)
    transform = make_train_transforms(crop_size=CROP_SIZE)
    out = transform(uint8_clip)

    assert out.shape == (CLIP_C, CLIP_T, CROP_SIZE, CROP_SIZE), (
        f"Expected (3, 8, 64, 64), got {out.shape}"
    )
    assert out.dtype == np.float32, f"Expected float32, got {out.dtype}"


def test_output_range_plausible(uint8_clip):
    """Normalised values should fall in roughly [-3, 3] for uint8 inputs."""
    np.random.seed(0)
    transform = make_train_transforms(crop_size=CROP_SIZE)
    out = transform(uint8_clip)

    assert out.min() >= -3.0, f"Min value {out.min():.3f} is unexpectedly low"
    assert out.max() <= 3.0, f"Max value {out.max():.3f} is unexpectedly high"


# ---------------------------------------------------------------------------
# Determinism under fixed numpy seed
# ---------------------------------------------------------------------------

def test_determinism_under_seed(uint8_clip):
    """Two calls with the same numpy seed must produce identical outputs."""
    transform = make_train_transforms(crop_size=CROP_SIZE)

    np.random.seed(0)
    out1 = transform(uint8_clip)

    np.random.seed(0)
    out2 = transform(uint8_clip)

    np.testing.assert_array_equal(
        out1, out2,
        err_msg="Outputs differ under identical numpy seed — non-deterministic RNG usage detected",
    )


# ---------------------------------------------------------------------------
# No-flip / no-augment sanity check
# ---------------------------------------------------------------------------

def test_no_flip_no_augment(uint8_clip):
    """With random_horizontal_flip=False the transform is still valid."""
    np.random.seed(7)
    transform = make_train_transforms(
        crop_size=CROP_SIZE,
        random_horizontal_flip=False,
    )
    out = transform(uint8_clip)

    assert out.shape == (CLIP_C, CLIP_T, CROP_SIZE, CROP_SIZE)
    assert out.dtype == np.float32
    assert -3.0 <= out.min() and out.max() <= 3.0


# ---------------------------------------------------------------------------
# Gated features raise NotImplementedError
# ---------------------------------------------------------------------------

def test_auto_augment_raises():
    """auto_augment=True must raise NotImplementedError."""
    with pytest.raises(NotImplementedError, match="auto_augment"):
        make_train_transforms(auto_augment=True)


def test_reprob_raises():
    """reprob > 0 must raise NotImplementedError."""
    with pytest.raises(NotImplementedError, match="reprob"):
        make_train_transforms(reprob=0.5)


# ---------------------------------------------------------------------------
# motion_shift variant
# ---------------------------------------------------------------------------

def test_motion_shift_shape(uint8_clip):
    """motion_shift=True must produce the same output shape."""
    np.random.seed(0)
    transform = make_train_transforms(crop_size=CROP_SIZE, motion_shift=True)
    out = transform(uint8_clip)

    assert out.shape == (CLIP_C, CLIP_T, CROP_SIZE, CROP_SIZE)
    assert out.dtype == np.float32


# ---------------------------------------------------------------------------
# List-of-frames input
# ---------------------------------------------------------------------------

def test_list_of_frames_input(uint8_clip):
    """A list of (H,W,C) frames should be accepted and produce correct shape."""
    frames = [uint8_clip[t] for t in range(CLIP_T)]
    np.random.seed(0)
    transform = make_train_transforms(crop_size=CROP_SIZE)
    out = transform(frames)

    assert out.shape == (CLIP_C, CLIP_T, CROP_SIZE, CROP_SIZE)
    assert out.dtype == np.float32
