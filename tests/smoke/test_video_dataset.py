# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Smoke tests for the pure-Python VideoDataset port.

Tests
-----
1. ``test_len`` — ``len(ds)`` equals the number of CSV rows.
2. ``test_getitem_with_transform`` — ``ds[0]`` returns a clip shaped
   ``(3, 8, 32, 32)`` float32 and a valid label.
3. ``test_getitem_no_transform`` — ``ds[0]`` without transform returns
   raw ``(8, H, W, 3)`` uint8 clip.
4. ``test_frame_indices_in_range`` — sampled frame indices are within
   ``[0, num_source_frames)``.
5. ``test_determinism`` — identical frame indices under same numpy seed.
6. ``test_csv_from_list`` — dataset accepts a list of (path, label) pairs
   directly (no CSV file needed).
"""

from __future__ import annotations

import os
import csv
import tempfile
from typing import List, Tuple

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Helpers to generate tiny test videos and CSVs
# ---------------------------------------------------------------------------

def _make_test_video(path: str, num_frames: int = 32, height: int = 48, width: int = 64, fps: int = 8) -> None:
    """Write a tiny synthetic mp4 to *path* using imageio.v3."""
    import imageio.v3 as iio

    frames = []
    for i in range(num_frames):
        # Unique colour per frame so we can tell frames apart
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = (i * 8) % 256   # R varies
        frame[:, :, 1] = 100
        frame[:, :, 2] = 200
        frames.append(frame)

    iio.imwrite(path, np.stack(frames), fps=fps)


def _make_csv(path: str, rows: List[Tuple[str, int]]) -> None:
    """Write a space-separated ``path label`` CSV matching upstream format."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, delimiter=" ")
        for row in rows:
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def video_dir(tmp_path_factory):
    """Create two tiny test mp4s and a CSV listing them."""
    d = tmp_path_factory.mktemp("videos")

    v1 = str(d / "vid1.mp4")
    v2 = str(d / "vid2.mp4")
    csv_path = str(d / "dataset.csv")

    _make_test_video(v1, num_frames=32, height=48, width=64, fps=8)
    _make_test_video(v2, num_frames=32, height=48, width=64, fps=8)
    _make_csv(csv_path, [(v1, 0), (v2, 1)])

    return {"v1": v1, "v2": v2, "csv": csv_path}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_len(video_dir):
    """Dataset length equals the number of rows in the CSV."""
    from vjepa2_core_mlx.training.data.video_dataset import VideoDataset

    ds = VideoDataset(video_dir["csv"], frames_per_clip=8, frame_step=2)
    assert len(ds) == 2, f"Expected 2 samples, got {len(ds)}"


def test_getitem_with_transform(video_dir):
    """__getitem__ with transform returns (clips, label, clip_indices).

    clips[0] shape must be (3, 8, 32, 32) float32 (post transform).
    """
    from vjepa2_core_mlx.training.data.video_dataset import VideoDataset
    from vjepa2_core_mlx.training.data.transforms import make_train_transforms

    np.random.seed(42)
    transform = make_train_transforms(crop_size=32)
    ds = VideoDataset(
        video_dir["csv"],
        frames_per_clip=8,
        frame_step=2,
        transform=transform,
    )

    result = ds[0]
    assert result is not None, "ds[0] returned None"

    clips, label, clip_indices = result

    # clips is a list of length num_clips (default 1)
    assert isinstance(clips, list), f"clips should be a list, got {type(clips)}"
    assert len(clips) == 1, f"Expected 1 clip, got {len(clips)}"

    clip = clips[0]
    assert isinstance(clip, np.ndarray), f"clip should be np.ndarray, got {type(clip)}"
    assert clip.dtype == np.float32, f"Expected float32, got {clip.dtype}"
    assert clip.shape == (3, 8, 32, 32), (
        f"Expected shape (3, 8, 32, 32), got {clip.shape}"
    )

    # Label should match CSV (0 for first sample)
    assert str(label) in ("0", "1"), f"Unexpected label value: {label}"


def test_getitem_no_transform(video_dir):
    """__getitem__ without transform returns raw (8, H, W, 3) uint8 clip."""
    from vjepa2_core_mlx.training.data.video_dataset import VideoDataset

    np.random.seed(0)
    ds = VideoDataset(
        video_dir["csv"],
        frames_per_clip=8,
        frame_step=2,
        transform=None,
    )

    result = ds[0]
    assert result is not None, "ds[0] returned None"

    clips, label, clip_indices = result
    assert isinstance(clips, list)
    clip = clips[0]

    assert isinstance(clip, np.ndarray), f"Expected ndarray, got {type(clip)}"
    assert clip.dtype == np.uint8, f"Expected uint8, got {clip.dtype}"
    # Shape: (T, H, W, C) — T==8, C==3
    assert clip.ndim == 4, f"Expected 4-D array, got ndim={clip.ndim}"
    assert clip.shape[0] == 8, f"Expected 8 frames, got {clip.shape[0]}"
    assert clip.shape[3] == 3, f"Expected 3 channels, got {clip.shape[3]}"


def test_frame_indices_in_range(video_dir):
    """All sampled frame indices must be within [0, num_source_frames)."""
    from vjepa2_core_mlx.training.data.video_dataset import VideoDataset

    np.random.seed(7)
    ds = VideoDataset(
        video_dir["csv"],
        frames_per_clip=8,
        frame_step=2,
        transform=None,
    )

    # Source videos have 32 frames
    num_source_frames = 32

    for idx in range(len(ds)):
        result = ds[idx]
        assert result is not None
        _, _, clip_indices = result
        for ci in clip_indices:
            arr = np.asarray(ci)
            assert (arr >= 0).all(), f"Negative frame index in sample {idx}: {arr}"
            assert (arr < num_source_frames).all(), (
                f"Frame index out of range in sample {idx}: max={arr.max()} >= {num_source_frames}"
            )


def test_determinism(video_dir):
    """Same numpy seed → identical frame indices across two calls."""
    from vjepa2_core_mlx.training.data.video_dataset import VideoDataset

    ds = VideoDataset(
        video_dir["csv"],
        frames_per_clip=8,
        frame_step=2,
        transform=None,
        random_clip_sampling=True,
    )

    np.random.seed(123)
    result1 = ds[0]
    assert result1 is not None
    _, _, indices1 = result1

    np.random.seed(123)
    result2 = ds[0]
    assert result2 is not None
    _, _, indices2 = result2

    for a, b in zip(indices1, indices2):
        np.testing.assert_array_equal(
            a, b,
            err_msg="Frame indices differ between two calls with identical seed"
        )


def test_csv_from_list(video_dir):
    """Dataset accepts a list of (path, label) pairs directly."""
    from vjepa2_core_mlx.training.data.video_dataset import VideoDataset

    pairs = [(video_dir["v1"], 42)]
    ds = VideoDataset(pairs, frames_per_clip=8, frame_step=2)
    assert len(ds) == 1

    np.random.seed(0)
    result = ds[0]
    assert result is not None
    clips, label, _ = result
    assert str(label) == "42", f"Expected label 42, got {label}"
    assert len(clips) == 1
