# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Smoke tests for the pure-Python batched DataLoader + MaskCollator wiring.

Geometry
--------
- ``frames_per_clip=8``, ``frame_step=2``, ``crop_size=32``
- ``patch_size=16``, ``tubelet_size=2``
- num_patches = (8 // 2) * (32 // 16) * (32 // 16) = 4 * 2 * 2 = 16

Tests
-----
1. ``test_batch_shape`` — ``clips.shape == (2, 3, 8, 32, 32)`` (mx.array).
2. ``test_masks_are_mx_int`` — masks_enc / masks_pred are mx.array with
   integer dtype.
3. ``test_mask_indices_in_range`` — all index values are in ``[0, 16)``.
4. ``test_apply_masks`` — masks feed ``apply_masks`` on a dummy
   ``(B, 16, D)`` feature tensor without error.
5. ``test_no_collator`` — loader without collator yields ``(clips_mx, labels)``
   with the right clip shape.
6. ``test_init_data`` — the ``init_data`` convenience function returns a
   working loader.
"""

from __future__ import annotations

import csv
import os

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_test_video(
    path: str,
    num_frames: int = 32,
    height: int = 48,
    width: int = 64,
    fps: int = 8,
) -> None:
    """Write a tiny synthetic mp4 using imageio.v3."""
    import imageio.v3 as iio

    frames = []
    for i in range(num_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = (i * 8) % 256
        frame[:, :, 1] = 100
        frame[:, :, 2] = 200
        frames.append(frame)

    iio.imwrite(path, np.stack(frames), fps=fps)


def _make_csv(path: str, rows) -> None:
    """Write a space-separated ``path label`` CSV."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, delimiter=" ")
        for row in rows:
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def video_dir(tmp_path_factory):
    """Create 3 tiny test mp4s and a CSV listing them."""
    d = tmp_path_factory.mktemp("loader_videos")

    paths = []
    for i in range(3):
        p = str(d / f"vid{i}.mp4")
        _make_test_video(p, num_frames=32, height=48, width=64, fps=8)
        paths.append(p)

    csv_path = str(d / "dataset.csv")
    _make_csv(csv_path, [(p, idx) for idx, p in enumerate(paths)])

    return {"paths": paths, "csv": csv_path}


@pytest.fixture(scope="module")
def dataset_and_collator(video_dir):
    """Build a VideoDataset + MaskCollator for the standard test geometry."""
    from vjepa2_core_mlx.training.data.video_dataset import VideoDataset
    from vjepa2_core_mlx.training.data.transforms import make_train_transforms
    from vjepa2_core_mlx.training.masks.multiseq_multiblock3d import MaskCollator

    np.random.seed(0)

    transform = make_train_transforms(crop_size=32)
    ds = VideoDataset(
        video_dir["csv"],
        frames_per_clip=8,
        frame_step=2,
        transform=transform,
    )

    # Geometry: num_patches = (8//2) * (32//16) * (32//16) = 16
    cfgs_mask = [
        {
            "spatial_scale": (0.15, 0.45),
            "temporal_scale": (1.0, 1.0),
            "aspect_ratio": (0.75, 1.5),
            "num_blocks": 1,
            "max_temporal_keep": 1.0,
        },
        {
            "spatial_scale": (0.15, 0.45),
            "temporal_scale": (1.0, 1.0),
            "aspect_ratio": (0.75, 1.5),
            "num_blocks": 1,
            "max_temporal_keep": 1.0,
        },
    ]
    collator = MaskCollator(
        cfgs_mask=cfgs_mask,
        dataset_fpcs=[8],
        crop_size=(32, 32),
        patch_size=(16, 16),
        tubelet_size=2,
    )

    return ds, collator


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_batch_shape(dataset_and_collator):
    """clips.shape == (2, 3, 8, 32, 32) as an mx.array."""
    import mlx.core as mx
    from vjepa2_core_mlx.training.data.loader import make_dataloader

    ds, collator = dataset_and_collator
    loader = make_dataloader(ds, batch_size=2, collator=collator, shuffle=False, seed=0)

    batch = next(iter(loader))
    clips, masks_enc, masks_pred = batch

    assert isinstance(clips, mx.array), f"clips should be mx.array, got {type(clips)}"
    assert clips.shape == (2, 3, 8, 32, 32), (
        f"Expected shape (2, 3, 8, 32, 32), got {clips.shape}"
    )
    assert clips.dtype == mx.float32, f"Expected float32, got {clips.dtype}"


def test_masks_are_mx_int(dataset_and_collator):
    """masks_enc and masks_pred are lists of mx.array with integer dtype."""
    import mlx.core as mx
    from vjepa2_core_mlx.training.data.loader import make_dataloader

    ds, collator = dataset_and_collator
    loader = make_dataloader(ds, batch_size=2, collator=collator, shuffle=False, seed=0)

    _, masks_enc, masks_pred = next(iter(loader))

    assert isinstance(masks_enc, list), "masks_enc should be a list"
    assert isinstance(masks_pred, list), "masks_pred should be a list"
    assert len(masks_enc) > 0, "masks_enc is empty"
    assert len(masks_pred) > 0, "masks_pred is empty"

    for m in masks_enc:
        assert isinstance(m, mx.array), f"masks_enc element is not mx.array: {type(m)}"
        assert m.dtype == mx.int32, f"masks_enc dtype should be int32, got {m.dtype}"
        assert m.ndim == 2, f"masks_enc element should be 2-D (B, K), got ndim={m.ndim}"

    for m in masks_pred:
        assert isinstance(m, mx.array), f"masks_pred element is not mx.array: {type(m)}"
        assert m.dtype == mx.int32, f"masks_pred dtype should be int32, got {m.dtype}"
        assert m.ndim == 2, f"masks_pred element should be 2-D (B, K), got ndim={m.ndim}"


def test_mask_indices_in_range(dataset_and_collator):
    """All mask index values are in [0, num_patches) where num_patches=16."""
    import mlx.core as mx
    from vjepa2_core_mlx.training.data.loader import make_dataloader

    num_patches = 16  # (8//2) * (32//16) * (32//16)
    ds, collator = dataset_and_collator
    loader = make_dataloader(ds, batch_size=2, collator=collator, shuffle=False, seed=0)

    _, masks_enc, masks_pred = next(iter(loader))

    for m in masks_enc:
        arr = np.array(m)
        assert (arr >= 0).all(), f"Negative index in masks_enc: {arr}"
        assert (arr < num_patches).all(), (
            f"Index out of range in masks_enc: max={arr.max()} >= {num_patches}"
        )

    for m in masks_pred:
        arr = np.array(m)
        assert (arr >= 0).all(), f"Negative index in masks_pred: {arr}"
        assert (arr < num_patches).all(), (
            f"Index out of range in masks_pred: max={arr.max()} >= {num_patches}"
        )


def test_apply_masks(dataset_and_collator):
    """masks_enc and masks_pred can be consumed by apply_masks on a dummy feature tensor."""
    import mlx.core as mx
    from vjepa2_core_mlx.training.data.loader import make_dataloader
    from vjepa2_core_mlx.masks.utils import apply_masks

    num_patches = 16
    D = 64
    B = 2

    ds, collator = dataset_and_collator
    loader = make_dataloader(ds, batch_size=B, collator=collator, shuffle=False, seed=0)

    _, masks_enc, masks_pred = next(iter(loader))

    # Dummy feature tensor (B, N, D)
    x = mx.zeros((B, num_patches, D))

    # apply_masks expects a list of (B, K) int32 arrays
    out_enc = apply_masks(x, masks_enc, concat=True)
    out_pred = apply_masks(x, masks_pred, concat=True)

    # Output shape: (B * len(masks), K, D)
    assert out_enc.ndim == 3, f"apply_masks output should be 3-D, got ndim={out_enc.ndim}"
    assert out_enc.shape[0] == B * len(masks_enc), (
        f"Expected leading dim {B * len(masks_enc)}, got {out_enc.shape[0]}"
    )
    assert out_enc.shape[-1] == D, (
        f"Expected last dim {D}, got {out_enc.shape[-1]}"
    )
    assert out_pred.ndim == 3
    assert out_pred.shape[0] == B * len(masks_pred)
    assert out_pred.shape[-1] == D


def test_no_collator(video_dir):
    """Loader without collator yields (clips_mx, labels) with correct clip shape."""
    import mlx.core as mx
    from vjepa2_core_mlx.training.data.video_dataset import VideoDataset
    from vjepa2_core_mlx.training.data.transforms import make_train_transforms
    from vjepa2_core_mlx.training.data.loader import make_dataloader

    np.random.seed(1)
    transform = make_train_transforms(crop_size=32)
    ds = VideoDataset(
        video_dir["csv"],
        frames_per_clip=8,
        frame_step=2,
        transform=transform,
    )
    loader = make_dataloader(ds, batch_size=2, collator=None, shuffle=False, seed=0)

    batch = next(iter(loader))
    assert len(batch) == 2, f"Expected (clips, labels), got {len(batch)}-tuple"
    clips, labels = batch

    assert isinstance(clips, mx.array), f"clips should be mx.array, got {type(clips)}"
    assert clips.shape == (2, 3, 8, 32, 32), (
        f"Expected shape (2, 3, 8, 32, 32), got {clips.shape}"
    )
    assert isinstance(labels, list), f"labels should be a list, got {type(labels)}"
    assert len(labels) == 2, f"Expected 2 labels, got {len(labels)}"


def test_init_data(video_dir):
    """init_data builds a working loader end-to-end."""
    import mlx.core as mx
    from vjepa2_core_mlx.training.data.transforms import make_train_transforms
    from vjepa2_core_mlx.training.data.loader import init_data

    np.random.seed(2)
    transform = make_train_transforms(crop_size=32)

    cfgs_mask = [
        {
            "spatial_scale": (0.15, 0.45),
            "temporal_scale": (1.0, 1.0),
            "aspect_ratio": (0.75, 1.5),
            "num_blocks": 1,
            "max_temporal_keep": 1.0,
        },
    ]

    loader, ds = init_data(
        data_paths=video_dir["csv"],
        batch_size=2,
        frames_per_clip=8,
        frame_step=2,
        transform=transform,
        cfgs_mask=cfgs_mask,
        crop_size=(32, 32),
        patch_size=(16, 16),
        tubelet_size=2,
        shuffle=False,
        drop_last=True,
        seed=0,
    )

    assert len(ds) == 3, f"Expected dataset of length 3, got {len(ds)}"

    batch = next(iter(loader))
    clips, masks_enc, masks_pred = batch

    assert isinstance(clips, mx.array)
    assert clips.shape == (2, 3, 8, 32, 32), (
        f"Expected (2, 3, 8, 32, 32), got {clips.shape}"
    )
    assert len(masks_enc) == 1, f"Expected 1 enc mask block, got {len(masks_enc)}"
    assert len(masks_pred) == 1, f"Expected 1 pred mask block, got {len(masks_pred)}"
