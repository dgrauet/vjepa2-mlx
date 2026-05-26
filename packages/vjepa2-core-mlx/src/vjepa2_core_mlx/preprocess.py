# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""V-JEPA 2.1 eval input preprocessor.

Replicates the upstream transform pipeline exactly:
    Resize (short-side, cv2 bilinear, uint8)
    → CenterCrop (round-half-to-even offsets, uint8)
    → /255  (float32)
    → Normalize (mean/std per-channel)
    → add batch axis  → (1, C, T, H, W) as mx.array

Only numpy, cv2, and mlx are used here — torch is test-only.
"""

from __future__ import annotations

import cv2
import mlx.core as mx
import numpy as np


# ---------------------------------------------------------------------------
# Low-level helpers that replicate upstream functional.py exactly
# ---------------------------------------------------------------------------


def _get_resize_sizes(im_h: int, im_w: int, size: int) -> tuple[int, int]:
    """Return (new_h, new_w) for short-side resize to `size`.

    Mirrors upstream ``get_resize_sizes``:
    - Short side set exactly to `size`.
    - Long side = int(...) truncation (NOT round).
    """
    if im_w < im_h:
        ow = size
        oh = int(size * im_h / im_w)
    else:
        oh = size
        ow = int(size * im_w / im_h)
    return oh, ow


def _resize_clip(frames: list[np.ndarray], size: int) -> list[np.ndarray]:
    """Short-side resize each HWC uint8 frame using cv2 bilinear (INTER_LINEAR).

    Mirrors upstream ``resize_clip`` with interpolation="bilinear" for a list
    of (H, W, C) numpy arrays and a scalar ``size``.
    """
    im_h, im_w = frames[0].shape[:2]
    # Early-exit if already the right size (mirrors upstream)
    if (im_w <= im_h and im_w == size) or (im_h <= im_w and im_h == size):
        return frames
    new_h, new_w = _get_resize_sizes(im_h, im_w, size)
    # cv2.resize dsize = (width, height)
    dsize = (new_w, new_h)
    return [cv2.resize(f, dsize, interpolation=cv2.INTER_LINEAR) for f in frames]


def _center_crop_clip(frames: list[np.ndarray], crop_h: int, crop_w: int) -> list[np.ndarray]:
    """Center-crop each HWC frame to (crop_h, crop_w).

    Offsets mirror upstream ``CenterCrop.__call__``:
        x1 = int(round((im_w - w) / 2.0))
        y1 = int(round((im_h - h) / 2.0))
    Python's round() uses banker's rounding (round-half-to-even).
    """
    im_h, im_w = frames[0].shape[:2]
    x1 = int(round((im_w - crop_w) / 2.0))
    y1 = int(round((im_h - crop_h) / 2.0))
    return [f[y1 : y1 + crop_h, x1 : x1 + crop_w, :] for f in frames]


def _clip_to_tensor(frames: list[np.ndarray]) -> np.ndarray:
    """Stack frames into (C, T, H, W) float32, dividing by 255.

    Mirrors upstream ``ClipToTensor`` (numpy path):
    - Each (H, W, C) frame is transposed to (C, H, W) via convert_img.
    - All frames assembled into (C, T, H, W).
    - Divided by 255.0.
    """
    h, w, ch = frames[0].shape
    n_frames = len(frames)
    # Upstream allocates float64 then calls .float() (→ float32) before /255.
    # Allocating float32 directly and dividing in float32 is bit-identical
    # (uint8 → float32 is lossless; the /255 result is the same either way).
    arr = np.zeros((ch, n_frames, h, w), dtype=np.float32)
    for t, frame in enumerate(frames):
        arr[:, t, :, :] = frame.transpose(2, 0, 1)
    arr /= 255.0
    return arr


def _normalize(arr: np.ndarray, mean: tuple, std: tuple) -> np.ndarray:
    """Per-channel normalize (C, T, H, W) float32 array.

    Mirrors upstream ``normalize`` (functional.py):
        clip.sub_(mean[:, None, None, None]).div_(std[:, None, None, None])
    """
    mean_arr = np.array(mean, dtype=np.float32).reshape(-1, 1, 1, 1)
    std_arr = np.array(std, dtype=np.float32).reshape(-1, 1, 1, 1)
    return (arr - mean_arr) / std_arr


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def make_preprocessor(crop_size: int = 384):
    """Return a callable that preprocesses a raw uint8 clip for the V-JEPA 2.1 encoder.

    The returned callable accepts:
    - A list/sequence of HWC uint8 numpy arrays (multi-frame clip), or
    - A single HWC uint8 numpy array (treated as a 1-frame clip).

    Output: ``mx.array`` of shape ``(1, 3, T, crop_size, crop_size)``, float32.

    Pipeline (matches upstream eval transform exactly):
        Resize (short-side = int(crop_size * 256 / 224), cv2 bilinear, uint8)
        → CenterCrop (crop_size × crop_size, uint8)
        → /255 → float32
        → Normalize (ImageNet mean/std)
        → prepend batch dim → (1, C, T, H, W) as mx.array
    """
    resize_size = int(crop_size * 256 / 224)

    def _preprocess(clip: np.ndarray | list[np.ndarray]) -> mx.array:
        # Normalise input: single frame → 1-element list
        if isinstance(clip, np.ndarray) and clip.ndim == 3:
            frames = [clip]
        else:
            frames = list(clip)

        # 1. Resize (uint8)
        frames = _resize_clip(frames, resize_size)

        # 2. CenterCrop (uint8)
        frames = _center_crop_clip(frames, crop_size, crop_size)

        # 3. ClipToTensor: (C, T, H, W) float32, /255
        arr = _clip_to_tensor(frames)

        # 4. Normalize
        arr = _normalize(arr, _IMAGENET_MEAN, _IMAGENET_STD)

        # 5. Add batch axis → (1, C, T, H, W)
        arr = arr[np.newaxis, ...]  # (1, C, T, H, W)

        return mx.array(arr)

    return _preprocess
