# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Train-time video transforms for V-JEPA-2.

Mirrors the ``VideoTransform(training=True)`` path from
``app/vjepa_2_1/transforms.py`` and the spatial helpers from
``src/datasets/utils/video/transforms.py`` using numpy + cv2 only
(no PyTorch / torchvision dependency).

Public API
----------
- ``make_train_transforms(...)`` – returns a ``VideoTransform`` instance.
- ``VideoTransform`` – callable ``clip -> np.ndarray`` shaped ``(C, T, H, W)``.

Pipeline (matches upstream training order)
------------------------------------------
1. Convert input clip to float32 array, layout (C, T, H, W).
2. ``random_resized_crop`` (or ``random_resized_crop_with_shift`` if
   ``motion_shift=True``): sample ONE crop box and apply it consistently
   to all frames, then resize to ``crop_size`` x ``crop_size`` with
   cv2 INTER_LINEAR.
3. Optional random horizontal flip (probability 0.5).
4. Divide by 255 and apply ImageNet normalisation; output dtype float32.
   Layout remains (C, T, H, W) to match Phase-1 eval transforms.
5. *auto_augment* – gated OFF (raises ``NotImplementedError`` if enabled).
   Upstream uses ``rand-m7-n4-mstd0.5-inc1`` via PIL/timm; porting that
   RandAugment policy without torchvision is non-trivial and the flag
   defaults to False in all known V-JEPA-2 configs.
6. *reprob > 0* (RandomErasing) – gated OFF (raises ``NotImplementedError``
   if enabled).  The upstream implementation depends on PyTorch tensors and
   is not used in the default training recipe.

Stochasticity
-------------
All random decisions (crop box, flip coin) consume ``numpy.random`` state,
so results are reproducible under ``numpy.random.seed()``.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple, Union

import cv2
import numpy as np

__all__ = ["make_train_transforms", "VideoTransform"]

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

_ClipInput = Union[np.ndarray, Sequence]  # (T,H,W,C) uint8 or list of HWC frames


# ---------------------------------------------------------------------------
# Spatial-crop helpers  (mirrors upstream _get_param_spatial_crop)
# ---------------------------------------------------------------------------

def _get_param_spatial_crop(
    scale: Tuple[float, float],
    ratio: Tuple[float, float],
    height: int,
    width: int,
    num_repeat: int = 10,
) -> Tuple[int, int, int, int]:
    """Sample (i, j, h, w) crop parameters using Inception-style area sampling.

    Exactly matches ``_get_param_spatial_crop`` from the reference
    ``src/datasets/utils/video/transforms.py`` (log-scale aspect, no switch_hw).

    Returns
    -------
    (i, j, h, w): top-left row, top-left col, crop height, crop width.
    """
    area = height * width
    for _ in range(num_repeat):
        target_area = np.random.uniform(scale[0], scale[1]) * area
        log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
        aspect_ratio = math.exp(np.random.uniform(log_ratio[0], log_ratio[1]))

        w = int(round(math.sqrt(target_area * aspect_ratio)))
        h = int(round(math.sqrt(target_area / aspect_ratio)))

        if 0 < w <= width and 0 < h <= height:
            i = int(np.random.randint(0, height - h + 1))
            j = int(np.random.randint(0, width - w + 1))
            return i, j, h, w

    # Fallback to central crop (same as upstream)
    in_ratio = float(width) / float(height)
    if in_ratio < min(ratio):
        w = width
        h = int(round(w / min(ratio)))
    elif in_ratio > max(ratio):
        h = height
        w = int(round(h * max(ratio)))
    else:
        w = width
        h = height
    i = (height - h) // 2
    j = (width - w) // 2
    return i, j, h, w


def _resize_frame(frame_chw: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Resize a single (C, H, W) float32 frame to (C, target_h, target_w).

    Uses cv2 INTER_LINEAR to match upstream bilinear (align_corners=False).
    """
    # cv2.resize expects (H, W, C) or (H, W)
    hwc = frame_chw.transpose(1, 2, 0)  # C H W -> H W C
    resized = cv2.resize(hwc, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    if resized.ndim == 2:
        resized = resized[:, :, np.newaxis]
    return resized.transpose(2, 0, 1)  # H W C -> C H W


# ---------------------------------------------------------------------------
# random_resized_crop  (mirrors upstream, operates on C T H W float32)
# ---------------------------------------------------------------------------

def random_resized_crop(
    images: np.ndarray,
    target_height: int,
    target_width: int,
    scale: Tuple[float, float] = (0.8, 1.0),
    ratio: Tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
) -> np.ndarray:
    """Random-resized crop applied consistently to all frames.

    Matches ``random_resized_crop`` from the reference transforms:
    one box is sampled, the same crop is taken from every frame, then
    all frames are bilinear-resized to (target_height, target_width).

    Parameters
    ----------
    images:
        Float32 array of shape ``(C, T, H, W)``.
    target_height, target_width:
        Output spatial size.
    scale, ratio:
        Inception-style area-scale and aspect-ratio ranges.

    Returns
    -------
    np.ndarray
        Shape ``(C, T, target_height, target_width)``, float32.
    """
    C, T, H, W = images.shape
    i, j, h, w = _get_param_spatial_crop(scale, ratio, H, W)

    out = np.empty((C, T, target_height, target_width), dtype=np.float32)
    for t in range(T):
        frame = images[:, t, i : i + h, j : j + w]  # C h w
        out[:, t] = _resize_frame(frame, target_height, target_width)
    return out


# ---------------------------------------------------------------------------
# random_resized_crop_with_shift  (mirrors upstream motion-shift variant)
# ---------------------------------------------------------------------------

def random_resized_crop_with_shift(
    images: np.ndarray,
    target_height: int,
    target_width: int,
    scale: Tuple[float, float] = (0.8, 1.0),
    ratio: Tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
) -> np.ndarray:
    """Random-resized crop with per-frame linearly interpolated crop boxes.

    Matches ``random_resized_crop_with_shift`` from the reference: two crop
    boxes are sampled (for the first and last frame), and for intermediate
    frames the box parameters are linearly interpolated.

    Parameters
    ----------
    images:
        Float32 array of shape ``(C, T, H, W)``.

    Returns
    -------
    np.ndarray
        Shape ``(C, T, target_height, target_width)``, float32.
    """
    C, T, H, W = images.shape

    i0, j0, h0, w0 = _get_param_spatial_crop(scale, ratio, H, W)
    i1, j1, h1, w1 = _get_param_spatial_crop(scale, ratio, H, W)

    # Linear interpolation of box params across frames (matches torch.linspace)
    def _linspace_int(a: int, b: int, steps: int) -> list:
        if steps == 1:
            return [a]
        return [int(a + (b - a) * t / (steps - 1)) for t in range(steps)]

    i_s = _linspace_int(i0, i1, T)
    j_s = _linspace_int(j0, j1, T)
    h_s = _linspace_int(h0, h1, T)
    w_s = _linspace_int(w0, w1, T)

    out = np.empty((C, T, target_height, target_width), dtype=np.float32)
    for t in range(T):
        frame = images[:, t, i_s[t] : i_s[t] + h_s[t], j_s[t] : j_s[t] + w_s[t]]
        out[:, t] = _resize_frame(frame, target_height, target_width)
    return out


# ---------------------------------------------------------------------------
# Normalisation helper  (mirrors _tensor_normalize_inplace)
# ---------------------------------------------------------------------------

def _normalize(
    images: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Subtract mean and divide by std channel-wise.

    Parameters
    ----------
    images:
        Float32 array shape ``(C, T, H, W)``, values in [0, 255].
    mean, std:
        Shape ``(C,)``, in [0, 255] scale (i.e. ImageNet mean * 255).

    Returns
    -------
    np.ndarray
        Float32 array same shape, normalised.
    """
    # Broadcast over T, H, W: mean/std are (C,) -> reshape to (C,1,1,1)
    mean_ = mean.reshape(mean.shape[0], 1, 1, 1)
    std_ = std.reshape(std.shape[0], 1, 1, 1)
    return (images - mean_) / std_


# ---------------------------------------------------------------------------
# VideoTransform
# ---------------------------------------------------------------------------

class VideoTransform:
    """Train-time video augmentation transform.

    Callable: ``clip -> np.ndarray`` of shape ``(C, T, H, W)``, float32.

    Parameters
    ----------
    crop_size:
        Target spatial size after cropping.
    random_resize_scale:
        Area-scale range ``(min, max)`` for Inception-style crop.
    random_resize_aspect_ratio:
        Aspect-ratio range ``(min, max)``, sampled in log-space.
    random_horizontal_flip:
        If True, flip the whole clip horizontally with probability 0.5.
    auto_augment:
        Must be False (raises ``NotImplementedError`` otherwise).
        Upstream uses ``rand-m7-n4-mstd0.5-inc1`` via PIL/timm which
        requires torchvision; gated off until a pure-numpy port is added.
    motion_shift:
        If True, use ``random_resized_crop_with_shift`` (linearly
        interpolated per-frame boxes) instead of the single-box variant.
    reprob:
        Must be 0.0 (raises ``NotImplementedError`` otherwise).
        Upstream ``RandomErasing`` is PyTorch-specific; gated off.
    normalize:
        ``((mean_R, mean_G, mean_B), (std_R, std_G, std_B))`` in [0,1].
        Internally scaled to [0,255] to match upstream pre-scaling.
    """

    def __init__(
        self,
        crop_size: int = 224,
        random_resize_scale: Tuple[float, float] = (0.3, 1.0),
        random_resize_aspect_ratio: Tuple[float, float] = (3 / 4, 4 / 3),
        random_horizontal_flip: bool = True,
        auto_augment: bool = False,
        motion_shift: bool = False,
        reprob: float = 0.0,
        normalize: Tuple[Tuple[float, float, float], Tuple[float, float, float]] = (
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
        ),
    ) -> None:
        if auto_augment:
            raise NotImplementedError(
                "auto_augment=True is not yet supported in the MLX port. "
                "The upstream uses rand-m7-n4-mstd0.5-inc1 via PIL/timm/torchvision. "
                "Set auto_augment=False (the default) for all standard V-JEPA-2 configs."
            )
        if reprob > 0.0:
            raise NotImplementedError(
                "reprob > 0 (RandomErasing) is not yet supported in the MLX port. "
                "The upstream implementation is PyTorch-specific. "
                "Set reprob=0.0 (the default) for all standard V-JEPA-2 training configs."
            )

        self.crop_size = crop_size
        self.random_resize_scale = random_resize_scale
        self.random_resize_aspect_ratio = random_resize_aspect_ratio
        self.random_horizontal_flip = random_horizontal_flip
        self.motion_shift = motion_shift
        self.reprob = reprob

        # Pre-scale mean/std to [0,255] range (matches upstream non-autoaug path:
        #   self.mean *= 255.0; self.std *= 255.0)
        self.mean = np.array(normalize[0], dtype=np.float32) * 255.0
        self.std = np.array(normalize[1], dtype=np.float32) * 255.0

        self._spatial_transform = (
            random_resized_crop_with_shift if motion_shift else random_resized_crop
        )

    def __call__(self, buffer: _ClipInput) -> np.ndarray:
        """Apply transforms to a video clip.

        Parameters
        ----------
        buffer:
            Either a ``(T, H, W, C)`` uint8/float array or a list of
            ``(H, W, C)`` frames.

        Returns
        -------
        np.ndarray
            Shape ``(C, T, crop_size, crop_size)``, float32,
            ImageNet-normalised (roughly in [-2.5, 2.5]).
        """
        # --- Normalise input to (T, H, W, C) numpy array ---
        if not isinstance(buffer, np.ndarray):
            buffer = np.stack([np.asarray(f) for f in buffer], axis=0)

        # Ensure float32 and layout (C, T, H, W) — matches upstream permute(3,0,1,2)
        buffer = buffer.astype(np.float32)      # T H W C
        buffer = buffer.transpose(3, 0, 1, 2)   # C T H W

        # --- Spatial crop + resize ---
        buffer = self._spatial_transform(
            images=buffer,
            target_height=self.crop_size,
            target_width=self.crop_size,
            scale=self.random_resize_scale,
            ratio=self.random_resize_aspect_ratio,
        )  # C T crop_size crop_size

        # --- Optional horizontal flip (whole clip) ---
        if self.random_horizontal_flip:
            if np.random.uniform() < 0.5:
                buffer = buffer[:, :, :, ::-1].copy()

        # --- Normalise: (x - mean*255) / (std*255) ---
        buffer = _normalize(buffer, self.mean, self.std)

        return buffer  # (C, T, H, W) float32


# ---------------------------------------------------------------------------
# Factory function  (mirrors upstream make_transforms)
# ---------------------------------------------------------------------------

def make_train_transforms(
    crop_size: int = 224,
    random_resize_scale: Tuple[float, float] = (0.3, 1.0),
    random_resize_aspect_ratio: Tuple[float, float] = (3 / 4, 4 / 3),
    random_horizontal_flip: bool = True,
    auto_augment: bool = False,
    motion_shift: bool = False,
    reprob: float = 0.0,
    normalize: Tuple[Tuple[float, float, float], Tuple[float, float, float]] = (
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
    ),
) -> VideoTransform:
    """Create training-time video transforms.

    Mirrors ``make_transforms`` from ``app/vjepa_2_1/transforms.py``
    (training=True path) without PyTorch/torchvision dependencies.

    Parameters
    ----------
    crop_size:
        Output spatial size (height == width).
    random_resize_scale:
        Area-scale range for Inception-style random crop.
    random_resize_aspect_ratio:
        Aspect-ratio range (sampled in log-space), e.g. (3/4, 4/3).
    random_horizontal_flip:
        Flip the clip left-right with probability 0.5.
    auto_augment:
        Must be False (NotImplementedError otherwise; see VideoTransform).
    motion_shift:
        Use per-frame linearly-interpolated crop boxes instead of a
        single box shared across frames.
    reprob:
        RandomErasing probability. Must be 0.0 (NotImplementedError otherwise).
    normalize:
        ``((mean_R, mean_G, mean_B), (std_R, std_G, std_B))`` in [0, 1].
        Defaults to ImageNet statistics.

    Returns
    -------
    VideoTransform
        Callable ``clip -> np.ndarray`` of shape ``(C, T, H, W)`` float32.
    """
    return VideoTransform(
        crop_size=crop_size,
        random_resize_scale=random_resize_scale,
        random_resize_aspect_ratio=random_resize_aspect_ratio,
        random_horizontal_flip=random_horizontal_flip,
        auto_augment=auto_augment,
        motion_shift=motion_shift,
        reprob=reprob,
        normalize=normalize,
    )
