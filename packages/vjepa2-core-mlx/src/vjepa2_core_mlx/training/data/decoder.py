# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pluggable video frame decoder for the V-JEPA data pipeline.

Backend preference order
------------------------
1. **decord** — faithful to the upstream ``src/datasets/video_dataset.py``
   usage::

       vr = VideoReader(str(path), num_threads=-1, ctx=cpu(0))
       frames = vr.get_batch(list(frame_indices)).asnumpy()  # (T, H, W, 3) uint8

   decord has no Python 3.14 wheel, so this path is coded for correctness but
   will not run in the current project venv.

2. **imageio-ffmpeg** — reads via ``imageio.v3.imiter`` (requires system ffmpeg
   via imageio-ffmpeg).  Reads all frames then selects the requested indices so
   no extra dependency on a seekable container format is needed.

3. Neither importable → ``RuntimeError``.

Public API
----------
- ``decode_clip(path, frame_indices, *, backend=None) -> np.ndarray``
  Returns ``(len(frame_indices), H, W, 3)`` uint8.
- ``available_backend() -> str``
  Returns the name of the backend that *would* be used for the next call
  (``"decord"`` or ``"imageio"``).
"""

from __future__ import annotations

import pathlib
from collections.abc import Sequence

import numpy as np

__all__ = ["available_backend", "decode_clip"]

# ---------------------------------------------------------------------------
# Backend detection
# ---------------------------------------------------------------------------


def _detect_backend() -> str:
    """Return the name of the first importable backend."""
    try:
        import decord  # ty: ignore[unresolved-import]  # noqa: F401

        return "decord"
    except ImportError:
        pass

    try:
        import imageio.v3  # noqa: F401

        return "imageio"
    except ImportError:
        pass

    raise RuntimeError(
        "No video-decoding backend available.  "
        "Install 'decord' (Python ≤3.12) or 'imageio[ffmpeg]' and ensure "
        "a system ffmpeg is reachable by imageio-ffmpeg."
    )


def available_backend() -> str:
    """Return the name of the active video-decoding backend.

    Returns
    -------
    str
        ``"decord"`` if decord is importable, otherwise ``"imageio"``.

    Raises
    ------
    RuntimeError
        If neither backend is importable.
    """
    return _detect_backend()


# ---------------------------------------------------------------------------
# Per-backend decode helpers
# ---------------------------------------------------------------------------


def _decode_decord(path: pathlib.Path, frame_indices: Sequence[int]) -> np.ndarray:
    """Decode *frame_indices* from *path* using decord.

    Matches upstream ``VideoDataset.loadvideo_decord`` exactly::

        vr = VideoReader(fname, num_threads=-1, ctx=cpu(0))
        buffer = vr.get_batch(all_indices).asnumpy()

    Returns
    -------
    np.ndarray
        Shape ``(len(frame_indices), H, W, 3)``, dtype ``uint8``.
    """
    try:
        from decord import VideoReader, cpu  # ty: ignore[unresolved-import]  # type: ignore[import]
    except ImportError as exc:
        raise RuntimeError(
            "backend='decord' was requested but decord is not installed.  "
            "Install decord (requires Python ≤3.12) or use backend='imageio'."
        ) from exc

    vr = VideoReader(str(path), num_threads=-1, ctx=cpu(0))
    frames: np.ndarray = vr.get_batch(list(frame_indices)).asnumpy()
    return frames  # (T, H, W, 3) uint8


def _decode_imageio(path: pathlib.Path, frame_indices: Sequence[int]) -> np.ndarray:
    """Decode *frame_indices* from *path* using imageio + imageio-ffmpeg.

    Reads all frames into memory then selects the requested indices.  This is
    the safest approach for arbitrary mp4/mkv containers when decord is absent.

    Returns
    -------
    np.ndarray
        Shape ``(len(frame_indices), H, W, 3)``, dtype ``uint8``.
    """
    import imageio.v3 as iio  # type: ignore[import]

    all_frames: np.ndarray = np.stack(list(iio.imiter(str(path))))
    # all_frames: (N_total, H, W, 3) uint8
    selected: np.ndarray = all_frames[list(frame_indices)]
    return selected  # (T, H, W, 3) uint8


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def decode_clip(
    path: str | pathlib.Path,
    frame_indices: Sequence[int],
    *,
    backend: str | None = None,
) -> np.ndarray:
    """Decode a subset of frames from a video file.

    Parameters
    ----------
    path:
        Path to the video file (mp4, mkv, avi, …).
    frame_indices:
        Zero-based frame indices to decode.  Must all be < total frame count.
    backend:
        Optional override.  Pass ``"decord"`` or ``"imageio"`` to force a
        specific backend.  Raises ``RuntimeError`` if the forced backend is
        not importable.

    Returns
    -------
    np.ndarray
        Shape ``(len(frame_indices), H, W, 3)``, dtype ``uint8``.

    Raises
    ------
    RuntimeError
        If the requested (or auto-detected) backend is not importable.
    ValueError
        If *backend* names an unknown backend.
    """
    path = pathlib.Path(path)

    if backend is None:
        backend = _detect_backend()

    if backend == "decord":
        return _decode_decord(path, frame_indices)
    elif backend == "imageio":
        return _decode_imageio(path, frame_indices)
    else:
        raise ValueError(f"Unknown backend {backend!r}.  Choose 'decord' or 'imageio'.")
