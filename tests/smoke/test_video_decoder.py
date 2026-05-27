"""Smoke tests for vjepa2_core_mlx.training.data.decoder.

Backend expectations in this env
---------------------------------
- decord is NOT installed (no Python 3.14 wheel).
- imageio + imageio-ffmpeg ARE installed → active backend is "imageio".

Test strategy
-------------
1. Write a known 16-frame uint8 array to a tmp mp4 (fps=8).
2. Decode a subset [0, 3, 7, 15] via decode_clip.
3. Assert shape (4, H, W, 3), dtype uint8.
4. Assert decoded frames roughly match written frames at those indices
   (mp4 is lossy — tolerance: mean absolute difference < 15 per frame).
5. Assert distinct source frames remain distinct and in order in the decoded
   output (ordering invariant, independent of codec quality).
6. Assert available_backend() == "imageio".
7. Assert forcing backend="decord" raises RuntimeError (not installed here).
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

pytestmark = pytest.mark.smoke

# Guard: skip whole module if imageio is absent (shouldn't happen in CI venv
# but lets the test file import cleanly in minimal envs).
iio = pytest.importorskip("imageio.v3", reason="imageio not installed")

from vjepa2_core_mlx.training.data.decoder import (  # noqa: E402
    available_backend,
    decode_clip,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_HEIGHT = 48
_WIDTH = 64
_N_FRAMES = 16
_INDICES = [0, 3, 7, 15]
_LOSSY_TOL = 15  # mean abs diff per channel, per pixel — generous for H.264


def _make_gradient_frames(n: int, h: int, w: int) -> np.ndarray:
    """Return (n, h, w, 3) uint8 where each frame has a distinct solid colour.

    Frame i gets value ``(i * 16, 255 - i * 16, i * 8)`` so all 16 frames are
    visually and numerically distinct even after lossy compression.
    """
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    for i in range(n):
        r = min(255, i * 16)
        g = max(0, 255 - i * 16)
        b = min(255, i * 8)
        frames[i, :, :, 0] = r
        frames[i, :, :, 1] = g
        frames[i, :, :, 2] = b
    return frames


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tmp_mp4(tmp_path_factory):
    """Write a 16-frame gradient mp4 and return (path, source_frames)."""
    source = _make_gradient_frames(_N_FRAMES, _HEIGHT, _WIDTH)
    tmp_dir = tmp_path_factory.mktemp("video")
    mp4_path = tmp_dir / "test_clip.mp4"
    iio.imwrite(str(mp4_path), source, fps=8)
    return str(mp4_path), source


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_available_backend_is_imageio():
    """In the project venv (Python 3.14, no decord wheel) imageio is active."""
    assert available_backend() == "imageio", (
        f"Expected 'imageio' backend, got {available_backend()!r}"
    )


def test_decode_clip_shape_and_dtype(tmp_mp4):
    path, _ = tmp_mp4
    decoded = decode_clip(path, _INDICES)
    assert decoded.shape == (len(_INDICES), _HEIGHT, _WIDTH, 3), (
        f"Shape mismatch: got {decoded.shape}, "
        f"expected {(len(_INDICES), _HEIGHT, _WIDTH, 3)}"
    )
    assert decoded.dtype == np.uint8, (
        f"dtype mismatch: got {decoded.dtype}, expected uint8"
    )


def test_decode_clip_lossy_fidelity(tmp_mp4):
    """Decoded frames should be close to the written frames (H.264 is lossy)."""
    path, source = tmp_mp4
    decoded = decode_clip(path, _INDICES)
    for out_i, src_i in enumerate(_INDICES):
        diff = np.abs(decoded[out_i].astype(np.int32) - source[src_i].astype(np.int32))
        mean_diff = diff.mean()
        assert mean_diff < _LOSSY_TOL, (
            f"Frame at source index {src_i}: mean abs diff {mean_diff:.2f} "
            f"exceeds tolerance {_LOSSY_TOL}"
        )


def test_decode_clip_frames_are_ordered_and_distinct(tmp_mp4):
    """Distinct source frames should remain distinct and in the correct order.

    We compare the mean R channel of each decoded frame.  Source frames have
    strictly increasing R (0, 48, 112, 240) — this ordering must be preserved.
    """
    path, source = tmp_mp4
    decoded = decode_clip(path, _INDICES)

    # Mean red channel of each decoded frame
    mean_r = [decoded[i, :, :, 0].astype(float).mean() for i in range(len(_INDICES))]

    # Check strictly increasing order
    for i in range(len(mean_r) - 1):
        assert mean_r[i] < mean_r[i + 1], (
            f"Frame ordering violated at position {i}: "
            f"mean_r[{i}]={mean_r[i]:.1f} >= mean_r[{i+1}]={mean_r[i+1]:.1f}"
        )


def test_decode_clip_forced_imageio_backend(tmp_mp4):
    """Explicitly forcing backend='imageio' should work."""
    path, _ = tmp_mp4
    decoded = decode_clip(path, _INDICES, backend="imageio")
    assert decoded.shape == (len(_INDICES), _HEIGHT, _WIDTH, 3)
    assert decoded.dtype == np.uint8


def test_decode_clip_forced_decord_raises():
    """Forcing backend='decord' must raise RuntimeError when decord is absent."""
    # Use any path — the error should come from the import, before file I/O.
    with pytest.raises(RuntimeError):
        decode_clip("nonexistent.mp4", [0], backend="decord")


def test_decode_clip_unknown_backend_raises(tmp_mp4):
    """An unrecognised backend name raises ValueError."""
    path, _ = tmp_mp4
    with pytest.raises(ValueError, match="Unknown backend"):
        decode_clip(path, _INDICES, backend="opencv")
