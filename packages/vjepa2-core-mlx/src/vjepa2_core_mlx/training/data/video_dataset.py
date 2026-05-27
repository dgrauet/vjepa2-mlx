# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pure-Python VideoDataset for V-JEPA-2 (no torch / pandas).

Mirrors ``src/datasets/video_dataset.py`` from the upstream reference,
replacing:
- ``torch.utils.data.Dataset`` → plain Python class (no base)
- ``pandas.read_csv``          → stdlib ``csv`` module
- ``decord.VideoReader``       → ``decode_clip`` (Task-1 porter)
- torch DataLoader / sampler   → dropped (Phase-4c concern)

Frame-sampling logic is reproduced verbatim from
``VideoDataset.loadvideo_decord`` in the reference.

Public API
----------
- ``VideoDataset(data_paths, ...)``  — init from CSV path or list of
  (path, label) tuples.
- ``__len__``
- ``__getitem__(index) -> (clip, label, clip_indices)``
"""

from __future__ import annotations

import csv
import math
import os
import warnings
from logging import getLogger
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from vjepa2_core_mlx.training.data.decoder import decode_clip

__all__ = ["VideoDataset"]

_GLOBAL_SEED = 0
logger = getLogger(__name__)


class VideoDataset:
    """Video dataset for V-JEPA-2 training.

    Parameters
    ----------
    data_paths:
        Either a path (str) to a CSV file *or* a list of ``(path, label)``
        tuples.  When a CSV path is given, the file is read with the stdlib
        ``csv`` module.  The upstream CSV format is space-separated
        ``path label`` rows (no header); the reader tries space first, then
        ``::`` as a fallback delimiter to handle captioning datasets.
    datasets_weights:
        Per-dataset sampling weights (forwarded to downstream sampler).
        Must have the same length as *data_paths* when *data_paths* is a
        list of CSV paths.  Not used internally by ``__getitem__``.
    frames_per_clip:
        Number of frames in each clip.
    dataset_fpcs:
        Per-dataset overrides for *frames_per_clip*.  Must have the same
        length as *data_paths* when given.
    frame_step:
        Temporal stride between sampled frames (mutually exclusive with
        *fps* and *duration*; exactly one must be non-None).
    fps:
        Target sampling FPS (mutually exclusive with *frame_step* and
        *duration*).
    duration:
        Clip duration in seconds (mutually exclusive with *frame_step* and
        *fps*).
    num_clips:
        Number of non-overlapping clips to sample per video.
    transform:
        Optional callable ``(T,H,W,C) uint8 np.ndarray -> any`` applied
        to each clip.  When provided the clip in the returned tuple is the
        transformed value; otherwise it is the raw ``(T,H,W,C)`` uint8
        array.
    shared_transform:
        Applied to the full multi-clip buffer *before* splitting into
        individual clips (mirrors upstream).
    random_clip_sampling:
        If True (default), sample a random start offset within each
        partition; otherwise use a deterministic offset (``end_indx =
        clip_len``).
    allow_clip_overlap:
        If True and the video is shorter than ``clip_len``, allow clips to
        overlap across partition boundaries.
    filter_short_videos:
        If True, skip videos whose frame count is less than ``clip_len``.
    filter_long_videos:
        Skip videos whose file size (bytes) exceeds this threshold.
    """

    def __init__(
        self,
        data_paths: Union[str, List[str], List[Tuple]],
        datasets_weights: Optional[List[float]] = None,
        frames_per_clip: int = 16,
        fps: Optional[float] = None,
        dataset_fpcs: Optional[List[int]] = None,
        frame_step: Optional[int] = 4,
        num_clips: int = 1,
        transform: Optional[Callable] = None,
        shared_transform: Optional[Callable] = None,
        random_clip_sampling: bool = True,
        allow_clip_overlap: bool = False,
        filter_short_videos: bool = False,
        filter_long_videos: int = int(10**9),
        duration: Optional[float] = None,
    ) -> None:
        # Upstream validates that exactly one of (fps, duration, frame_step) is set.
        if sum([v is not None for v in (fps, duration, frame_step)]) != 1:
            raise ValueError(
                f"Must specify exactly one of either {fps=}, {duration=}, or {frame_step=}."
            )

        self.datasets_weights = datasets_weights
        self.frame_step = frame_step
        self.num_clips = num_clips
        self.transform = transform
        self.shared_transform = shared_transform
        self.random_clip_sampling = random_clip_sampling
        self.allow_clip_overlap = allow_clip_overlap
        self.filter_short_videos = filter_short_videos
        self.filter_long_videos = filter_long_videos
        self.duration = duration
        self.fps = fps

        # ------------------------------------------------------------------
        # Accept either a single path or a list of paths / (path,label) pairs
        # ------------------------------------------------------------------
        if isinstance(data_paths, str):
            data_paths = [data_paths]

        # Detect whether the caller passed a flat list of (path, label) pairs
        # directly (e.g. [(vid1.mp4, 0), (vid2.mp4, 1)]) rather than a list
        # of CSV/npy path strings.  We identify this case when the first
        # element is itself a tuple/list (and therefore not a plain CSV path).
        _is_flat_pairs = (
            len(data_paths) > 0
            and isinstance(data_paths[0], (list, tuple))
        )
        if _is_flat_pairs:
            # Treat the whole list as a single dataset of (path, label) pairs.
            data_paths = [data_paths]

        # Per-dataset frames_per_clip
        if dataset_fpcs is None:
            self.dataset_fpcs = [frames_per_clip for _ in data_paths]
        else:
            if len(dataset_fpcs) != len(data_paths):
                raise ValueError(
                    "Frames per clip not properly specified for data paths"
                )
            self.dataset_fpcs = dataset_fpcs

        # ------------------------------------------------------------------
        # Load video paths and labels
        # ------------------------------------------------------------------
        samples: List = []
        labels: List = []
        self.num_samples_per_dataset: List[int] = []

        for data_path in data_paths:
            if isinstance(data_path, (list, tuple)):
                # A list of (path, label) pairs for one "dataset".
                for entry in data_path:
                    samples.append(entry[0])
                    labels.append(entry[1])
                self.num_samples_per_dataset.append(len(data_path))

            elif isinstance(data_path, str) and data_path.endswith(".csv"):
                path_samples, path_labels = _read_csv(data_path)
                samples.extend(path_samples)
                labels.extend(path_labels)
                self.num_samples_per_dataset.append(len(path_samples))

            else:
                raise ValueError(
                    f"Unsupported data_path format: {data_path!r}. "
                    "Expected a .csv path or list of (path, label) pairs."
                )

        # Cumulative start indices per dataset — mirrors upstream ConcatIndices
        self._dataset_starts: List[int] = []
        cumsum = 0
        for n in self.num_samples_per_dataset:
            self._dataset_starts.append(cumsum)
            cumsum += n

        # Optional per-sample weights for downstream weighted sampler
        self.sample_weights: Optional[List[float]] = None
        if self.datasets_weights is not None:
            self.sample_weights = []
            for dw, ns in zip(self.datasets_weights, self.num_samples_per_dataset):
                self.sample_weights += [dw / ns] * ns

        self.samples = samples
        self.labels = labels

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        """Return ``(clips, label, clip_indices)`` for the sample at *index*.

        *clips* is a list of length *num_clips*; each element is either the
        raw ``(T, H, W, C)`` uint8 array or the result of calling
        ``self.transform`` on it (if a transform was provided).
        """
        sample = self.samples[index]
        loaded_sample = None

        while loaded_sample is None:
            if not isinstance(sample, str):
                logger.warning("Invalid sample.")
            else:
                ext = sample.split(".")[-1].lower()
                if ext in ("jpg", "png", "jpeg"):
                    loaded_sample = self._get_item_image(index)
                else:
                    loaded_sample = self._get_item_video(index)

            if loaded_sample is None:
                index = np.random.randint(self.__len__())
                sample = self.samples[index]

        return loaded_sample

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _dataset_idx_for(self, index: int) -> int:
        """Return the dataset index that contains global sample *index*."""
        for ds_idx, start in enumerate(self._dataset_starts):
            end = (
                self._dataset_starts[ds_idx + 1]
                if ds_idx + 1 < len(self._dataset_starts)
                else len(self.samples)
            )
            if start <= index < end:
                return ds_idx
        raise IndexError(
            f"Index {index} out of range for dataset of size {len(self.samples)}"
        )

    def _get_item_video(self, index: int):
        sample = self.samples[index]
        dataset_idx = self._dataset_idx_for(index)
        frames_per_clip = self.dataset_fpcs[dataset_idx]

        buffer, clip_indices = self._loadvideo(sample, frames_per_clip)
        if buffer is None or len(buffer) == 0:
            return None

        label = self.labels[index]

        def split_into_clips(video):
            fpc = frames_per_clip
            nc = self.num_clips
            return [video[i * fpc : (i + 1) * fpc] for i in range(nc)]

        if self.shared_transform is not None:
            buffer = self.shared_transform(buffer)
        buffer = split_into_clips(buffer)
        if self.transform is not None:
            buffer = [self.transform(clip) for clip in buffer]

        return buffer, label, clip_indices

    def _get_item_image(self, index: int):
        """Handle image files (replicated from upstream get_item_image)."""
        import imageio.v3 as iio  # type: ignore[import]

        sample = self.samples[index]
        dataset_idx = self._dataset_idx_for(index)
        fpc = self.dataset_fpcs[dataset_idx]

        try:
            frame = iio.imread(sample)  # H W C uint8
            if frame.ndim == 2:
                frame = np.stack([frame, frame, frame], axis=-1)
        except Exception:
            return None

        label = self.labels[index]
        clip_indices = [np.arange(start=0, stop=fpc, dtype=np.int32)]

        # Replicate single frame fpc times: (T, H, W, C) — matches upstream repeat
        buffer = np.stack([frame] * fpc, axis=0)  # T H W C

        if self.shared_transform is not None:
            buffer = self.shared_transform(buffer)

        if self.transform is not None:
            buffer = [self.transform(buffer)]

        return buffer, label, clip_indices

    def _loadvideo(
        self, sample: str, fpc: int
    ) -> Tuple[Optional[np.ndarray], Optional[List[np.ndarray]]]:
        """Load video frames and compute frame indices.

        Replicates ``loadvideo_decord`` from the upstream reference exactly:

        1. Validate path and file size.
        2. Determine ``fstp`` (frame step) from ``frame_step`` / ``fps`` /
           ``duration``.
        3. Compute ``clip_len = fpc * fstp``.
        4. Optionally filter short videos.
        5. Partition the video into ``num_clips`` equal segments.
        6. For each partition sample frame indices using either:
           a. Random window within segment (``partition_len > clip_len``), or
           b. Pad-to-clip_len scheme (``partition_len <= clip_len``).
        7. Decode only the selected frames via ``decode_clip``.

        Returns ``(buffer, clip_indices)`` where *buffer* is
        ``(T_total, H, W, 3)`` uint8 and *clip_indices* is a list of
        ``num_clips`` index arrays.
        """
        fname = sample
        if not os.path.exists(fname):
            warnings.warn(f"video path not found {fname=}")
            return [], None

        _fsize = os.path.getsize(fname)
        if _fsize > self.filter_long_videos:
            warnings.warn(f"skipping long video of size {_fsize=} (bytes)")
            return [], None

        # ------------------------------------------------------------------
        # Determine total frame count without decoding all frames
        # ------------------------------------------------------------------
        try:
            num_frames, video_fps = _probe_video(fname)
        except Exception as exc:
            logger.warning(f"Failed to probe video {fname}: {exc}")
            return [], None

        # ------------------------------------------------------------------
        # Compute effective frame step (fstp)
        # ------------------------------------------------------------------
        fstp = self.frame_step
        if self.duration is not None or self.fps is not None:
            try:
                _video_fps = math.ceil(video_fps)
            except Exception as e:
                logger.warning(e)
                _video_fps = 30  # fallback

            if self.duration is not None:
                assert self.fps is None
                fstp = int(self.duration * _video_fps / fpc)
            else:
                assert self.duration is None
                fstp = _video_fps // self.fps

        assert fstp is not None and fstp > 0
        clip_len = int(fpc * fstp)

        if self.filter_short_videos and num_frames < clip_len:
            warnings.warn(f"skipping video of length {num_frames}")
            return [], None

        # ------------------------------------------------------------------
        # Partition video and sample frame indices
        # (verbatim from upstream loadvideo_decord)
        # ------------------------------------------------------------------
        partition_len = num_frames // self.num_clips

        all_indices: List[int] = []
        clip_indices: List[np.ndarray] = []

        for i in range(self.num_clips):
            if partition_len > clip_len:
                # Sample a random (or deterministic) window within the segment
                end_indx = clip_len
                if self.random_clip_sampling:
                    end_indx = np.random.randint(clip_len, partition_len)
                start_indx = end_indx - clip_len
                indices = np.linspace(start_indx, end_indx, num=fpc)
                indices = np.clip(indices, start_indx, end_indx - 1).astype(np.int64)
                # Offset into global video timeline
                indices = indices + i * partition_len
            else:
                if not self.allow_clip_overlap:
                    indices = np.linspace(0, partition_len, num=partition_len // fstp)
                    indices = np.concatenate(
                        (
                            indices,
                            np.ones(fpc - partition_len // fstp) * partition_len,
                        )
                    )
                    indices = np.clip(indices, 0, partition_len - 1).astype(np.int64)
                    indices = indices + i * partition_len
                else:
                    sample_len = min(clip_len, num_frames) - 1
                    indices = np.linspace(0, sample_len, num=sample_len // fstp)
                    indices = np.concatenate(
                        (
                            indices,
                            np.ones(fpc - sample_len // fstp) * sample_len,
                        )
                    )
                    indices = np.clip(indices, 0, sample_len - 1).astype(np.int64)
                    clip_step = 0
                    if num_frames > clip_len:
                        clip_step = (num_frames - clip_len) // (self.num_clips - 1)
                    indices = indices + i * clip_step

            clip_indices.append(indices)
            all_indices.extend(list(indices))

        # Clamp to valid frame range (guard against edge cases at partition boundaries)
        all_indices_clamped = [int(np.clip(idx, 0, num_frames - 1)) for idx in all_indices]

        try:
            buffer = decode_clip(fname, all_indices_clamped)  # (T, H, W, 3) uint8
        except Exception as exc:
            logger.warning(f"Failed to decode {fname}: {exc}")
            return [], None

        return buffer, clip_indices


# ---------------------------------------------------------------------------
# CSV reader  (stdlib csv, no pandas)
# ---------------------------------------------------------------------------

def _read_csv(path: str) -> Tuple[List[str], List]:
    """Read a space- or comma-separated CSV with columns ``path label``.

    Matches the upstream pandas call::

        pd.read_csv(data_path, header=None, delimiter=" ")

    with a fallback to ``::`` for captioning datasets.

    Returns
    -------
    (samples, labels): two parallel lists.
    """
    samples: List[str] = []
    labels: List = []

    # Try space delimiter first (upstream default), then '::' fallback.
    for delimiter in (" ", "::"):
        _samples: List[str] = []
        _labels: List = []
        try:
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.reader(f, delimiter=delimiter)
                for row in reader:
                    if not row:
                        continue
                    _samples.append(row[0])
                    _labels.append(row[1] if len(row) > 1 else 0)
            # Accept this parse if every row has >= 1 column
            if _samples:
                samples = _samples
                labels = _labels
                break
        except Exception:
            continue

    return samples, labels


# ---------------------------------------------------------------------------
# Video probe  (frame count + fps without decoding all frames)
# ---------------------------------------------------------------------------

def _probe_video(path: str) -> Tuple[int, float]:
    """Return ``(num_frames, fps)`` for a video file without full decode.

    Tries decord first (exact), then imageio container metadata, then a
    full decode count as last resort.
    """
    # --- decord ---
    try:
        from decord import VideoReader, cpu  # type: ignore[import]
        vr = VideoReader(str(path), num_threads=-1, ctx=cpu(0))
        fps = float(vr.get_avg_fps())
        return len(vr), fps
    except ImportError:
        pass
    except Exception:
        pass

    # --- imageio full-decode fallback ---
    import imageio.v3 as iio  # type: ignore[import]
    frames = list(iio.imiter(str(path)))
    return len(frames), 30.0
