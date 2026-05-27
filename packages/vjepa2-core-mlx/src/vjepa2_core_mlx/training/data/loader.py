# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pure-Python batched data loader for V-JEPA-2 MLX training.

Mirrors the wiring from ``src/datasets/data_manager.py`` (``init_data``) but
drops all distributed / torch-DataLoader machinery — single-device, no
multiprocessing required.

Public API
----------
- ``make_dataloader(dataset, batch_size, collator=None, shuffle=True,
      drop_last=True, seed=0)``
  Returns a :class:`DataLoader` iterable.

- ``init_data(data_paths, batch_size, frames_per_clip, frame_step, ...)``
  Convenience that builds :class:`~vjepa2_core_mlx.training.data.video_dataset.VideoDataset`
  + :class:`~vjepa2_core_mlx.training.masks.multiseq_multiblock3d.MaskCollator`
  + the loader together.  Mirrors ``data_manager.init_data`` signature loosely;
  returns ``(data_loader, dataset)``.
"""

from __future__ import annotations

from logging import getLogger
from typing import Any, Callable, Iterable, List, Optional, Tuple, Union

import mlx.core as mx
import numpy as np

__all__ = ["DataLoader", "make_dataloader", "init_data"]

logger = getLogger(__name__)


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------

class DataLoader:
    """Lightweight, pure-Python batched iterator over a dataset.

    Mirrors the semantics of the torch DataLoader used in
    ``data_manager.init_data`` but requires no multiprocessing and no
    torch dependency.

    Per-epoch behaviour
    -------------------
    Each call to ``__iter__`` shuffles a fresh index permutation (seeded
    incrementally from *seed*) and iterates over it in ``batch_size`` chunks.
    When ``drop_last=True`` (default) the final incomplete batch is silently
    discarded.

    Yielded batches
    ---------------
    * **Without collator** (``collator=None``): ``(clips_mx, labels)``

      - ``clips_mx`` — ``mx.array`` of shape ``(B, C, T, H, W)`` float32.
      - ``labels``   — list of length *B*.

    * **With collator**: ``(clips_mx, masks_enc, masks_pred)``

      The collator is a
      :class:`~vjepa2_core_mlx.training.masks.multiseq_multiblock3d.MaskCollator`.
      Its ``__call__`` takes the raw list of ``(clips_list, label, clip_indices)``
      dataset samples and returns ``fpc_collations``, a list of
      ``(fpc_batch, collated_masks_enc, collated_masks_pred)`` tuples — one per
      distinct ``frames_per_clip`` value in the batch (typically one).

      The loader takes the first (and usually only) collation and yields:

      - ``clips_mx``   — ``mx.array (B, C, T, H, W)`` stacked from ``clips_list[0]``
        of each sample.
      - ``masks_enc``  — list of ``mx.array (B, K)`` int32 index arrays (one per
        mask config block).
      - ``masks_pred`` — list of ``mx.array (B, K)`` int32 index arrays.

    Parameters
    ----------
    dataset:
        Any object with ``__len__`` and ``__getitem__`` returning
        ``(clips_list, label, clip_indices)`` tuples.
    batch_size:
        Number of samples per batch.
    collator:
        Optional
        :class:`~vjepa2_core_mlx.training.masks.multiseq_multiblock3d.MaskCollator`
        instance.
    shuffle:
        Shuffle the index order each epoch.
    drop_last:
        Drop the last batch when ``len(dataset) % batch_size != 0``.
    seed:
        Base RNG seed; incremented per epoch for reproducible but varied
        shuffles across epochs.
    """

    def __init__(
        self,
        dataset,
        batch_size: int,
        collator=None,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.collator = collator
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self._epoch = 0
        self.rank = rank
        self.world_size = world_size

    # ------------------------------------------------------------------
    # Iteration
    # ------------------------------------------------------------------

    def __iter__(self):
        n = len(self.dataset)
        epoch = self._epoch
        self._epoch += 1

        if self.world_size > 1:
            # Sharded iteration: delegate index generation to DistributedSampler.
            # DistributedSampler pads + interleaves so each rank sees an equal
            # number of items (same contract as torch DistributedSampler).
            from vjepa2_core_mlx.training.distributed import DistributedSampler
            sampler = DistributedSampler(
                num_items=n,
                rank=self.rank,
                world_size=self.world_size,
                shuffle=self.shuffle,
                seed=self.seed,
            )
            indices = np.array(sampler(epoch=epoch), dtype=np.int64)
        else:
            rng = np.random.RandomState(self.seed + epoch)
            indices = rng.permutation(n) if self.shuffle else np.arange(n)

        n_indices = len(indices)
        start = 0
        while start + self.batch_size <= n_indices or (
            not self.drop_last and start < n_indices
        ):
            end = min(start + self.batch_size, n_indices)
            batch_indices = indices[start:end]
            start = end

            # Collect raw samples from the dataset
            samples = [self.dataset[int(i)] for i in batch_indices]

            if self.collator is not None:
                yield self._collate_with_masks(samples)
            else:
                yield self._collate_no_masks(samples)

    # ------------------------------------------------------------------
    # Internal collation helpers
    # ------------------------------------------------------------------

    def _collate_no_masks(self, samples):
        """Stack clips and collect labels; no mask collation."""
        clips_list = []
        labels = []
        for sample in samples:
            clips, label, _clip_indices = sample
            # clips is a list of num_clips arrays (C, T, H, W) float32
            clips_list.append(clips[0])
            labels.append(label)

        # Stack → (B, C, T, H, W)
        clips_np = np.stack(clips_list, axis=0)  # (B, C, T, H, W)
        clips_mx = mx.array(clips_np)
        return clips_mx, labels

    def _collate_with_masks(self, samples):
        """Run the MaskCollator then convert masks to mx.array.

        MaskCollator.__call__(batch) signature
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        * ``batch``: list of raw dataset samples —
          ``[(clips_list, label, clip_indices), ...]``.
        * Returns ``fpc_collations``: a list of
          ``(fpc_batch, collated_masks_enc, collated_masks_pred)`` — one
          entry per distinct ``frames_per_clip`` in the batch.

          - ``fpc_batch`` — the raw sub-list of samples for that fpc.
          - ``collated_masks_enc`` — list of ``np.ndarray (B, K_enc)`` int32,
            one per mask-config block.
          - ``collated_masks_pred`` — list of ``np.ndarray (B, K_pred)`` int32,
            one per mask-config block.

        We take the first collation (typically the only one for a
        single-dataset run), pull clips from it, and convert masks to
        mx.array.
        """
        fpc_collations = self.collator(samples)

        if not fpc_collations:
            raise RuntimeError(
                "MaskCollator returned an empty fpc_collations list. "
                "Check that dataset frames_per_clip matches collator's dataset_fpcs."
            )

        # Use the first (and typically only) collation
        fpc_batch, collated_masks_enc, collated_masks_pred = fpc_collations[0]

        # Stack clips from the sub-batch: each sample → clips[0] is (C, T, H, W)
        clips_list = [s[0][0] for s in fpc_batch]
        clips_np = np.stack(clips_list, axis=0)  # (B, C, T, H, W)
        clips_mx = mx.array(clips_np)

        # Convert mask arrays to mx.array int32
        masks_enc = [mx.array(m.astype(np.int32)) for m in collated_masks_enc]
        masks_pred = [mx.array(m.astype(np.int32)) for m in collated_masks_pred]

        return clips_mx, masks_enc, masks_pred

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Number of batches per epoch (respects drop_last and sharding)."""
        import math as _math
        n = len(self.dataset)
        if self.world_size > 1:
            # DistributedSampler pads to ceil(n / world_size) * world_size.
            n_per_rank = _math.ceil(n / self.world_size)
        else:
            n_per_rank = n
        if self.drop_last:
            return n_per_rank // self.batch_size
        return (n_per_rank + self.batch_size - 1) // self.batch_size


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def make_dataloader(
    dataset,
    batch_size: int,
    collator=None,
    shuffle: bool = True,
    drop_last: bool = True,
    seed: int = 0,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader:
    """Create a :class:`DataLoader` for a V-JEPA-2 dataset.

    Parameters
    ----------
    dataset:
        A :class:`~vjepa2_core_mlx.training.data.video_dataset.VideoDataset`
        instance (or any object with ``__len__`` + ``__getitem__`` returning
        ``(clips_list, label, clip_indices)``).
    batch_size:
        Number of samples per batch.
    collator:
        Optional
        :class:`~vjepa2_core_mlx.training.masks.multiseq_multiblock3d.MaskCollator`.
        When provided each yielded batch is
        ``(clips_mx, masks_enc, masks_pred)``; otherwise
        ``(clips_mx, labels)``.
    shuffle:
        Shuffle indices at the start of each epoch.
    drop_last:
        Discard the final incomplete batch.
    seed:
        Base NumPy RNG seed.
    rank:
        This process's rank (0-indexed).  Default 0.  Ignored when
        ``world_size == 1``.
    world_size:
        Total number of processes.  When > 1, dataset indices are sharded
        across ranks using :class:`~vjepa2_core_mlx.training.distributed.DistributedSampler`
        so each rank iterates only its own shard.  When ``world_size == 1``
        (default) behaviour is unchanged.

    Returns
    -------
    DataLoader
        An iterable that yields batches; each call to ``iter()`` starts a new
        epoch with an incremented internal seed offset.
    """
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        collator=collator,
        shuffle=shuffle,
        drop_last=drop_last,
        seed=seed,
        rank=rank,
        world_size=world_size,
    )


# ---------------------------------------------------------------------------
# init_data  (mirrors data_manager.init_data loosely — single-device)
# ---------------------------------------------------------------------------

def init_data(
    data_paths: Union[str, List],
    batch_size: int,
    frames_per_clip: int = 16,
    frame_step: Optional[int] = 4,
    fps: Optional[float] = None,
    duration: Optional[float] = None,
    num_clips: int = 1,
    dataset_fpcs: Optional[List[int]] = None,
    transform: Optional[Callable] = None,
    shared_transform: Optional[Callable] = None,
    cfgs_mask: Optional[List[dict]] = None,
    crop_size: Tuple[int, int] = (224, 224),
    patch_size: Tuple[int, int] = (16, 16),
    tubelet_size: int = 2,
    random_clip_sampling: bool = True,
    allow_clip_overlap: bool = False,
    filter_short_videos: bool = False,
    filter_long_videos: int = int(1e9),
    datasets_weights: Optional[List[float]] = None,
    shuffle: bool = True,
    drop_last: bool = True,
    seed: int = 0,
    rank: int = 0,
    world_size: int = 1,
):
    """Build a :class:`~vjepa2_core_mlx.training.data.video_dataset.VideoDataset`
    + optional
    :class:`~vjepa2_core_mlx.training.masks.multiseq_multiblock3d.MaskCollator`
    + a :class:`DataLoader`, all wired together.

    Mirrors ``src/datasets/data_manager.init_data`` but targets single-device
    inference-training only (no distributed sampler, no weighted sampler —
    those are Phase 4c concerns).

    Parameters
    ----------
    data_paths:
        CSV path(s) or list of ``(path, label)`` pairs — forwarded to
        :class:`VideoDataset`.
    batch_size:
        Samples per batch.
    frames_per_clip:
        Frames per clip for the dataset (and for the MaskCollator
        ``dataset_fpcs``).
    frame_step:
        Temporal stride between frames (mutually exclusive with *fps* /
        *duration*).
    fps, duration:
        Alternative frame-sampling specifications; mutually exclusive with
        *frame_step*.
    num_clips:
        Number of clips to sample per video.
    dataset_fpcs:
        Per-dataset ``frames_per_clip`` override list; if None uses
        ``[frames_per_clip]``.
    transform, shared_transform:
        Per-clip / whole-buffer transform callables.
    cfgs_mask:
        List of mask-config dicts (same schema as upstream ``cfgs_mask``).
        Each dict may contain: ``spatial_scale``, ``temporal_scale``,
        ``aspect_ratio``, ``num_blocks``, ``max_temporal_keep``,
        ``max_keep``, ``full_complement``, ``pred_full_complement``,
        ``inv_block``.  When *None* no MaskCollator is created and the
        loader yields ``(clips_mx, labels)``.
    crop_size:
        ``(H, W)`` spatial size fed to the MaskCollator.
    patch_size:
        ``(pH, pW)`` spatial patch size fed to the MaskCollator.
    tubelet_size:
        Temporal patch size fed to the MaskCollator.
    random_clip_sampling, allow_clip_overlap, filter_short_videos,
    filter_long_videos, datasets_weights:
        Forwarded verbatim to :class:`VideoDataset`.
    shuffle, drop_last, seed:
        Forwarded to :class:`DataLoader`.
    rank:
        This process's rank (0-indexed).  Default 0.  Ignored when
        ``world_size == 1``.
    world_size:
        Total number of processes.  When > 1, dataset indices are sharded
        across ranks.  When ``world_size == 1`` (default) behaviour is
        unchanged.

    Returns
    -------
    (data_loader, dataset)
        - ``data_loader`` — a :class:`DataLoader` instance.
        - ``dataset``     — the underlying
          :class:`~vjepa2_core_mlx.training.data.video_dataset.VideoDataset`.
    """
    from vjepa2_core_mlx.training.data.video_dataset import VideoDataset
    from vjepa2_core_mlx.training.masks.multiseq_multiblock3d import MaskCollator

    # ------------------------------------------------------------------
    # Build dataset
    # ------------------------------------------------------------------
    _fpcs = dataset_fpcs if dataset_fpcs is not None else [frames_per_clip]

    dataset = VideoDataset(
        data_paths=data_paths,
        datasets_weights=datasets_weights,
        frames_per_clip=frames_per_clip,
        fps=fps,
        dataset_fpcs=dataset_fpcs,
        frame_step=frame_step,
        num_clips=num_clips,
        transform=transform,
        shared_transform=shared_transform,
        random_clip_sampling=random_clip_sampling,
        allow_clip_overlap=allow_clip_overlap,
        filter_short_videos=filter_short_videos,
        filter_long_videos=filter_long_videos,
        duration=duration,
    )

    # ------------------------------------------------------------------
    # Build mask collator (optional)
    # ------------------------------------------------------------------
    collator = None
    if cfgs_mask is not None:
        collator = MaskCollator(
            cfgs_mask=cfgs_mask,
            dataset_fpcs=_fpcs,
            crop_size=crop_size,
            patch_size=patch_size,
            tubelet_size=tubelet_size,
        )

    # ------------------------------------------------------------------
    # Build loader
    # ------------------------------------------------------------------
    data_loader = make_dataloader(
        dataset=dataset,
        batch_size=batch_size,
        collator=collator,
        shuffle=shuffle,
        drop_last=drop_last,
        seed=seed,
        rank=rank,
        world_size=world_size,
    )

    return data_loader, dataset
