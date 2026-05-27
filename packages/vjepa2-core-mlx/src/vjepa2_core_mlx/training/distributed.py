# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""V-JEPA 2 distributed training utilities for Apple MLX.

Ported from ``src/utils/distributed.py`` (init_distributed, AllReduce).

Public API
----------
    init_distributed() -> (group, rank, world_size)
        Initialise the MLX distributed group.  Returns a (None, 0, 1) triple
        when mx.distributed is not available (single-process fallback mirroring
        upstream's world_size=1 degradation path).

    all_reduce_grads(grads, group) -> grads
        Average gradient tree across all ranks.  Identity when group is None or
        world_size == 1 (matches upstream AllReduce.forward).

    broadcast_params(model, group) -> None
        Synchronise model parameters to rank-0 weights using the all_sum trick
        (MLX has no broadcast primitive).  No-op when group is None/size 1.

    DistributedSampler(num_items, rank, world_size, shuffle, seed)
        Iterable sampler that shards an index range across ranks, mirroring
        PyTorch's DistributedSampler (rank::world_size interleave, padding to
        make total length evenly divisible by world_size).
"""

from __future__ import annotations

import math
from typing import Iterator, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map


# ---------------------------------------------------------------------------
# init_distributed
# ---------------------------------------------------------------------------

def init_distributed():
    """Initialise mx.distributed and return (group, rank, world_size).

    Gracefully falls back to (None, 0, 1) when mx.distributed is not
    available (single-process run), mirroring upstream's behaviour of
    returning world_size=1 when SLURM / dist is unavailable.
    """
    if mx.distributed.is_available():
        g = mx.distributed.init()
        return g, g.rank(), g.size()
    return None, 0, 1


# ---------------------------------------------------------------------------
# all_reduce_grads
# ---------------------------------------------------------------------------

def all_reduce_grads(grads, group):
    """Average gradient tree across all ranks.

    Mirrors upstream ``AllReduce.forward``: divide by world_size THEN
    all_reduce_sum, which is equivalent to a mean-reduction.

    When group is None or world_size == 1 the grads are returned unchanged
    (no communication, no copy).
    """
    if group is None or group.size() == 1:
        return grads

    world_size = group.size()
    return tree_map(
        lambda x: mx.distributed.all_sum(x, group=group) / world_size,
        grads,
    )


# ---------------------------------------------------------------------------
# broadcast_params
# ---------------------------------------------------------------------------

def broadcast_params(model: nn.Module, group, rank: int = 0) -> None:
    """Force all ranks to use rank-0's parameters.

    MLX has no broadcast primitive.  We use the all_sum trick:
      - rank 0 contributes the real parameter value
      - all other ranks contribute zeros
    The sum therefore equals rank-0's value everywhere.

    ``rank`` is the LOCAL rank of the calling process (default 0).  Pass the
    second element of ``init_distributed()`` to this argument.
    """
    if group is None or group.size() == 1:
        return

    def _broadcast_leaf(p: mx.array) -> mx.array:
        val = p if rank == 0 else mx.zeros_like(p)
        return mx.distributed.all_sum(val, group=group)

    new_params = tree_map(_broadcast_leaf, model.parameters())
    model.update(new_params)
    mx.eval(model.parameters())


# ---------------------------------------------------------------------------
# DistributedSampler
# ---------------------------------------------------------------------------

class DistributedSampler:
    """Shard an index range across distributed ranks.

    Mirrors ``torch.utils.data.distributed.DistributedSampler``:
      * Optionally shuffle indices (seeded by ``seed + epoch``).
      * Pad total index list so its length is divisible by ``world_size``.
      * Each rank takes the interleaved shard ``indices[rank::world_size]``.

    Parameters
    ----------
    num_items:
        Total number of dataset items.
    rank:
        This process's rank (0-indexed).
    world_size:
        Total number of processes.
    shuffle:
        Whether to shuffle before sharding (default True).
    seed:
        Base RNG seed (combined with epoch).
    """

    def __init__(
        self,
        num_items: int,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool = True,
        seed: int = 0,
    ) -> None:
        self.num_items = num_items
        self.rank = rank
        self.world_size = world_size
        self.shuffle = shuffle
        self.seed = seed
        self._epoch: int = 0

        # Number of samples per rank after padding (same formula as torch).
        self.num_samples: int = math.ceil(num_items / world_size)
        # Total items after padding to be evenly divisible.
        self.total_size: int = self.num_samples * world_size

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for reproducible shuffling (must be called before each epoch)."""
        self._epoch = epoch

    def __call__(self, epoch: Optional[int] = None) -> list[int]:
        """Return this rank's shard of indices for ``epoch``.

        Parameters
        ----------
        epoch:
            If provided, temporarily overrides the epoch set by
            ``set_epoch``; does not mutate ``self._epoch``.
        """
        e = self._epoch if epoch is None else epoch
        return list(self._iter(e))

    def __iter__(self) -> Iterator[int]:
        return iter(self._iter(self._epoch))

    def __len__(self) -> int:
        return self.num_samples

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _iter(self, epoch: int) -> list[int]:
        import random as _random

        indices = list(range(self.num_items))

        if self.shuffle:
            rng = _random.Random(self.seed + epoch)
            rng.shuffle(indices)

        # Pad with wrap-around to reach total_size (torch behaviour).
        if len(indices) < self.total_size:
            padding = self.total_size - len(indices)
            indices += indices[:padding]

        assert len(indices) == self.total_size

        # Interleaved shard: rank, rank + ws, rank + 2*ws, ...
        shard = indices[self.rank :: self.world_size]
        assert len(shard) == self.num_samples
        return shard
