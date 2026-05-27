# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Parity / unit tests for vjepa2_core_mlx.training.distributed.

All tests run in a single-process environment (world_size == 1).
No real multi-process coordination is needed:
  - init_distributed() and all_reduce_grads() are tested through the real
    mx.distributed single-proc path (which behaves as a no-op group).
  - DistributedSampler sharding correctness is validated via pure-Python
    logic without spawning sub-processes.
"""

from __future__ import annotations

import numpy as np
import pytest

import mlx.core as mx
import mlx.nn as nn

from vjepa2_core_mlx.training.distributed import (
    DistributedSampler,
    all_reduce_grads,
    broadcast_params,
    init_distributed,
)


# ---------------------------------------------------------------------------
# init_distributed
# ---------------------------------------------------------------------------

class TestInitDistributed:
    def test_returns_triple(self):
        result = init_distributed()
        assert len(result) == 3, "expected (group, rank, world_size)"

    def test_single_proc_world_size(self):
        _group, rank, world_size = init_distributed()
        # In a single-process run mx.distributed reports size 1.
        assert world_size == 1
        assert rank == 0

    def test_group_type_or_none(self):
        group, _rank, _ws = init_distributed()
        # Either a real Group (size-1) or None.
        assert group is None or hasattr(group, "rank")


# ---------------------------------------------------------------------------
# all_reduce_grads
# ---------------------------------------------------------------------------

class TestAllReduceGrads:
    def _make_grads(self):
        return {
            "layer1": {"weight": mx.ones((4, 4)), "bias": mx.full((4,), 2.0)},
            "layer2": {"weight": mx.full((3, 3), 3.0)},
        }

    def test_none_group_is_identity(self):
        grads = self._make_grads()
        result = all_reduce_grads(grads, group=None)
        # Must be the same object (no copy) for efficiency.
        assert result is grads

    def test_single_proc_group_is_identity(self):
        group, _rank, world_size = init_distributed()
        assert world_size == 1
        grads = self._make_grads()
        result = all_reduce_grads(grads, group=group)
        # With world_size == 1 the function short-circuits before any
        # communication, returning the unchanged tree.
        assert result is grads

    def test_none_group_values_unchanged(self):
        grads = {"w": mx.full((2, 2), 5.0)}
        result = all_reduce_grads(grads, group=None)
        np.testing.assert_allclose(
            np.array(result["w"]),
            np.full((2, 2), 5.0),
        )


# ---------------------------------------------------------------------------
# DistributedSampler — world_size == 1
# ---------------------------------------------------------------------------

class TestDistributedSamplerSingleProc:
    def test_yields_all_indices_no_shuffle(self):
        sampler = DistributedSampler(num_items=10, world_size=1, shuffle=False)
        indices = list(sampler)
        assert sorted(indices) == list(range(10))

    def test_yields_all_indices_with_shuffle(self):
        sampler = DistributedSampler(num_items=10, world_size=1, shuffle=True, seed=7)
        indices = list(sampler)
        assert sorted(indices) == list(range(10))

    def test_len(self):
        sampler = DistributedSampler(num_items=10, world_size=1)
        assert len(sampler) == 10

    def test_call_interface(self):
        sampler = DistributedSampler(num_items=10, world_size=1, shuffle=False)
        indices = sampler()
        assert sorted(indices) == list(range(10))

    def test_set_epoch_changes_order(self):
        sampler = DistributedSampler(num_items=10, world_size=1, shuffle=True, seed=0)
        sampler.set_epoch(0)
        order_0 = sampler()
        sampler.set_epoch(1)
        order_1 = sampler()
        # Different epochs → different permutations (overwhelmingly likely for N=10).
        assert order_0 != order_1


# ---------------------------------------------------------------------------
# DistributedSampler — sharding logic (world_size == 2, pure logic, no IPC)
# ---------------------------------------------------------------------------

class TestDistributedSamplerSharding:
    """Validate the rank-sharding semantics by constructing two samplers with
    explicit rank/world_size arguments.  No multi-processing is needed."""

    NUM_ITEMS = 10
    WORLD_SIZE = 2

    def _get_shards(self, shuffle: bool, seed: int = 0, epoch: int = 0):
        s0 = DistributedSampler(
            self.NUM_ITEMS, rank=0, world_size=self.WORLD_SIZE, shuffle=shuffle, seed=seed
        )
        s1 = DistributedSampler(
            self.NUM_ITEMS, rank=1, world_size=self.WORLD_SIZE, shuffle=shuffle, seed=seed
        )
        return s0(epoch), s1(epoch)

    def test_equal_shard_sizes(self):
        s0, s1 = self._get_shards(shuffle=False)
        assert len(s0) == len(s1)

    def test_union_covers_all_items_no_shuffle(self):
        s0, s1 = self._get_shards(shuffle=False)
        combined = sorted(set(s0) | set(s1))
        # After padding, combined must cover 0..9.
        assert combined == list(range(self.NUM_ITEMS))

    def test_disjoint_no_shuffle(self):
        s0, s1 = self._get_shards(shuffle=False)
        # Shards must be disjoint (no index appears on both ranks).
        assert len(set(s0) & set(s1)) == 0

    def test_union_covers_all_items_with_shuffle(self):
        s0, s1 = self._get_shards(shuffle=True, seed=42)
        combined = sorted(set(s0) | set(s1))
        assert combined == list(range(self.NUM_ITEMS))

    def test_disjoint_with_shuffle(self):
        s0, s1 = self._get_shards(shuffle=True, seed=42)
        assert len(set(s0) & set(s1)) == 0

    def test_total_size_divisible_by_world_size(self):
        # num_items=10, world_size=2 → no padding needed (10 % 2 == 0).
        sampler = DistributedSampler(10, rank=0, world_size=2, shuffle=False)
        assert sampler.total_size % self.WORLD_SIZE == 0

    def test_padding_odd_num_items(self):
        # 11 items, world_size=2 → padded to 12.
        s0 = DistributedSampler(11, rank=0, world_size=2, shuffle=False)
        s1 = DistributedSampler(11, rank=1, world_size=2, shuffle=False)
        assert s0.total_size == 12
        assert len(s0) == len(s1) == 6
        # Combined indices should cover 0..10 (one item appears twice due to padding).
        combined = set(s0()) | set(s1())
        assert combined == set(range(11))

    def test_interleave_order_no_shuffle(self):
        """rank::world_size means rank-0 gets positions 0,2,4,... and rank-1
        gets 1,3,5,... (before padding is applied)."""
        s0 = DistributedSampler(10, rank=0, world_size=2, shuffle=False)
        s1 = DistributedSampler(10, rank=1, world_size=2, shuffle=False)
        # No shuffle → indices are 0..9; interleave: rank-0={0,2,4,6,8}, rank-1={1,3,5,7,9}.
        assert sorted(s0()) == [0, 2, 4, 6, 8]
        assert sorted(s1()) == [1, 3, 5, 7, 9]

    def test_reproducible_shuffle_same_seed_epoch(self):
        s0a = DistributedSampler(10, rank=0, world_size=2, shuffle=True, seed=0)
        s0b = DistributedSampler(10, rank=0, world_size=2, shuffle=True, seed=0)
        assert s0a(epoch=3) == s0b(epoch=3)

    def test_different_seeds_give_different_shards(self):
        s_a = DistributedSampler(10, rank=0, world_size=2, shuffle=True, seed=0)
        s_b = DistributedSampler(10, rank=0, world_size=2, shuffle=True, seed=99)
        # Overwhelmingly likely to differ for N=10.
        assert s_a(epoch=0) != s_b(epoch=0)
