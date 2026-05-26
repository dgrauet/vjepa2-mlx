# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""MLX port of upstream src/utils/tensors.py — tensor utility functions."""

import mlx.core as mx


def repeat_interleave_batch(x, B, repeat):
    """Repeat each group of B rows *repeat* times, interleaved across N groups.

    Mirrors upstream ``src.utils.tensors.repeat_interleave_batch``.

    Given an array ``x`` of shape ``(N*B, ...)`` logically laid out as N groups
    of B rows, return a new array where each group is repeated ``repeat`` times::

        out = cat([ cat([ x[i*B:(i+1)*B] for _ in range(repeat)], axis=0)
                    for i in range(N) ], axis=0)

    Args:
        x: input array of shape ``(N*B, ...)``.
        B: batch size — number of rows per group.
        repeat: how many times to repeat each group.

    Returns:
        Array of shape ``(N*B*repeat, ...)``.
    """
    N = len(x) // B
    x = mx.concatenate(
        [mx.concatenate([x[i * B : (i + 1) * B] for _ in range(repeat)], axis=0) for i in range(N)],
        axis=0,
    )
    return x
