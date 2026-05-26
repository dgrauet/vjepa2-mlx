# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""MLX port of upstream src/masks/utils.py — index-gather utilities for masked tokens."""

import mlx.core as mx


def apply_masks(x, masks, concat=True):
    """Gather masked patches from a token tensor.

    Mirrors upstream ``src.masks.utils.apply_masks``.

    Args:
        x: ``(B, N, D)`` — batch of token sequences.
        masks: list of int-index arrays, each ``(B, K)`` — indices of K patches
            to keep per batch item.  Dtype must be int32.
        concat: if True (default) concatenate per-mask results along dim 0 and
            return one ``(B*len(masks), K, D)`` array.  If False return a list.

    Returns:
        Concatenated gather result ``(B*len(masks), K, D)`` when concat=True,
        otherwise a list of ``(B, K, D)`` arrays.
    """
    D = x.shape[-1]
    all_x = []
    for m in masks:
        # m: (B, K) int32 → expand to (B, K, D) for take_along_axis
        idx = mx.broadcast_to(m[..., None], (m.shape[0], m.shape[1], D))
        all_x.append(mx.take_along_axis(x, idx, axis=1))

    if not concat:
        return all_x

    return mx.concatenate(all_x, axis=0)
