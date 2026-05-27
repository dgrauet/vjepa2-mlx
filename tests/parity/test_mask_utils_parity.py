# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Parity tests: upstream PyTorch apply_masks + repeat_interleave_batch vs MLX ports."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")


@pytest.mark.parity
def test_apply_masks_parity():
    from src.masks.utils import apply_masks as pt_apply  # ty: ignore[unresolved-import]  # via .reference

    from vjepa2_core_mlx.masks.utils import apply_masks as mx_apply

    rng = np.random.RandomState(0)
    x = rng.randn(2, 20, 8).astype("float32")
    masks_np = [
        np.stack([rng.choice(20, 6, replace=False), rng.choice(20, 6, replace=False)]).astype("int64") for _ in range(2)
    ]  # 2 masks, (B=2, K=6)

    pt = pt_apply(torch.from_numpy(x), [torch.from_numpy(m) for m in masks_np]).numpy()
    mxo = np.array(mx_apply(mx.array(x), [mx.array(m.astype("int32")) for m in masks_np]))

    assert pt.shape == mxo.shape, (pt.shape, mxo.shape)
    assert np.max(np.abs(pt - mxo)) < 1e-6


@pytest.mark.parity
def test_repeat_interleave_batch_parity():
    from src.utils.tensors import repeat_interleave_batch as pt_rib  # ty: ignore[unresolved-import]

    from vjepa2_core_mlx.utils.tensors import repeat_interleave_batch as mx_rib

    rng = np.random.RandomState(1)
    x = rng.randn(6, 4).astype("float32")

    pt = pt_rib(torch.from_numpy(x), B=2, repeat=3).numpy()
    mxo = np.array(mx_rib(mx.array(x), B=2, repeat=3))

    assert pt.shape == mxo.shape and np.max(np.abs(pt - mxo)) < 1e-6
