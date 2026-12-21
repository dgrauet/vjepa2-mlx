"""JEPA prediction loss for V-JEPA 2.1 training (MLX).

Ported from ``app/vjepa_2_1/train.py`` (the ``loss_fn`` closure,
lines 629-675 in the upstream reference).

Public API
----------
    jepa_loss(z_pred, h, masks=None, loss_exp=1.0) -> mx.array

Reduction (mirrors upstream ``loss_fn`` default / ``d_weights=None`` branch):
    1. For each prediction target pair ``(z_ij, h_ij)`` in the outer (predictor
       block) × inner (mask) loop, compute::

           term = mean(|z_ij - h_ij| ** loss_exp) / loss_exp

    2. Accumulate those terms into ``loss`` and increment a counter ``n``.
    3. Divide once by ``n`` at the end.

    The outer loop iterates over predictor outputs (``z_pred`` is a list of
    lists, indexed [block][mask]).  The inner loop iterates over the masks
    applied to each target block ``h``.  This is a mean-of-means reduction.

Optional upstream terms (deferred)
-----------------------------------
``cls_loss`` branch (lines 630-647)
    Requires a CLS token prepended to each target block (``h[:, 0]``), which is
    part of the full encoder context that is not yet available in the training
    loop port.  Omitted for now.

``d_weights`` / ``weight_distance_loss`` branch (lines 654-663)
    Requires ``compute_mask_distance`` output produced by the full
    ``predict_all`` forward pass.  Omitted for now; pass ``d_weights=None``
    (the default) to get the unweighted core term, which is what the upstream
    parity test exercises.

Both can be added later as keyword flags without changing the core signature.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import mlx.core as mx


def jepa_loss(
    z_pred: Sequence[Sequence[mx.array]] | Sequence[mx.array],
    h: Sequence[Sequence[mx.array]] | Sequence[mx.array],
    masks: None = None,
    loss_exp: float = 1.0,
) -> mx.array:
    """Compute the core JEPA prediction loss.

    Parameters
    ----------
    z_pred:
        Predicted embeddings.  Structure mirrors the upstream predictor output:
        a sequence (length = number of predictor blocks) where each element is
        itself a sequence of arrays of shape ``[B, K, D]`` (one per mask
        applied to that block).

        **Simple / flat case**: if ``z_pred`` is a flat sequence of ``[B, K, D]``
        arrays (single predictor block, one entry per mask), wrap it as a list
        of a single list: ``[[z0, z1, ...]]``.

    h:
        Target embeddings with the same list-of-lists shape as ``z_pred``.
        The upstream code calls ``apply_masks(hi, masks_to_apply, concat=False)``
        before passing to ``loss_fn``; callers must do that masking **before**
        calling this function, or pass pre-sliced tensors directly.

        When ``masks`` is ``None`` the arrays in ``h`` are used as-is (which
        matches the parity-test setup where targets are already indexed to the
        predicted patch set).

    masks:
        Reserved for future use (the ``apply_masks`` path).  Must be ``None``
        in the current port.  Passing a non-``None`` value raises
        ``NotImplementedError``.

    loss_exp:
        Exponent applied to the element-wise absolute error.  Upstream default
        is ``1.0`` (MAE).  ``2.0`` gives MSE-like scaling.  The result is
        always divided by ``loss_exp`` to keep the loss magnitude roughly
        constant across choices.

    Returns
    -------
    mx.array
        Scalar loss value, fully differentiable w.r.t. ``z_pred`` tensors.
    """
    if masks is not None:
        raise NotImplementedError(
            "In-function mask application is not yet implemented.  "
            "Apply masks to h before calling jepa_loss(), or pass masks=None."
        )

    # Handle the flat (single-block) convenience form: list[array] → list[list[array]]
    if len(z_pred) > 0 and not isinstance(z_pred[0], (list, tuple)):
        z_blocks = [cast("Sequence[mx.array]", z_pred)]
        h_blocks = [cast("Sequence[mx.array]", h)]
    else:
        z_blocks = cast("Sequence[Sequence[mx.array]]", z_pred)
        h_blocks = cast("Sequence[Sequence[mx.array]]", h)

    loss = mx.array(0.0)
    n = 0
    for zi, hi in zip(z_blocks, h_blocks, strict=False):
        for zij, hij in zip(zi, hi, strict=False):
            # Upstream: torch.mean(torch.abs(zij - hij) ** loss_exp) / loss_exp
            loss = loss + mx.mean(mx.abs(zij - hij) ** loss_exp) / loss_exp
            n += 1

    if n == 0:
        return loss

    loss = loss / n
    return loss
