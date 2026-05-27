"""Parity tests: MLX jepa_loss vs upstream PyTorch loss_fn.

Compares scalar loss and gradient w.r.t. z_pred between the MLX port and a
direct NumPy/PyTorch replication of the upstream ``loss_fn`` reduction (the
``d_weights=None``, ``cls_loss=False`` branch).

Markers
-------
``@pytest.mark.parity`` -- requires both torch and MLX.

Run
---
    PYTHONPATH=packages/vjepa2-core-mlx/src:.reference \
        python3 -m pytest tests/parity/test_jepa_loss_parity.py -q
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import numpy as np
import torch
import mlx.core as mx

from vjepa2_core_mlx.training.loss import jepa_loss


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_pair(shape, seed):
    """Return (z_np, h_np) seeded from numpy (cross-framework safe)."""
    rng = np.random.default_rng(seed)
    z_np = rng.standard_normal(shape).astype(np.float32)
    h_np = rng.standard_normal(shape).astype(np.float32)
    return z_np, h_np


def _pt_loss_core(z_pred_list_of_lists, h_list_of_lists, loss_exp):
    """Replicate the upstream loss_fn (d_weights=None, cls_loss=False) in torch.

    Structure mirrors the upstream double loop::

        for zi, hi in zip(z_pred, h):          # outer: predictor blocks
            for zij, hij in zip(zi, hi):        # inner: masks
                loss += mean(|zij - hij|^exp) / exp
                n += 1
        loss /= n
    """
    acc = torch.tensor(0.0)
    n = 0
    for zi, hi in zip(z_pred_list_of_lists, h_list_of_lists):
        for zij, hij in zip(zi, hi):
            acc = acc + torch.mean(torch.abs(zij - hij) ** loss_exp) / loss_exp
            n += 1
    acc = acc / n
    return acc


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

SHAPE = (2, 50, 384)  # (batch, num_tokens, embed_dim)


@pytest.mark.parity
@pytest.mark.parametrize("loss_exp", [1.0, 2.0])
def test_jepa_loss_scalar_parity(loss_exp):
    """MLX jepa_loss scalar must match PyTorch oracle within 1e-5."""
    # --- 2 predictor blocks, 3 masks each — exercises the full double-loop ---
    pairs = [_make_pair(SHAPE, seed=42 + i) for i in range(6)]

    # Build list-of-lists: 2 blocks x 3 masks
    z_pt_ll = [
        [torch.from_numpy(pairs[i * 3 + j][0]) for j in range(3)]
        for i in range(2)
    ]
    h_pt_ll = [
        [torch.from_numpy(pairs[i * 3 + j][1]) for j in range(3)]
        for i in range(2)
    ]

    z_mx_ll = [
        [mx.array(pairs[i * 3 + j][0]) for j in range(3)]
        for i in range(2)
    ]
    h_mx_ll = [
        [mx.array(pairs[i * 3 + j][1]) for j in range(3)]
        for i in range(2)
    ]

    # PyTorch reference
    pt_loss = _pt_loss_core(z_pt_ll, h_pt_ll, loss_exp).item()

    # MLX port
    mx_loss_arr = jepa_loss(z_mx_ll, h_mx_ll, loss_exp=loss_exp)
    mx.eval(mx_loss_arr)
    mx_loss = float(mx_loss_arr)

    max_abs = abs(pt_loss - mx_loss)
    assert max_abs < 1e-5, (
        f"loss_exp={loss_exp}: scalar parity FAIL  PT={pt_loss:.8f}  "
        f"MLX={mx_loss:.8f}  max_abs={max_abs:.2e}"
    )


@pytest.mark.parity
@pytest.mark.parametrize("loss_exp", [1.0, 2.0])
def test_jepa_loss_gradient_parity(loss_exp):
    """d(loss)/d(z_pred) — MLX mx.grad vs PyTorch autograd — max_abs < 1e-5."""
    z_np, h_np = _make_pair(SHAPE, seed=99)

    # --- PyTorch gradient ---
    z_pt = torch.from_numpy(z_np).requires_grad_(True)
    h_pt = torch.from_numpy(h_np)
    pt_acc = _pt_loss_core([[z_pt]], [[h_pt]], loss_exp)
    pt_acc.backward()
    grad_pt = z_pt.grad.numpy()

    # --- MLX gradient ---
    h_mx = mx.array(h_np)

    def _loss_fn(z):
        return jepa_loss([[z]], [[h_mx]], loss_exp=loss_exp)

    grad_fn = mx.grad(_loss_fn)
    z_mx = mx.array(z_np)
    grad_mx_arr = grad_fn(z_mx)
    mx.eval(grad_mx_arr)
    grad_mx = np.array(grad_mx_arr)

    max_abs = float(np.max(np.abs(grad_pt - grad_mx)))
    assert max_abs < 1e-5, (
        f"loss_exp={loss_exp}: gradient parity FAIL  max_abs={max_abs:.2e}"
    )
