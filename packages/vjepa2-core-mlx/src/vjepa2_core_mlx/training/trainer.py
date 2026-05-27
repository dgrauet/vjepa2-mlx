"""V-JEPA 2.1 single-device training step + EMA for Apple MLX.

Ported from ``app/vjepa_2_1/train.py`` (``train_step`` closure, lines 587-754).

Public API
----------
    ema_update(target_model, online_model, m)
        Momentum update: theta_target = m * theta_target + (1-m) * theta_online.

    make_train_step(encoder, predictor, target_encoder, optimizer, *, loss_exp=1.0)
        Returns a callable ``step(clips, masks_enc, masks_pred) -> (loss, aux)``
        that mirrors the upstream train_step for the core case:
          * levels_predictor = 1  (single-level targets -> plain layer_norm)
          * normalize_predictor = False
          * predict_all = False   (no z_context loss, no distance weights)
          * cls_loss = False

Upstream reference sections
----------------------------
  forward_target  ~ lines 591-611
  forward_context ~ lines 613-627
  loss_fn         ~ lines 629-675  (d_weights=None, cls_loss=False branch)
  backward + step ~ lines 723-734
  EMA update      ~ lines 736-747

Optimizer WD-split note
-----------------------
Upstream ``init_opt`` (utils.py ~300) splits encoder+predictor params into two
groups: params where ``"bias" not in name and len(p.shape) != 1`` receive the
scheduled weight_decay; biases and 1-D norm params get ``weight_decay=0``.

MLX's ``mlx.optimizers.AdamW`` applies a single ``weight_decay`` to the entire
parameter tree.  A per-param split requires either a custom ``apply_gradients``
or a two-optimizer approach.  The simplification made here: we apply the
scheduled WD to ALL params.  This matches upstream for the overwhelming majority
of parameters (the WD-excluded set is small: biases + layer-norm scales/biases)
and does not affect the forward-pass correctness that the parity test exercises.
For a production port, implement a masked weight_decay using a custom optimizer
subclass or update ``optimizer.weight_decay`` per-group in a custom loop.

Bias correction note
--------------------
MLX ``AdamW`` defaults to ``bias_correction=False`` (unlike PyTorch which always
applies bias correction).  To match PyTorch's AdamW update, construct the
optimizer with ``bias_correction=True``::

    optimizer = mlx.optimizers.AdamW(lr, betas, eps, wd, bias_correction=True)
"""

from __future__ import annotations

from typing import Callable

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten


# ---------------------------------------------------------------------------
# EMA update
# ---------------------------------------------------------------------------


def ema_update(
    target_model: nn.Module,
    online_model: nn.Module,
    m: float,
) -> None:
    """Momentum update of target_model from online_model.

    Mirrors upstream lines 738-747::

        theta_target <- m * theta_target + (1-m) * theta_online

    Operates over the flattened parameter trees via ``mlx.utils.tree_flatten`` /
    ``tree_unflatten``.  No gradients are involved.

    Args:
        target_model: EMA (target) encoder -- updated in-place.
        online_model: online encoder whose weights drive the update.
        m: momentum coefficient in [0, 1).  Typical values: 0.996 -> 0.9999.
    """
    target_params = dict(tree_flatten(target_model.parameters()))
    online_params = dict(tree_flatten(online_model.parameters()))

    updated = []
    for key, t_val in target_params.items():
        o_val = online_params[key]
        updated.append((key, m * t_val + (1.0 - m) * o_val))

    target_model.update(tree_unflatten(updated))
    mx.eval(target_model.parameters())


# ---------------------------------------------------------------------------
# Container module for joint encoder+predictor grad
# ---------------------------------------------------------------------------


class _EncoderPredictorContainer(nn.Module):
    """Thin wrapper holding encoder + predictor so value_and_grad covers both."""

    def __init__(self, encoder: nn.Module, predictor: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor


# ---------------------------------------------------------------------------
# Train step factory
# ---------------------------------------------------------------------------


def make_train_step(
    encoder: nn.Module,
    predictor: nn.Module,
    target_encoder: nn.Module,
    optimizer: optim.AdamW,
    *,
    loss_exp: float = 1.0,
    group=None,
) -> Callable:
    """Return a callable that runs ONE JEPA training step.

    Args:
        encoder: online context encoder (MLX VisionTransformer, training=True).
        predictor: predictor module (MLX VisionTransformerPredictor).
        target_encoder: EMA target encoder -- NOT in the grad graph.
        optimizer: ``mlx.optimizers.AdamW`` instance.
        loss_exp: MAE exponent passed to ``jepa_loss`` (default 1.0 = MAE).
        group: optional ``mx.distributed`` group from ``init_distributed()``.
            When ``None`` or ``group.size() == 1`` the step is a strict no-op
            (identical to the single-device path — no communication, no copy).
            When ``group.size() > 1``, gradients are averaged across all ranks
            via ``all_reduce_grads`` before the optimizer update.

    Returns:
        ``step(clips, masks_enc, masks_pred) -> (loss_scalar, aux_dict)``

        ``clips``: list of one video array ``(B, C, T, H, W)`` -- mirrors the
        upstream where ``clips`` is a list of one tensor.

        ``masks_enc``: list of ``(B, K_enc)`` int32 arrays -- context patch indices.

        ``masks_pred``: list of ``(B, K_pred)`` int32 arrays -- target patch indices.

        ``aux_dict`` currently contains ``{"loss": float}``; extend as needed.
    """
    from vjepa2_core_mlx.masks.utils import apply_masks
    from vjepa2_core_mlx.training.loss import jepa_loss
    from vjepa2_core_mlx.training.distributed import all_reduce_grads

    container = _EncoderPredictorContainer(encoder, predictor)

    # ------------------------------------------------------------------
    # forward_target  (upstream lines 591-611, levels_predictor==1 branch)
    # ------------------------------------------------------------------
    def _forward_target(clips):
        """Run target encoder; apply layer_norm (levels_predictor==1 path)."""
        # Upstream: h = target_encoder(c, training=True)
        # Then for levels_predictor==1: F.layer_norm(hi, (hi.size(-1),))
        h_list = []
        for c in clips:
            hi = target_encoder(c, training=True)  # (B, N, D)
            # levels_predictor==1: layer_norm over the last dim, eps matches upstream
            # F.layer_norm(hi, (hi.size(-1),)) uses PyTorch default eps=1e-5
            hi_norm = mx.fast.layer_norm(hi, None, None, 1e-5)
            h_list.append(hi_norm)
        return h_list

    # ------------------------------------------------------------------
    # Differentiable forward: encoder + predictor only (target excluded)
    # ------------------------------------------------------------------
    def _forward_and_loss(container_params, clips, masks_enc, masks_pred, h_list):
        """Differentiable forward through encoder+predictor.

        Called via ``nn.value_and_grad``; container_params is threaded through
        the parameter mechanism.  ``h_list`` is pre-computed stop-grad target.
        """
        # forward_context (upstream lines 613-627, normalize_predictor=False)
        # z = encoder(clips, masks_enc, training=True)
        assert len(clips) == 1, "single-clip training step assumed"
        c = clips[0]
        z = container.encoder(c, masks=masks_enc, training=True)
        # (B * len(masks_enc), K_enc, D_hier)

        # predictor(z, masks_enc, masks_pred) -> (z_pred, z_context)
        # return_all_tokens=False -> z_context is None
        z_pred_raw, _ = container.predictor(z, masks_enc, masks_pred, mod="video")
        # z_pred_raw: (B * len(masks_pred), K_pred, D_out)

        # Upstream loss_fn (d_weights=None, cls_loss=False, lines 648-674):
        #   h = [apply_masks(hi, mi, concat=False) for hi, mi in zip(h, masks_pred)]
        #   for zi, hi in zip(z, h):
        #       for zij, hij in zip(zi, hi):
        #           loss += mean(|zij - hij| ** loss_exp) / loss_exp
        #           n += 1
        #   loss /= n
        #
        # Here z = [z_pred_raw] (single predictor block), h = h_list (one entry per clip)
        B = clips[0].shape[0]
        n_masks = len(masks_pred)
        # Split z_pred_raw into per-mask slices: each (B, K_pred, D_out)
        z_split = [z_pred_raw[i * B : (i + 1) * B] for i in range(n_masks)]

        # Build parallel lists for jepa_loss: one (z_block, h_block) per clip.
        # apply_masks(hi, masks_pred, concat=False) -> list[array] of length n_masks
        z_blocks = [z_split for _ in h_list]
        h_blocks = [apply_masks(hi, masks_pred, concat=False) for hi in h_list]

        return jepa_loss(z_blocks, h_blocks, loss_exp=loss_exp)

    # Build the value_and_grad function over container parameters
    _value_and_grad = nn.value_and_grad(container, _forward_and_loss)

    # ------------------------------------------------------------------
    # The public step function
    # ------------------------------------------------------------------
    def step(clips, masks_enc, masks_pred):
        """Run one JEPA training step.

        Args:
            clips: list of one video array ``(B, C, T, H, W)``.
            masks_enc: list of ``(B, K_enc)`` int32 arrays.
            masks_pred: list of ``(B, K_pred)`` int32 arrays.

        Returns:
            (loss_scalar: float, aux: dict)
        """
        # Step 1a. forward_target -- target_encoder is NOT in container so its
        # outputs are automatically outside the grad graph (stop-gradient by exclusion).
        h_list = _forward_target(clips)
        mx.eval(h_list)  # materialize before grad call

        # Step 1b. forward_context + loss with grad
        params = container.parameters()
        loss_val, grads = _value_and_grad(
            params, clips, masks_enc, masks_pred, h_list
        )

        # Step 1c. Distributed gradient sync: average grads across ranks.
        # When group is None or world_size == 1 this is a strict no-op
        # (all_reduce_grads returns grads unchanged — no copy, no communication).
        if group is not None and group.size() > 1:
            grads = all_reduce_grads(grads, group)

        # Step 2. Optimizer step (upstream lines 723-733)
        optimizer.update(container, grads)
        mx.eval(container.parameters(), optimizer.state, loss_val)

        # Step 3. EMA update of target_encoder from online encoder
        # (upstream lines 736-747 -- called by the caller with the momentum value)
        # NOTE: EMA momentum is NOT applied here -- the caller must call ema_update()
        # with the desired momentum coefficient after each step(), matching upstream
        # where momentum is retrieved from the iterator before calling train_step.

        return float(loss_val), {"loss": float(loss_val)}

    return step
