"""Phase 4c smoke tests: distributed wiring — single-process correctness.

Two tests:

1. ``test_group_none_vs_size1_identical_loss``
   Prove that the new ``group`` parameter in ``make_train_step`` does NOT
   change single-process results.  We run two independent training loops
   seeded identically:
     * Loop A: ``group=None``  (baseline, no distributed wiring at all).
     * Loop B: ``group`` from ``init_distributed()`` (returns size-1 group on
       a single process; all_reduce_grads is a no-op for size==1).
   Assert the full loss trajectory is IDENTICAL (bit-exact or float-equal to
   tolerance).

2. ``test_loader_sharding_disjoint``
   Check that ``make_dataloader(ds, batch_size, rank=0, world_size=2)`` and
   ``make_dataloader(ds, batch_size, rank=1, world_size=2)`` yield disjoint
   item indices whose union covers the whole dataset.  Pure index-logic test,
   no models required.

Run::

    cd /Users/dgrauet/Work/mlx/ports/vjepa2-mlx && \\
    PYTHONPATH=packages/vjepa2-core-mlx/src:.reference \\
        .venv/bin/python -m pytest tests/smoke/test_distributed_single_proc.py -q -s
"""

from __future__ import annotations

import math
from functools import partial

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx_nn = pytest.importorskip("mlx.nn")
mx_opt = pytest.importorskip("mlx.optimizers")

from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402

# ---------------------------------------------------------------------------
# Tiny geometry — mirrors test_overfit_one_batch.py / test_train_step_parity.py
# ---------------------------------------------------------------------------

_EMBED_DIM = 64
_DEPTH_ENC = 12
_N_HEADS_ENC = 2
_PATCH = 16
_NUM_FRAMES = 4
_TUBELET = 2
_IMG = (32, 32)
_BATCH = 1
_N_OUT_DIST = 1

_PRED_EMBED_DIM = 48
_PRED_DEPTH = 4
_PRED_HEADS = 2

_MASKS_ENC_NP = np.array([[0, 2, 4, 6, 7]], dtype="int32")
_MASKS_PRED_NP = np.array([[1, 3, 5]], dtype="int32")

_LR = 5e-3
_BETAS = (0.9, 0.999)
_EPS = 1e-8
_WD = 1e-4

_CLIP_SHAPE = (_BATCH, 3, _NUM_FRAMES, _IMG[0], _IMG[1])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _enc_kwargs():
    return dict(
        img_size=_IMG,
        patch_size=_PATCH,
        embed_dim=_EMBED_DIM,
        depth=_DEPTH_ENC,
        num_heads=_N_HEADS_ENC,
        num_frames=_NUM_FRAMES,
        tubelet_size=_TUBELET,
        use_rope=True,
        qkv_bias=True,
        n_output_distillation=_N_OUT_DIST,
        norm_layer=partial(mx_nn.LayerNorm, eps=1e-6),
        modality_embedding=False,
    )


def _pred_kwargs():
    return dict(
        img_size=_IMG,
        patch_size=_PATCH,
        embed_dim=_EMBED_DIM,
        predictor_embed_dim=_PRED_EMBED_DIM,
        depth=_PRED_DEPTH,
        num_heads=_PRED_HEADS,
        num_frames=_NUM_FRAMES,
        tubelet_size=_TUBELET,
        use_rope=True,
        use_mask_tokens=True,
        num_mask_tokens=2,
        qkv_bias=True,
        n_output_distillation=1,
        return_all_tokens=False,
        norm_layer=partial(mx_nn.LayerNorm, eps=1e-6),
        modality_embedding=False,
    )


def _build_models():
    from vjepa2_core_mlx.models.vision_transformer import VisionTransformer
    from vjepa2_core_mlx.models.predictor import VisionTransformerPredictor

    enc = VisionTransformer(**_enc_kwargs())
    pred = VisionTransformerPredictor(**_pred_kwargs())
    target = VisionTransformer(**_enc_kwargs())
    return enc, pred, target


def _copy_params(src, dst):
    """Copy all parameters from src module into dst module."""
    src_params = dict(tree_flatten(src.parameters()))
    copied = [(k, mx.array(np.array(v))) for k, v in src_params.items()]
    dst.update(tree_unflatten(copied))
    mx.eval(dst.parameters())


def _restore_params(module, params_np):
    """Restore module parameters from a dict of numpy arrays."""
    restored = [(k, mx.array(v)) for k, v in params_np.items()]
    module.update(tree_unflatten(restored))
    mx.eval(module.parameters())


def _snapshot(module):
    """Return {key: np.array} snapshot of module parameters."""
    return {k: np.array(v) for k, v in tree_flatten(module.parameters())}


def _fixed_inputs():
    rng = np.random.default_rng(42)
    clip_np = rng.standard_normal(_CLIP_SHAPE).astype("float32")
    clips = [mx.array(clip_np)]
    masks_enc = [mx.array(_MASKS_ENC_NP)]
    masks_pred = [mx.array(_MASKS_PRED_NP)]
    return clips, masks_enc, masks_pred


def _run_steps(enc, pred, target, n_steps, group=None):
    """Build optimizer + step fn and run n_steps. Returns list of loss floats."""
    from vjepa2_core_mlx.training.trainer import make_train_step

    opt = mx_opt.AdamW(
        learning_rate=_LR,
        betas=_BETAS,
        eps=_EPS,
        weight_decay=_WD,
        bias_correction=True,
    )
    step_fn = make_train_step(enc, pred, target, opt, loss_exp=1.0, group=group)
    clips, masks_enc, masks_pred = _fixed_inputs()

    losses = []
    for _ in range(n_steps):
        loss_val, _ = step_fn(clips, masks_enc, masks_pred)
        losses.append(loss_val)
    return losses


# ---------------------------------------------------------------------------
# Test 1: group=None vs size-1 group — loss trajectories must be identical
# ---------------------------------------------------------------------------

@pytest.mark.smoke
def test_group_none_vs_size1_identical_loss():
    """world_size=1 no-regression: group from init_distributed() must be a no-op.

    Both runs start from identical weights (same model state, same inputs,
    same optimizer hyper-params).  The loss trajectory must be numerically
    identical (within 1e-5 absolute tolerance to allow for any lazy-eval
    float ordering differences).
    """
    from vjepa2_core_mlx.training.distributed import init_distributed

    N_STEPS = 5

    # Build a single set of models and snapshot initial params
    enc0, pred0, target0 = _build_models()
    _copy_params(enc0, target0)  # target starts = encoder (fine-tune init)

    snap_enc = _snapshot(enc0)
    snap_pred = _snapshot(pred0)
    snap_target = _snapshot(target0)

    # Run A: group=None
    enc_a, pred_a, target_a = _build_models()
    _restore_params(enc_a, snap_enc)
    _restore_params(pred_a, snap_pred)
    _restore_params(target_a, snap_target)
    losses_a = _run_steps(enc_a, pred_a, target_a, N_STEPS, group=None)

    # Run B: group from init_distributed() — size 1 on a single process
    group, _, world_size = init_distributed()
    enc_b, pred_b, target_b = _build_models()
    _restore_params(enc_b, snap_enc)
    _restore_params(pred_b, snap_pred)
    _restore_params(target_b, snap_target)
    losses_b = _run_steps(enc_b, pred_b, target_b, N_STEPS, group=group)

    print(f"\n  init_distributed: world_size={world_size}")
    print(f"  losses (group=None):  {[f'{v:.6f}' for v in losses_a]}")
    print(f"  losses (group=size1): {[f'{v:.6f}' for v in losses_b]}")

    assert len(losses_a) == len(losses_b) == N_STEPS
    for step_i, (la, lb) in enumerate(zip(losses_a, losses_b)):
        assert math.isfinite(la), f"group=None loss[{step_i}] not finite: {la}"
        assert math.isfinite(lb), f"group=size1 loss[{step_i}] not finite: {lb}"
        assert abs(la - lb) < 1e-5, (
            f"Loss mismatch at step {step_i}: group=None={la:.8f}, "
            f"group=size1={lb:.8f}, diff={abs(la-lb):.2e}"
        )

    print("  PASS: loss trajectories identical — size-1 group is a strict no-op.")


# ---------------------------------------------------------------------------
# Test 2: loader sharding — disjoint, union = full dataset
# ---------------------------------------------------------------------------

@pytest.mark.smoke
def test_loader_sharding_disjoint():
    """make_dataloader with world_size=2 produces disjoint shards that cover all items.

    Uses a minimal in-memory dataset (list of ints, __getitem__ returns the
    int itself so we can track which indices were visited).  No models, no
    video frames — pure sharding-logic test.
    """
    from vjepa2_core_mlx.training.data.loader import make_dataloader

    N = 20       # dataset size
    BS = 1       # batch_size=1 so we see every individual index

    class _IntDataset:
        """Trivial dataset: item i = ([arr_with_value_i], i, [i])."""
        def __len__(self):
            return N
        def __getitem__(self, i):
            # DataLoader._collate_no_masks expects (clips_list, label, clip_indices)
            # where clips_list[0] is a (C,T,H,W) shaped array.
            arr = np.zeros((1, 1, 1, 1), dtype="float32") + float(i)
            return [arr], i, [i]

    ds = _IntDataset()

    def _collect_labels(rank, world_size):
        loader = make_dataloader(
            ds,
            batch_size=BS,
            collator=None,
            shuffle=False,    # deterministic order for this test
            drop_last=False,
            seed=0,
            rank=rank,
            world_size=world_size,
        )
        seen = []
        for _clips, labels in loader:
            seen.extend(labels)
        return seen

    labels_r0 = _collect_labels(rank=0, world_size=2)
    labels_r1 = _collect_labels(rank=1, world_size=2)

    print(f"\n  rank=0 items ({len(labels_r0)}): {sorted(labels_r0)}")
    print(f"  rank=1 items ({len(labels_r1)}): {sorted(labels_r1)}")

    # --- Disjoint ---
    set_r0 = set(labels_r0)
    set_r1 = set(labels_r1)
    overlap = set_r0 & set_r1
    assert len(overlap) == 0, (
        f"Shards overlap! Common items: {overlap}"
    )

    # --- Union covers 0..N-1 (DistributedSampler may pad with wrap-around,
    #     so the union might include duplicates for padding; the ORIGINAL indices
    #     0..N-1 must all appear at least once) ---
    union = set_r0 | set_r1
    all_items = set(range(N))
    missing = all_items - union
    assert len(missing) == 0, (
        f"Some dataset items were not seen by either rank: {missing}"
    )

    print(f"  Union covers all {N} items. No overlap. PASS.")

    # --- world_size=1 yields all items (no-regression) ---
    labels_single = _collect_labels(rank=0, world_size=1)
    assert set(labels_single) == all_items, (
        f"world_size=1 did not yield all items: "
        f"missing={all_items - set(labels_single)}"
    )
    print(f"  world_size=1: {len(labels_single)} items seen (all {N}). PASS.")
