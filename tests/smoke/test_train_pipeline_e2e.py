"""Phase 4b smoke test: end-to-end real-video JEPA training pipeline.

Decodes REAL mp4s through the full data pipeline
(VideoDataset → MaskCollator → DataLoader) and trains a tiny encoder/
predictor/target for 15 steps.  Asserts every loss is finite and the
loss trends downward over the run.

Geometry
--------
- 4 tiny mp4s, 24 frames @ 8 fps, 32×32 px (distinct per-video colors)
- frames_per_clip=8, frame_step=2  →  num_patches = (8//2)*(32//16)*(32//16) = 16
- crop_size=32, patch_size=16, tubelet_size=2
- batch_size=2, 2 mask-config blocks

Encoder / predictor: tiny config matching overfit_one_batch dims
(embed_dim=64, depth=12, 2 heads, img_size=32, num_frames=8, tubelet=2,
use_rope=True).

Run::

    cd <repo-root>
    PYTHONPATH=packages/vjepa2-core-mlx/src \\
        .venv/bin/python -m pytest tests/smoke/test_train_pipeline_e2e.py -q -s
"""

from __future__ import annotations

import csv
import math
from functools import partial
from typing import Any

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx_nn = pytest.importorskip("mlx.nn")
mx_opt = pytest.importorskip("mlx.optimizers")

# ---------------------------------------------------------------------------
# Geometry constants
# ---------------------------------------------------------------------------

_FRAMES_PER_CLIP = 8
_FRAME_STEP = 2
_CROP = 32
_PATCH = 16
_TUBELET = 2
_BATCH = 2
_NUM_STEPS = 15

# num_patches = (8//2) * (32//16) * (32//16) = 4 * 2 * 2 = 16
_NUM_PATCHES = (_FRAMES_PER_CLIP // _TUBELET) * (_CROP // _PATCH) * (_CROP // _PATCH)

# Tiny encoder/predictor config  (mirrors test_overfit_one_batch.py)
_EMBED_DIM = 64
_DEPTH_ENC = 12  # must be 12/24/40/48 for MLX ViT
_N_HEADS_ENC = 2

_PRED_EMBED_DIM = 48
_PRED_DEPTH = 4
_PRED_HEADS = 2

_LR = 5e-3
_BETAS = (0.9, 0.999)
_EPS = 1e-8
_WD = 1e-4
_MOMENTUM = 0.996

# ---------------------------------------------------------------------------
# Helpers — mp4 generation + CSV
# ---------------------------------------------------------------------------


def _make_test_video(path: str, color_seed: int) -> None:
    """Write a 24-frame, 32×32 mp4 with a distinct per-video color pattern."""
    import imageio.v3 as iio

    rng = np.random.default_rng(color_seed)
    base_r = int(rng.integers(50, 200))
    base_g = int(rng.integers(50, 200))
    base_b = int(rng.integers(50, 200))

    frames = []
    for t in range(24):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        frame[:, :, 0] = np.clip(base_r + t * 4, 0, 255)
        frame[:, :, 1] = np.clip(base_g + t * 2, 0, 255)
        frame[:, :, 2] = np.clip(base_b - t * 3, 0, 255)
        frames.append(frame)

    iio.imwrite(path, np.stack(frames), fps=8)


def _make_csv(csv_path: str, video_paths: list) -> None:
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f, delimiter=" ")
        for i, vp in enumerate(video_paths):
            writer.writerow([vp, i])


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def video_dir(tmp_path_factory):
    """Create 4 tiny mp4s + CSV in a temp directory."""
    d = tmp_path_factory.mktemp("e2e_videos")
    paths = []
    for i in range(4):
        p = str(d / f"video_{i}.mp4")
        _make_test_video(p, color_seed=i * 17 + 3)
        paths.append(p)

    csv_path = str(d / "train.csv")
    _make_csv(csv_path, paths)
    return {"paths": paths, "csv": csv_path}


# ---------------------------------------------------------------------------
# Model builders  (same pattern as test_overfit_one_batch.py)
# ---------------------------------------------------------------------------


def _build_models():
    from vjepa2_core_mlx.models.predictor import VisionTransformerPredictor
    from vjepa2_core_mlx.models.vision_transformer import VisionTransformer

    enc_kwargs: dict[str, Any] = dict(
        img_size=(_CROP, _CROP),
        patch_size=_PATCH,
        embed_dim=_EMBED_DIM,
        depth=_DEPTH_ENC,
        num_heads=_N_HEADS_ENC,
        num_frames=_FRAMES_PER_CLIP,
        tubelet_size=_TUBELET,
        use_rope=True,
        qkv_bias=True,
        n_output_distillation=1,
        norm_layer=partial(mx_nn.LayerNorm, eps=1e-6),
        modality_embedding=False,
    )
    pred_kwargs: dict[str, Any] = dict(
        img_size=(_CROP, _CROP),
        patch_size=_PATCH,
        embed_dim=_EMBED_DIM,
        predictor_embed_dim=_PRED_EMBED_DIM,
        depth=_PRED_DEPTH,
        num_heads=_PRED_HEADS,
        num_frames=_FRAMES_PER_CLIP,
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

    enc = VisionTransformer(**enc_kwargs)
    pred = VisionTransformerPredictor(**pred_kwargs)
    target = VisionTransformer(**enc_kwargs)
    return enc, pred, target


# ---------------------------------------------------------------------------
# Main test
# ---------------------------------------------------------------------------


@pytest.mark.smoke
def test_train_pipeline_e2e(video_dir):
    """Full real-video JEPA training pipeline runs and the loss trends down.

    Exercises:
    1. mp4 decode → VideoDataset (real video, not synthetic array)
    2. MaskCollator → 3D spatio-temporal mask sampling
    3. DataLoader → batched (clips, masks_enc, masks_pred)
    4. tiny encoder + predictor + target (matching clip geometry)
    5. make_train_step + ema_update for _NUM_STEPS iterations
    6. Asserts: all losses finite + loss trends downward
    """
    from vjepa2_core_mlx.training.data.loader import make_dataloader
    from vjepa2_core_mlx.training.data.transforms import make_train_transforms
    from vjepa2_core_mlx.training.data.video_dataset import VideoDataset
    from vjepa2_core_mlx.training.masks.multiseq_multiblock3d import MaskCollator
    from vjepa2_core_mlx.training.trainer import ema_update, make_train_step

    np.random.seed(0)

    # ------------------------------------------------------------------
    # Step 1 — Build the full data pipeline (REAL mp4 decode)
    # ------------------------------------------------------------------
    transform = make_train_transforms(crop_size=_CROP)
    ds = VideoDataset(
        data_paths=video_dir["csv"],
        frames_per_clip=_FRAMES_PER_CLIP,
        frame_step=_FRAME_STEP,
        transform=transform,
    )
    assert len(ds) == 4, f"Expected 4 videos in dataset, got {len(ds)}"
    print(f"\n  Dataset: {len(ds)} real mp4s decoded from {video_dir['csv']}")

    # One mask-config block (the predictor forward assumes len(masks_x)==1 and
    # len(masks_y)==1 — consistent with how the parity and overfit tests are set
    # up).  The num_mask_tokens=2 parameter on the predictor refers to 2 learned
    # mask *embeddings*, not 2 simultaneous mask blocks per step.
    #
    # spatial_scale lower-bound note: with crop_size=32 and patch_size=16, the
    # spatial grid is 2×2 = 4 patches.  spatial_scale * 4 must be >= 1 to avoid
    # an empty pred block.  0.15*4 = 0.6 → int=0 → empty → NaN loss.  Use 0.25
    # as the minimum to guarantee at least 1 patch in the prediction block.
    cfgs_mask = [
        {
            "spatial_scale": (0.25, 0.75),
            "temporal_scale": (1.0, 1.0),
            "aspect_ratio": (0.75, 1.5),
            "num_blocks": 1,
            "max_temporal_keep": 1.0,
        },
    ]
    collator = MaskCollator(
        cfgs_mask=cfgs_mask,
        dataset_fpcs=[_FRAMES_PER_CLIP],
        crop_size=(_CROP, _CROP),
        patch_size=(_PATCH, _PATCH),
        tubelet_size=_TUBELET,
    )
    loader = make_dataloader(
        ds,
        batch_size=_BATCH,
        collator=collator,
        shuffle=True,
        drop_last=True,
        seed=7,
    )

    # Verify one batch before building models
    batch = next(iter(loader))
    clips_check, masks_enc_check, masks_pred_check = batch
    assert clips_check.shape == (_BATCH, 3, _FRAMES_PER_CLIP, _CROP, _CROP), (
        f"Unexpected clip shape: {clips_check.shape}"
    )
    print(f"  Clip shape: {clips_check.shape}  (REAL mp4 decoded frames)")
    print(f"  num_patches = {_NUM_PATCHES}")
    for m in masks_enc_check:
        arr = np.array(m)
        assert (arr >= 0).all() and (arr < _NUM_PATCHES).all(), (
            f"masks_enc out of range [0,{_NUM_PATCHES}): min={arr.min()} max={arr.max()}"
        )
    for m in masks_pred_check:
        arr = np.array(m)
        assert (arr >= 0).all() and (arr < _NUM_PATCHES).all(), (
            f"masks_pred out of range [0,{_NUM_PATCHES}): min={arr.min()} max={arr.max()}"
        )
    print(f"  Mask indices in [0, {_NUM_PATCHES}) — OK")

    # ------------------------------------------------------------------
    # Step 2 — Build tiny encoder / predictor / target
    # ------------------------------------------------------------------
    enc, pred, target = _build_models()
    print(
        f"  Encoder: embed_dim={_EMBED_DIM} depth={_DEPTH_ENC} heads={_N_HEADS_ENC} "
        f"img=({_CROP},{_CROP}) frames={_FRAMES_PER_CLIP} tubelet={_TUBELET}"
    )

    opt = mx_opt.AdamW(
        learning_rate=_LR,
        betas=_BETAS,
        eps=_EPS,
        weight_decay=_WD,
        bias_correction=True,
    )
    step_fn = make_train_step(enc, pred, target, opt, loss_exp=1.0)

    # ------------------------------------------------------------------
    # Step 3 — Training loop over _NUM_STEPS steps
    # ------------------------------------------------------------------
    # Cycle loader to get enough batches (dataset has 2 batches per epoch
    # with batch_size=2, drop_last=True: 4 videos // 2 = 2 batches)
    loader_iter = iter(loader)

    def _next_batch():
        """Advance iterator, restarting epoch when exhausted."""
        nonlocal loader_iter
        try:
            return next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            return next(loader_iter)

    losses = []
    print(f"\n  Training for {_NUM_STEPS} steps:")
    for step_idx in range(_NUM_STEPS):
        clips, masks_enc, masks_pred = _next_batch()
        # Wrap clip in a list as expected by make_train_step
        loss_val, _ = step_fn([clips], masks_enc, masks_pred)
        ema_update(target, enc, _MOMENTUM)
        losses.append(float(loss_val))
        if step_idx % 5 == 0 or step_idx == _NUM_STEPS - 1:
            print(f"    step {step_idx:3d}  loss = {loss_val:.6f}")

    # Print full loss curve
    print(f"\n  Loss curve: {losses[0]:.4f} → {losses[-1]:.4f}")
    curve_str = "  [" + ", ".join(f"{loss_val:.4f}" for loss_val in losses) + "]"
    print(curve_str)

    # ------------------------------------------------------------------
    # Step 4 — Assertions
    # ------------------------------------------------------------------

    # 4a. Every loss must be finite
    for i, lv in enumerate(losses):
        assert math.isfinite(lv), f"Loss at step {i} is not finite: {lv}"
    print("\n  All losses finite — OK")

    # 4b. Loss must trend downward:
    #   mean of last 5 < mean of first 5
    first_mean = float(np.mean(losses[:5]))
    last_mean = float(np.mean(losses[-5:]))
    print(f"  mean(first 5) = {first_mean:.4f}  mean(last 5) = {last_mean:.4f}")
    assert last_mean < first_mean, (
        f"Loss did not trend down over {_NUM_STEPS} steps: mean(first 5)={first_mean:.4f}  mean(last 5)={last_mean:.4f}"
    )
    print("  Loss trends down — OK")
    print("\n  PASS: full real-video JEPA training pipeline runs on Apple Silicon.")
