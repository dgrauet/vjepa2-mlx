"""End-to-end smoke: preprocess → encoder → predictor (MLX-only, real weights).

Loads the converted MLX encoder and predictor weights, preprocesses a raw
uint8 frame, runs the full encoder forward, slices context tokens, and
feeds them into the predictor. Verifies output shapes and finiteness.

Gated on the converted MLX weights directory (encoder.safetensors +
predictor.safetensors). Skips cleanly when absent.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

_MLX_DIR = Path(
    os.environ.get(
        "VJEPA2_MLX_WEIGHTS_DIR",
        Path.home() / "Work/.vjepa2-weights/vjepa2-vit-l-rope-mlx",
    )
)

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(
        not (
            (_MLX_DIR / "encoder.safetensors").exists()
            and (_MLX_DIR / "predictor.safetensors").exists()
        ),
        reason="converted MLX weights not present locally",
    ),
]

# 1-frame @384px: encoder produces N = 24*24 = 576 tokens.
_N_ENCODER = 576  # (384//16)^2
# Predictor num_patches = (64//2)*24*24 = 18432; our masks must be < min(N_ENCODER, num_patches).
_N_CTX = 8   # context tokens fed to predictor
_K = 6       # target tokens for predictor to predict


@pytest.mark.smoke
def test_encoder_to_predictor_shapes_and_finite():
    """Full pipeline: raw frame → encoder → predictor → correct shapes + finite."""
    from vjepa2_core_mlx.preprocess import make_preprocessor

    # --- Load models ---
    # Load encoder from encoder.safetensors only (the directory also contains
    # predictor.safetensors; from_pretrained globs all safetensors which would
    # cause a strict-key mismatch on the encoder model).
    from vjepa2_core_mlx.models.vision_transformer import vit_large_rope
    from vjepa2_core_mlx.utils.weights import load_split_safetensors, from_pretrained_predictor

    enc_weights = load_split_safetensors([_MLX_DIR / "encoder.safetensors"])
    encoder = vit_large_rope(
        img_size=(384, 384),
        num_frames=64,
        tubelet_size=2,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        n_output_distillation=1,
    )
    encoder.load_weights(list(enc_weights.items()), strict=True)

    predictor = from_pretrained_predictor(str(_MLX_DIR))

    # --- Preprocess a synthetic raw uint8 frame ---
    # make_preprocessor expects (T, H, W, 3) uint8; we pass 1 frame.
    rng = np.random.RandomState(7)
    raw = rng.randint(0, 256, (1, 240, 320, 3), dtype=np.uint8)
    pre = make_preprocessor(crop_size=384)
    x = pre(raw)  # (1, 3, 1, 384, 384)
    assert x.shape == (1, 3, 1, 384, 384), f"Unexpected preprocessor output shape: {x.shape}"

    # --- Encoder forward ---
    enc_out = encoder(x)  # (1, N, 1024)
    N = enc_out.shape[1]
    assert N == _N_ENCODER, f"Expected {_N_ENCODER} encoder tokens, got {N}"
    assert enc_out.shape == (1, N, 1024), f"Unexpected encoder output shape: {enc_out.shape}"

    # --- Build masks over [0, N) ---
    # masks_x: first _N_CTX tokens; masks_y: next _K tokens (disjoint).
    assert _N_CTX + _K <= N, "masks exceed encoder token count"
    masks_x_np = np.arange(_N_CTX, dtype="int32").reshape(1, _N_CTX)
    masks_y_np = np.arange(_N_CTX, _N_CTX + _K, dtype="int32").reshape(1, _K)

    # Slice encoder output to context token positions → (1, _N_CTX, 1024)
    ctx = enc_out[:, :_N_CTX, :]  # simple slice: positions 0.._N_CTX-1

    masks_x = mx.array(masks_x_np)
    masks_y = mx.array(masks_y_np)

    # --- Predictor forward ---
    x_pred, x_context = predictor(ctx, [masks_x], [masks_y], mod="video")

    # --- Shape assertions ---
    # teacher_embed_dim=1664, n_output_distillation=1 → out_embed_dim=1664
    assert x_pred.shape == (1, _K, 1664), (
        f"x_pred shape mismatch: expected (1, {_K}, 1664), got {tuple(x_pred.shape)}"
    )
    assert x_context.shape == (1, _N_CTX, 1664), (
        f"x_context shape mismatch: expected (1, {_N_CTX}, 1664), got {tuple(x_context.shape)}"
    )

    # --- Finiteness check (no mx.eval — use float(mx.sum(...))) ---
    assert math.isfinite(float(mx.sum(x_pred))), "x_pred contains non-finite values"
    assert math.isfinite(float(mx.sum(x_context))), "x_context contains non-finite values"

    print(
        f"\n  e2e smoke OK:"
        f" encoder out {tuple(enc_out.shape)},"
        f" x_pred {tuple(x_pred.shape)},"
        f" x_context {tuple(x_context.shape)}"
    )
