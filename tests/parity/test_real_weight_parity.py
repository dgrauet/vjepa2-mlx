"""Real-weight functional parity: converted MLX vs upstream PyTorch ema_encoder.

Loads the ACTUAL released V-JEPA 2.1 ViT-L checkpoint and the MLX weights
converted from it, then verifies parity across the FULL forward surface of the
encoder at native 384px on both patch-embed paths:

  * Mode 1 - global features (default output)
  * Mode 2 - dense features (return_hierarchical=True)
  * Mode 3 - multi-layer extraction (out_layers=[...])
  * input variations: image (1 frame), video (4/8 frames), non-square

Uses the released config (n_output_distillation=1 -> only the final hierarchical
norm is trained; the dense output is (B, N, embed_dim), NOT a 4-level concat).

Gated: requires (a) the upstream PyTorch reference under ``.reference/`` (added
to sys.path by conftest), (b) the 5GB ``.pt`` checkpoint, and (c) the converted
MLX safetensors dir. Skips cleanly when any is absent (does not run in CI).
Override default local paths via VJEPA2_CKPT / VJEPA2_MLX_WEIGHTS_DIR.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

_CKPT = Path(os.environ.get("VJEPA2_CKPT", Path.home() / "Work/.vjepa2-weights/vjepa2_1_vitl_dist_vitG_384.pt"))
_MLX_DIR = Path(os.environ.get("VJEPA2_MLX_WEIGHTS_DIR", Path.home() / "Work/.vjepa2-weights/vjepa2-vit-l-rope-mlx"))

# Released ViT-L 2.1 encoder config (n_output_distillation=1 is the trained one).
_CFG = dict(
    img_size=(384, 384),
    num_frames=64,
    tubelet_size=2,
    patch_size=16,
    img_temporal_dim_size=1,
    interpolate_rope=True,
    use_sdpa=True,
    n_output_distillation=1,
)
_THRESH = 1e-3

pytestmark = [
    pytest.mark.parity,
    pytest.mark.skipif(
        not (_CKPT.exists() and (_MLX_DIR / "encoder.safetensors").exists()),
        reason="real V-JEPA 2.1 weights not present locally",
    ),
]


@pytest.fixture(scope="module")
def cleaned_state_dict():
    enc = torch.load(str(_CKPT), map_location="cpu", mmap=True, weights_only=False)["ema_encoder"]
    return {k.replace("module.", "").replace("backbone.", ""): v for k, v in enc.items()}


def _build_pt(cleaned, **extra):
    from app.vjepa_2_1.models import vision_transformer as ptvt  # ty: ignore[unresolved-import]

    p = ptvt.vit_large(use_rope=True, **{**_CFG, **extra})
    missing, unexpected = p.load_state_dict(cleaned, strict=False)
    assert not missing and not unexpected, f"missing={missing[:3]} unexpected={unexpected[:3]}"
    p.train(False)  # inference mode
    return p


def _build_mlx(**extra):
    from vjepa2_core_mlx.utils import weights as mlx_weights

    return mlx_weights.from_pretrained(str(_MLX_DIR), **extra)


def _diff(pt_out, mlx_out) -> float:
    """Max abs diff; handles single-tensor and list (out_layers) outputs."""
    if isinstance(pt_out, (list, tuple)):
        return max(float(np.abs(a.numpy() - np.array(b)).max()) for a, b in zip(pt_out, mlx_out, strict=False))
    return float(np.abs(pt_out.numpy() - np.array(mlx_out)).max())


def _run(pt_model, mlx_model, shape):
    x = np.random.RandomState(0).randn(*shape).astype("float32")
    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(x))
    return _diff(pt_out, mlx_model(mx.array(x)))


_SHAPES = [
    ("image-1f", (1, 3, 1, 384, 384)),  # patch_embed_img path
    ("video-4f", (1, 3, 4, 384, 384)),  # patch_embed (tubelet) path
    ("video-8f", (1, 3, 8, 384, 384)),
    ("nonsquare", (1, 3, 4, 256, 384)),  # interpolate_rope non-square
]


@pytest.fixture(scope="module")
def default_pair(cleaned_state_dict):
    return _build_mlx(), _build_pt(cleaned_state_dict)


@pytest.mark.parametrize("label,shape", _SHAPES, ids=[s[0] for s in _SHAPES])
def test_global_features(default_pair, label, shape):
    mlx_model, pt_model = default_pair
    d = _run(pt_model, mlx_model, shape)
    assert d < _THRESH, f"global[{label}] diverges: max_abs={d:.3e}"


@pytest.mark.parametrize("label,shape", _SHAPES, ids=[s[0] for s in _SHAPES])
def test_dense_features(default_pair, label, shape):
    mlx_model, pt_model = default_pair
    mlx_model.return_hierarchical = True
    pt_model.return_hierarchical = True
    try:
        d = _run(pt_model, mlx_model, shape)
    finally:
        mlx_model.return_hierarchical = False
        pt_model.return_hierarchical = False
    assert d < _THRESH, f"dense[{label}] diverges: max_abs={d:.3e}"


def test_multilayer_extraction(cleaned_state_dict):
    mlx_model = _build_mlx(out_layers=[5, 11, 17, 23])
    pt_model = _build_pt(cleaned_state_dict, out_layers=[5, 11, 17, 23])
    d = _run(pt_model, mlx_model, (1, 3, 4, 384, 384))
    assert d < _THRESH, f"out_layers extraction diverges: max_abs={d:.3e}"


# --------------------------------------------------------------------------- #
# Per-block parity: assert EVERY one of the 24 transformer blocks individually,
# not just the encoder's final output (shared helpers in _helpers.py). A
# regression then points at the exact block index instead of just "the encoder".
# Metric is RELATIVE — see assert_per_block_relative's docstring for why a fixed
# absolute bound is meaningless on pre-norm activations (~350 magnitude here).
# --------------------------------------------------------------------------- #

_PERBLOCK_REL_THRESH = 1e-3

_PERBLOCK_SHAPES = [
    ("image-1f", (1, 3, 1, 384, 384)),  # patch_embed_img path
    ("video-4f", (1, 3, 4, 384, 384)),  # patch_embed (tubelet) path
]


@pytest.mark.parametrize("label,shape", _PERBLOCK_SHAPES, ids=[s[0] for s in _PERBLOCK_SHAPES])
def test_per_block_parity(default_pair, label, shape):
    """Every transformer block's output matches PT within _PERBLOCK_REL_THRESH."""
    from _helpers import (
        assert_per_block_relative,
        capture_mlx_block_outputs,
        capture_pt_block_outputs,
    )

    mlx_model, pt_model = default_pair
    mlx_model.return_hierarchical = pt_model.return_hierarchical = False
    x_np = np.random.RandomState(0).randn(*shape).astype("float32")

    def run_pt():
        with torch.no_grad():
            pt_model(torch.from_numpy(x_np))

    pt_caps = capture_pt_block_outputs(pt_model.blocks, run_pt)
    mx_caps = capture_mlx_block_outputs(mlx_model, "blocks", lambda: mlx_model(mx.array(x_np)))

    assert_per_block_relative(pt_caps, mx_caps, _PERBLOCK_REL_THRESH, f"2.1-encoder {label}", expect_n=24)
