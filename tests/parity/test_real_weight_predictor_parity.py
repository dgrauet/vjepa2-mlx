"""Real-weight predictor parity: converted MLX predictor vs upstream PyTorch predictor.

Loads the actual released V-JEPA 2.1 predictor weights from both the converted
MLX safetensors and the upstream .pt checkpoint, feeds IDENTICAL inputs, and
asserts numerical parity at 1e-3.

Gated: requires (a) the upstream PyTorch reference under ``.reference/``
(added to sys.path by conftest), (b) the 5 GB ``.pt`` checkpoint, and (c) the
converted MLX safetensors dir (predictor.safetensors). Skips cleanly when any
is absent.

Config: full released ViT-L 2.1 predictor config:
  num_patches = (64//2) * (384//16) * (384//16) = 32 * 24 * 24 = 18432
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

_CKPT = Path(
    os.environ.get(
        "VJEPA2_CKPT",
        Path.home() / "Work/.vjepa2-weights/vjepa2_1_vitl_dist_vitG_384.pt",
    )
)
_MLX_DIR = Path(
    os.environ.get(
        "VJEPA2_MLX_WEIGHTS_DIR",
        Path.home() / "Work/.vjepa2-weights/vjepa2-vit-l-rope-mlx",
    )
)

_THRESH = 1e-3

pytestmark = [
    pytest.mark.parity,
    pytest.mark.skipif(
        not (_CKPT.exists() and (_MLX_DIR / "predictor.safetensors").exists()),
        reason="real V-JEPA 2.1 predictor weights not present locally",
    ),
]

# Full released predictor config — must exactly match the checkpoint.
# n_output_distillation=1 → hierarchical_layers=[11] → single Linear predictor_embed.
# teacher_embed_dim=1664, n_output_distillation=1 → out_embed_dim=1664//1=1664.
_PRED_CFG = dict(
    img_size=(384, 384),
    patch_size=16,
    num_frames=64,
    tubelet_size=2,
    embed_dim=1024,
    predictor_embed_dim=384,
    teacher_embed_dim=1664,
    depth=12,
    num_heads=12,
    use_mask_tokens=True,
    num_mask_tokens=8,
    use_rope=True,
    interpolate_rope=True,
    img_temporal_dim_size=1,
    n_output_distillation=1,
    return_all_tokens=True,
)

# num_patches = (64//2) * (384//16) * (384//16) = 32 * 24 * 24 = 18432
_NUM_PATCHES = 18432

# Small context/target to keep the test fast.
_N_CTX = 8
_K = 6


@pytest.fixture(scope="module")
def raw_ckpt():
    return torch.load(str(_CKPT), map_location="cpu", weights_only=False)


@pytest.fixture(scope="module")
def mlx_predictor():
    from vjepa2_core_mlx.utils.weights import from_pretrained_predictor

    return from_pretrained_predictor(str(_MLX_DIR))


def _strip_pt_predictor_sd(raw_ckpt: dict) -> dict:
    """Extract and clean the predictor sub-dict from the Meta checkpoint.

    Keys have the form ``module.backbone.<real_key>``; we strip both prefixes
    iteratively (same logic as ``_unwrap_predictor_state_dict`` in weights.py,
    but operating on raw torch tensors, not mx.arrays).
    """
    pred_sd = raw_ckpt.get("predictor", raw_ckpt)
    if not isinstance(pred_sd, dict) or not pred_sd:
        raise RuntimeError("'predictor' sub-dict not found in checkpoint")
    # Iteratively strip known prefixes until none applies.
    _PREFIXES = ("module.", "backbone.")
    for _ in range(4):  # at most 4 passes covers all known nestings
        keys = list(pred_sd.keys())
        for pfx in _PREFIXES:
            if keys and all(k.startswith(pfx) for k in keys):
                pred_sd = {k[len(pfx) :]: v for k, v in pred_sd.items()}
                keys = list(pred_sd.keys())
    return pred_sd


@pytest.fixture(scope="module")
def pt_predictor(raw_ckpt):
    from app.vjepa_2_1.models import predictor as ptp  # ty: ignore[unresolved-import]

    pt = ptp.vit_predictor(**_PRED_CFG)

    cleaned = _strip_pt_predictor_sd(raw_ckpt)
    missing, unexpected = pt.load_state_dict(cleaned, strict=True)
    assert not missing, f"missing predictor keys: {missing[:5]}"
    assert not unexpected, f"unexpected predictor keys: {unexpected[:5]}"
    pt.train(False)
    return pt


@pytest.mark.parity
def test_real_weight_predictor_parity(mlx_predictor, pt_predictor):
    """MLX predictor with converted weights matches PyTorch at max_abs < 1e-3."""
    rng = np.random.RandomState(42)

    # Build masks: N_ctx distinct indices in [0, NUM_PATCHES), K disjoint from masks_x.
    all_indices = rng.choice(_NUM_PATCHES, _N_CTX + _K, replace=False)
    masks_x_np = all_indices[:_N_CTX].reshape(1, _N_CTX).astype("int32")
    masks_y_np = all_indices[_N_CTX:].reshape(1, _K).astype("int32")

    # Context tokens: (1, N_CTX, 1024)
    ctx_np = rng.randn(1, _N_CTX, 1024).astype("float32")

    # --- PyTorch forward ---
    with torch.no_grad():
        pt_pred, pt_ctx = pt_predictor(
            torch.from_numpy(ctx_np),
            [torch.from_numpy(masks_x_np)],
            [torch.from_numpy(masks_y_np)],
            mod="video",
        )
    pt_pred_np = pt_pred.detach().cpu().numpy()
    pt_ctx_np = pt_ctx.detach().cpu().numpy()

    # --- MLX forward ---
    mx_pred, mx_ctx = mlx_predictor(
        mx.array(ctx_np),
        [mx.array(masks_x_np)],
        [mx.array(masks_y_np)],
        mod="video",
    )
    mx_pred_np = np.array(mx_pred)
    mx_ctx_np = np.array(mx_ctx)

    # Shape checks
    assert pt_pred_np.shape == mx_pred_np.shape, f"x_pred shape mismatch: pt={pt_pred_np.shape} mlx={mx_pred_np.shape}"
    assert pt_ctx_np.shape == mx_ctx_np.shape, f"x_context shape mismatch: pt={pt_ctx_np.shape} mlx={mx_ctx_np.shape}"

    max_abs_pred = float(np.max(np.abs(pt_pred_np - mx_pred_np)))
    max_abs_ctx = float(np.max(np.abs(pt_ctx_np - mx_ctx_np)))

    print(
        f"\n  real-weight predictor parity:"
        f" x_pred max_abs={max_abs_pred:.3e},"
        f" x_context max_abs={max_abs_ctx:.3e}"
        f" (threshold={_THRESH:.0e})"
    )

    assert max_abs_pred < _THRESH, f"x_pred diverges: max_abs={max_abs_pred:.3e} >= {_THRESH:.0e}"
    assert max_abs_ctx < _THRESH, f"x_context diverges: max_abs={max_abs_ctx:.3e} >= {_THRESH:.0e}"


# Per-block relative bound on the predictor's pre-norm activations (see
# _helpers.assert_per_block_relative). Final predictor_norm masks absolute scale.
_PERBLOCK_REL_THRESH = 1e-3


@pytest.mark.parity
def test_predictor_per_block_parity(mlx_predictor, pt_predictor):
    """Every one of the 12 predictor_blocks matches PT individually (relative)."""
    from _helpers import (
        assert_per_block_relative,
        capture_mlx_block_outputs,
        capture_pt_block_outputs,
    )

    rng = np.random.RandomState(42)
    all_indices = rng.choice(_NUM_PATCHES, _N_CTX + _K, replace=False)
    masks_x_np = all_indices[:_N_CTX].reshape(1, _N_CTX).astype("int32")
    masks_y_np = all_indices[_N_CTX:].reshape(1, _K).astype("int32")
    ctx_np = rng.randn(1, _N_CTX, 1024).astype("float32")

    def run_pt():
        with torch.no_grad():
            pt_predictor(
                torch.from_numpy(ctx_np),
                [torch.from_numpy(masks_x_np)],
                [torch.from_numpy(masks_y_np)],
                mod="video",
            )

    def run_mx():
        mlx_predictor(
            mx.array(ctx_np),
            [mx.array(masks_x_np)],
            [mx.array(masks_y_np)],
            mod="video",
        )

    pt_caps = capture_pt_block_outputs(pt_predictor.predictor_blocks, run_pt)
    mx_caps = capture_mlx_block_outputs(mlx_predictor, "predictor_blocks", run_mx)

    assert_per_block_relative(pt_caps, mx_caps, _PERBLOCK_REL_THRESH, "2.1-predictor", expect_n=12)
