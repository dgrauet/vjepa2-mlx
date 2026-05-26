"""Parity test for ``VisionTransformerPredictor`` MLX vs PyTorch.

Config: small grid (2x2 spatial, depth=2 temporal) with depth=4 blocks.
Masks are non-contiguous and interleaved (masks_x=[0,2,4,6,7],
masks_y=[1,3,5]) so the argsort reorder produces a non-trivial permutation,
exercising the RoPE-correctness path.

Grid dims: img_size=(32,32), patch_size=16 -> 2x2=4 spatial patches.
           num_frames=4, tubelet_size=2 -> 2 temporal steps.
           Total num_patches = 4 * 2 = 8.
masks_x covers 5 of 8 patches (positions 0,2,4,6,7).
masks_y covers 3 of 8 patches (positions 1,3,5).
Together they cover all 8 (0..7), interleaved.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

# depth=4 is the smallest value supported by the upstream hierarchical_layers
# if-else chain (depth==4 -> [0,1,2,3]). n_output_distillation=1 keeps only
# the last entry -> hierarchical_layers=[3], len=1 -> single Linear predictor_embed.
CFG = dict(
    img_size=(32, 32),
    patch_size=16,
    num_frames=4,
    tubelet_size=2,
    embed_dim=64,
    predictor_embed_dim=48,
    teacher_embed_dim=80,
    depth=4,
    num_heads=2,
    use_mask_tokens=True,
    num_mask_tokens=4,
    use_rope=True,
    interpolate_rope=True,
    img_temporal_dim_size=1,
    n_output_distillation=1,
    return_all_tokens=True,
)

# Grid: 2 temporal x 2x2 spatial = 8 total patches.
# masks_x and masks_y are disjoint and together cover all 8 positions.
_MASKS_X = np.array([[0, 2, 4, 6, 7]], dtype="int32")  # 5 context tokens
_MASKS_Y = np.array([[1, 3, 5]], dtype="int32")          # 3 target tokens


def _copy_pt_to_mlx(pt_model, mx_model) -> None:
    """Copy PyTorch state_dict into the MLX module.

    All weights are plain nn.Linear / nn.LayerNorm / bare params -- no convs,
    no transpose needed. Shapes are byte-identical between frameworks.
    mask_tokens.N in PyTorch's ParameterList maps directly to mask_tokens.N
    in MLX's list-of-arrays (tree_flatten produces the same key pattern).
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    sd = pt_model.state_dict()
    pt_keys = set(sd.keys())
    mx_keys = {k for k, _ in tree_flatten(mx_model.parameters())}
    assert pt_keys == mx_keys, (
        f"Key mismatch between PyTorch state_dict and MLX parameters.\n"
        f"  PT only: {sorted(pt_keys - mx_keys)}\n"
        f"  MLX only: {sorted(mx_keys - pt_keys)}"
    )

    mx_flat: list[tuple[str, mx.array]] = []
    for pt_key, pt_val in sd.items():
        arr = np.ascontiguousarray(pt_val.detach().cpu().float().numpy())
        mx_flat.append((pt_key, mx.array(arr)))

    mx_model.update(tree_unflatten(mx_flat))
    mx.eval(mx_model.parameters())


@pytest.mark.parity
def test_predictor_forward_parity() -> None:
    from app.vjepa_2_1.models import predictor as ptp  # via .reference

    from vjepa2_core_mlx.models.predictor import vit_predictor

    rng = np.random.RandomState(0)

    pt = ptp.vit_predictor(**CFG)
    pt.train(False)
    mx_model = vit_predictor(**CFG)

    _copy_pt_to_mlx(pt, mx_model)

    # x: (1, 5, 64) -- 5 context tokens, embed_dim=64
    ctx = rng.randn(1, 5, 64).astype("float32")

    with torch.no_grad():
        pt_pred, pt_ctx = pt(
            torch.from_numpy(ctx),
            [torch.from_numpy(_MASKS_X)],
            [torch.from_numpy(_MASKS_Y)],
            mod="video",
        )

    mx_pred, mx_ctx = mx_model(
        mx.array(ctx),
        [mx.array(_MASKS_X)],
        [mx.array(_MASKS_Y)],
        mod="video",
    )

    # Force materialization
    mx.eval(mx_pred, mx_ctx)

    # Shape checks
    assert tuple(pt_pred.shape) == tuple(mx_pred.shape), (
        f"x_pred shape mismatch: pt={tuple(pt_pred.shape)} mx={tuple(mx_pred.shape)}"
    )
    assert tuple(pt_ctx.shape) == tuple(mx_ctx.shape), (
        f"x_context shape mismatch: pt={tuple(pt_ctx.shape)} mx={tuple(mx_ctx.shape)}"
    )

    # Numerical parity
    pt_pred_np = pt_pred.detach().cpu().numpy()
    pt_ctx_np = pt_ctx.detach().cpu().numpy()
    mx_pred_np = np.array(mx_pred)
    mx_ctx_np = np.array(mx_ctx)

    max_abs_pred = float(np.max(np.abs(pt_pred_np - mx_pred_np)))
    max_abs_ctx = float(np.max(np.abs(pt_ctx_np - mx_ctx_np)))

    assert max_abs_pred < 1e-4, (
        f"x_pred diverges: max_abs={max_abs_pred:.3e} (threshold=1e-4)"
    )
    assert max_abs_ctx < 1e-4, (
        f"x_context diverges: max_abs={max_abs_ctx:.3e} (threshold=1e-4)"
    )

    print(f"  B=1 parity: x_pred max_abs={max_abs_pred:.3e}, x_context max_abs={max_abs_ctx:.3e}")


# B=2: per-row-distinct non-contiguous masks that exercise batch-tiling / per-row argsort.
# masks_x rows differ between the two batch items so the argsort path is non-trivial.
_MASKS_X_B2 = np.array([[0, 2, 4, 6, 7], [1, 2, 3, 5, 7]], dtype="int64")  # 5 context tokens per row
_MASKS_Y_B2 = np.array([[1, 3, 5], [0, 4, 6]], dtype="int64")               # 3 target tokens per row


@pytest.mark.parity
def test_predictor_forward_parity_b2() -> None:
    """B=2 batch: per-row-distinct masks exercise batch-tiling and per-row argsort."""
    from app.vjepa_2_1.models import predictor as ptp  # via .reference

    from vjepa2_core_mlx.models.predictor import vit_predictor

    rng = np.random.RandomState(1)

    pt = ptp.vit_predictor(**CFG)
    pt.train(False)
    mx_model = vit_predictor(**CFG)

    _copy_pt_to_mlx(pt, mx_model)

    # x: (2, 5, 64) -- batch=2, 5 context tokens per item, embed_dim=64
    ctx = rng.randn(2, 5, 64).astype("float32")

    with torch.no_grad():
        pt_pred, pt_ctx = pt(
            torch.from_numpy(ctx),
            [torch.from_numpy(_MASKS_X_B2)],
            [torch.from_numpy(_MASKS_Y_B2)],
            mod="video",
        )

    mx_pred, mx_ctx = mx_model(
        mx.array(ctx),
        [mx.array(_MASKS_X_B2)],
        [mx.array(_MASKS_Y_B2)],
        mod="video",
    )

    # Force materialization
    mx.eval(mx_pred, mx_ctx)

    # Shape checks
    assert tuple(pt_pred.shape) == tuple(mx_pred.shape), (
        f"x_pred shape mismatch: pt={tuple(pt_pred.shape)} mx={tuple(mx_pred.shape)}"
    )
    assert tuple(pt_ctx.shape) == tuple(mx_ctx.shape), (
        f"x_context shape mismatch: pt={tuple(pt_ctx.shape)} mx={tuple(mx_ctx.shape)}"
    )

    # Numerical parity
    pt_pred_np = pt_pred.detach().cpu().numpy()
    pt_ctx_np = pt_ctx.detach().cpu().numpy()
    mx_pred_np = np.array(mx_pred)
    mx_ctx_np = np.array(mx_ctx)

    max_abs_pred = float(np.max(np.abs(pt_pred_np - mx_pred_np)))
    max_abs_ctx = float(np.max(np.abs(pt_ctx_np - mx_ctx_np)))

    print(f"  B=2 parity: x_pred max_abs={max_abs_pred:.3e}, x_context max_abs={max_abs_ctx:.3e}")

    assert max_abs_pred < 1e-4, (
        f"x_pred diverges (B=2): max_abs={max_abs_pred:.3e} (threshold=1e-4)"
    )
    assert max_abs_ctx < 1e-4, (
        f"x_context diverges (B=2): max_abs={max_abs_ctx:.3e} (threshold=1e-4)"
    )
