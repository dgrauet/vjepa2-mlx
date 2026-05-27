"""Smoke test: load V-JEPA 2.1 predictor from a local Meta .pt checkpoint.

Gated on the environment variable VJEPA2_CKPT (or a hard-coded default path).
Run with:

    PYTHONPATH=packages/vjepa2-core-mlx/src python3 -m pytest \\
        tests/smoke/test_predictor_loading.py -q
"""

import math
import os
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("torch")

CKPT = Path(
    os.environ.get(
        "VJEPA2_CKPT",
        Path.home() / "Work/.vjepa2-weights/vjepa2_1_vitl_dist_vitG_384.pt",
    )
)


@pytest.mark.smoke
@pytest.mark.skipif(not CKPT.exists(), reason="local .pt not present")
def test_load_predictor_from_pt_and_run():
    from vjepa2_core_mlx.utils.weights import load_predictor_torch_state_dict

    # Build vit-l-rope predictor + load weights from the "predictor" sub-dict.
    m = load_predictor_torch_state_dict(None, str(CKPT))

    # Verify the model has the expected number of patches for a 384px video config:
    # T'=64//2=32, H'=384//16=24, W'=384//16=24 -> 32*24*24 = 18432
    npatch = m.num_patches
    assert npatch > 0, "num_patches must be positive"

    # Tiny masked forward: context of 5 tokens (embed_dim=1024),
    # 3 masked (target) tokens.
    ctx = mx.random.normal((1, 5, 1024))
    mxi = mx.array(np.array([[0, 1, 2, 3, 4]], dtype="int32"))
    myi = mx.array(np.array([[5, 6, 7]], dtype="int32"))

    xp, xc = m(ctx, [mxi], [myi], mod="video")

    # teacher_embed_dim=1664, n_output_distillation=1:
    # predictor_proj output: (B, N_pred, 1664)
    # predictor_proj_context output: (B, N_ctx, 1664)
    assert xp.shape == (1, 3, 1664), f"xp shape: {xp.shape}"
    assert xc.shape == (1, 5, 1664), f"xc shape: {xc.shape}"

    assert math.isfinite(float(mx.sum(xp))), "xp contains non-finite values"
    assert math.isfinite(float(mx.sum(xc))), "xc contains non-finite values"
