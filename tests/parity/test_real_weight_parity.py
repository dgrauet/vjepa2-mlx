"""Real-weight parity: converted MLX safetensors vs upstream PyTorch ema_encoder.

Unlike the random-weight parity tests, this loads the ACTUAL released V-JEPA 2.1
ViT-L checkpoint and the MLX weights converted from it, and compares encoder
outputs at the native 384px spatial resolution on both patch-embed paths.

Gated: requires (a) the upstream PyTorch reference under ``.reference/`` (added
to sys.path by conftest), (b) the 5GB ``.pt`` checkpoint, and (c) the converted
MLX safetensors dir. All three are large/local-only, so the test skips cleanly
when any is absent (it does not run in CI).

Override the default local paths with env vars:
    VJEPA2_CKPT             -> the Meta .pt checkpoint
    VJEPA2_MLX_WEIGHTS_DIR  -> the converted safetensors directory
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

_DEFAULT_CKPT = Path.home() / "Work/.vjepa2-weights/vjepa2_1_vitl_dist_vitG_384.pt"
_DEFAULT_MLX_DIR = Path.home() / "Work/.vjepa2-weights/vjepa2-vit-l-rope-mlx"

_CKPT = Path(os.environ.get("VJEPA2_CKPT", _DEFAULT_CKPT))
_MLX_DIR = Path(os.environ.get("VJEPA2_MLX_WEIGHTS_DIR", _DEFAULT_MLX_DIR))

# Released ViT-L 2.1 encoder config (use_rope set per side).
_CFG = dict(
    img_size=(384, 384),
    num_frames=64,
    tubelet_size=2,
    patch_size=16,
    img_temporal_dim_size=1,
    interpolate_rope=True,
    use_sdpa=True,
)


def _have_inputs() -> bool:
    return _CKPT.exists() and (_MLX_DIR / "encoder.safetensors").exists()


pytestmark = [
    pytest.mark.parity,
    pytest.mark.skipif(not _have_inputs(), reason="real V-JEPA 2.1 weights not present locally"),
]


@pytest.fixture(scope="module")
def models():
    """Build (mlx_model, pt_model) loaded from the real released weights."""
    from app.vjepa_2_1.models import vision_transformer as ptvt  # via .reference

    from vjepa2_core_mlx.utils import weights as mlx_weights

    mlx_model = mlx_weights.from_pretrained(str(_MLX_DIR))  # default config -> 302 keys

    enc = torch.load(str(_CKPT), map_location="cpu", mmap=True, weights_only=False)["ema_encoder"]
    clean = {k.replace("module.", "").replace("backbone.", ""): v for k, v in enc.items()}
    pt_model = ptvt.vit_large(use_rope=True, **_CFG)
    missing, unexpected = pt_model.load_state_dict(clean, strict=False)
    assert not missing and not unexpected, f"missing={missing[:3]} unexpected={unexpected[:3]}"
    pt_model.train(False)  # inference mode (equivalent to .eval())
    return mlx_model, pt_model


def _max_abs(mlx_model, pt_model, shape) -> float:
    x = np.random.RandomState(0).randn(*shape).astype("float32")
    with torch.no_grad():
        pt = pt_model(torch.from_numpy(x)).numpy()
    ml = np.array(mlx_model(mx.array(x)))
    assert pt.shape == ml.shape, f"shape PT{pt.shape} != MLX{ml.shape}"
    return float(np.max(np.abs(pt - ml)))


def test_video_path_parity_native_res(models):
    """Tubelet patch_embed path at native 384px, 8 frames (T'=4)."""
    mlx_model, pt_model = models
    d = _max_abs(mlx_model, pt_model, (1, 3, 8, 384, 384))
    assert d < 1e-3, f"video-path real-weight parity diverges: max_abs={d:.3e}"


def test_image_path_parity_native_res(models):
    """Single-frame patch_embed_img path at native 384px (T=1)."""
    mlx_model, pt_model = models
    d = _max_abs(mlx_model, pt_model, (1, 3, 1, 384, 384))
    assert d < 1e-3, f"image-path real-weight parity diverges: max_abs={d:.3e}"
