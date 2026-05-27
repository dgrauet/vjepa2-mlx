"""Real-weight end-to-end SSv2 parity: V-JEPA 2.0 encoder -> AttentiveClassifier.

Loads the ACTUAL released V-JEPA 2.0 ViT-L weights and the converted MLX
safetensors, feeds a single identical random clip to both PyTorch and MLX,
and asserts numerical parity across the full chain:

    encoder (24 x RoPE Block) -> AttentiveClassifier (depth=4) -> 174 logits

Isolation: if parity fails on the full chain, the test bisects at the
encoder/classifier boundary and reports which stage diverges, so debugging
starts in the right place.

Gated on weight files -- skips cleanly if absent (no CI impact).
Required files:
    ~/Work/.vjepa2-weights/vitl.pt                         V-JEPA 2.0 ViT-L
    ~/Work/.vjepa2-weights/ssv2-vitl.pt                   SSv2 probe
    ~/Work/.vjepa2-weights/vjepa2-vitl-ssv2-mlx/encoder.safetensors
    ~/Work/.vjepa2-weights/vjepa2-vitl-ssv2-mlx/ssv2_probe.safetensors

Run:
    PYTHONPATH=packages/vjepa2-core-mlx/src:.reference \\
        python3 -m pytest tests/parity/test_v2_ssv2_e2e_parity.py -q -s
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

# --------------------------------------------------------------------------- #
# Paths (override via env vars)
# --------------------------------------------------------------------------- #

_VITL_PT = Path(os.environ.get("VJEPA2_V2_ENCODER_CKPT", Path.home() / "Work/.vjepa2-weights/vitl.pt"))
_SSV2_PT = Path(os.environ.get("VJEPA2_SSV2_PROBE_CKPT", Path.home() / "Work/.vjepa2-weights/ssv2-vitl.pt"))
_MLX_DIR = Path(
    os.environ.get(
        "VJEPA2_SSV2_MLX_WEIGHTS_DIR",
        Path.home() / "Work/.vjepa2-weights/vjepa2-vitl-ssv2-mlx",
    )
)
_ENCODER_SF = _MLX_DIR / "encoder.safetensors"
_PROBE_SF = _MLX_DIR / "ssv2_probe.safetensors"

_WEIGHTS_PRESENT = _VITL_PT.exists() and _SSV2_PT.exists() and _ENCODER_SF.exists() and _PROBE_SF.exists()

pytestmark = [
    pytest.mark.parity,
    pytest.mark.skipif(
        not _WEIGHTS_PRESENT,
        reason=(
            "Real V-JEPA 2.0 SSv2 weights not present locally. "
            f"Checked: {_VITL_PT}, {_SSV2_PT}, {_ENCODER_SF}, {_PROBE_SF}"
        ),
    ),
]

# --------------------------------------------------------------------------- #
# SSv2 eval config
# --------------------------------------------------------------------------- #

_ENC_CFG = dict(
    use_rope=True,
    num_frames=16,
    tubelet_size=2,
    img_size=256,
)

_PROBE_CFG = dict(
    embed_dim=1024,
    num_heads=16,
    num_classes=174,
    depth=4,
    complete_block=True,
)

_THRESH = 1e-3

# --------------------------------------------------------------------------- #
# Fixtures -- module scope so the heavy models load once per test session.
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def pt_encoder():
    """PyTorch V-JEPA 2.0 ViT-L encoder loaded from vitl.pt[target_encoder]."""
    from src.models import vision_transformer as ptvt  # ty: ignore[unresolved-import]

    raw = torch.load(str(_VITL_PT), map_location="cpu", weights_only=False)
    # Strip module. / backbone. prefixes that appear in the checkpoint.
    raw_sd = raw["target_encoder"]
    cleaned: dict = {}
    for k, v in raw_sd.items():
        nk = k.replace("module.", "").replace("backbone.", "")
        cleaned[nk] = v

    model = ptvt.vit_large(**_ENC_CFG)
    missing, unexpected = model.load_state_dict(cleaned, strict=True)
    assert not missing, f"missing encoder keys: {missing[:5]}"
    assert not unexpected, f"unexpected encoder keys: {unexpected[:5]}"
    model.train(False)
    return model


@pytest.fixture(scope="module")
def pt_classifier():
    """PyTorch AttentiveClassifier loaded from ssv2-vitl.pt[classifiers][0]."""
    from src.models.attentive_pooler import AttentiveClassifier as PTClf  # ty: ignore[unresolved-import]

    raw = torch.load(str(_SSV2_PT), map_location="cpu", weights_only=False)
    raw_sd = raw["classifiers"][0]
    # Keys have module. prefix
    cleaned = {k.replace("module.", ""): v for k, v in raw_sd.items()}

    model = PTClf(**_PROBE_CFG)
    missing, unexpected = model.load_state_dict(cleaned, strict=True)
    assert not missing, f"missing probe keys: {missing[:5]}"
    assert not unexpected, f"unexpected probe keys: {unexpected[:5]}"
    model.train(False)
    return model


@pytest.fixture(scope="module")
def mlx_encoder():
    """MLX ViT-L encoder loaded from encoder.safetensors."""
    from mlx.utils import tree_unflatten

    from vjepa2_core_mlx.v2.models.vision_transformer import vit_large

    model = vit_large(**_ENC_CFG)
    # Load and strip the 'encoder.' prefix
    weights = mx.load(str(_ENCODER_SF))
    stripped = {k[len("encoder.") :]: v for k, v in weights.items() if k.startswith("encoder.")}
    model.update(tree_unflatten(list(stripped.items())))
    mx.synchronize()
    return model


@pytest.fixture(scope="module")
def mlx_classifier():
    """MLX AttentiveClassifier loaded from ssv2_probe.safetensors."""
    from mlx.utils import tree_unflatten

    from vjepa2_core_mlx.v2.models.attentive_pooler import AttentiveClassifier

    model = AttentiveClassifier(**_PROBE_CFG)
    # Load and strip the 'ssv2_probe.' prefix
    weights = mx.load(str(_PROBE_SF))
    stripped = {k[len("ssv2_probe.") :]: v for k, v in weights.items() if k.startswith("ssv2_probe.")}
    model.update(tree_unflatten(list(stripped.items())))
    mx.synchronize()
    return model


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _np_to_pt(arr: np.ndarray):
    return torch.from_numpy(arr)


def _pt_to_np(t) -> np.ndarray:
    return t.detach().cpu().float().numpy()


# --------------------------------------------------------------------------- #
# Main parity test
# --------------------------------------------------------------------------- #


def test_v2_ssv2_e2e_parity(pt_encoder, pt_classifier, mlx_encoder, mlx_classifier):
    """Full chain: encoder -> AttentiveClassifier -> (1, 174) logits.

    A single numpy clip (1, 3, 16, 256, 256) float32 is fed to both stacks.
    Asserts:
      * output shape is (1, 174)
      * max_abs between PT and MLX logits < 1e-3
      * argmax agrees
    On failure, bisects at the encoder/classifier boundary to identify which
    stage diverges. Reports max_abs and both argmax values regardless.
    """
    # Seed numpy so both sides receive byte-identical input.
    rng = np.random.RandomState(42)
    clip_np = rng.randn(1, 3, 16, 256, 256).astype("float32")

    # --- PyTorch forward ---
    with torch.no_grad():
        pt_enc_feats = pt_encoder(_np_to_pt(clip_np))  # (1, N, 1024)
        pt_logits = pt_classifier(pt_enc_feats)  # (1, 174)
    pt_logits_np = _pt_to_np(pt_logits)

    # --- MLX forward ---
    mx_enc_feats = mlx_encoder(mx.array(clip_np))  # (1, N, 1024)
    mx_logits = mlx_classifier(mx_enc_feats)  # (1, 174)
    mx.synchronize()
    mx_logits_np = np.array(mx_logits)

    # --- Diagnostics (printed with -s) ---
    max_abs = float(np.max(np.abs(pt_logits_np - mx_logits_np)))
    pt_argmax = int(np.argmax(pt_logits_np[0]))
    mx_argmax = int(np.argmax(mx_logits_np[0]))

    print(
        f"\n  [SSv2 e2e] logits max_abs={max_abs:.3e}  "
        f"PT argmax={pt_argmax}  MLX argmax={mx_argmax}  "
        f"argmax_match={pt_argmax == mx_argmax}  (threshold={_THRESH:.0e})"
    )

    # Shape checks
    assert pt_logits_np.shape == (1, 174), f"PT logits shape {pt_logits_np.shape} != (1, 174)"
    assert mx_logits_np.shape == (1, 174), f"MLX logits shape {mx_logits_np.shape} != (1, 174)"

    # Parity -- bisect on failure before raising
    if max_abs >= _THRESH or pt_argmax != mx_argmax:
        _isolate(
            pt_encoder,
            pt_classifier,
            mlx_encoder,
            mlx_classifier,
            clip_np,
        )

    assert max_abs < _THRESH, f"[SSv2 e2e] logits diverge: max_abs={max_abs:.3e} >= {_THRESH:.0e}"
    assert pt_argmax == mx_argmax, f"[SSv2 e2e] argmax mismatch: PT={pt_argmax}  MLX={mx_argmax}"


# --------------------------------------------------------------------------- #
# Per-block parity on the REAL 2.0 ViT-L encoder: assert each of the 24 blocks
# individually (relative metric), not just the encoder/classifier outputs. The
# 2.0 block returns a bare tensor (no (x, attn) tuple) -- the shared helpers
# handle both conventions. See _helpers.assert_per_block_relative for why the
# bound is relative (pre-norm activations; self.norm masks absolute scale).
# --------------------------------------------------------------------------- #

_PERBLOCK_REL_THRESH = 1e-3


def test_v2_encoder_per_block_parity(pt_encoder, mlx_encoder):
    """Every one of the 24 V-JEPA 2.0 ViT-L blocks matches PT individually."""
    from _helpers import (
        assert_per_block_relative,
        capture_mlx_block_outputs,
        capture_pt_block_outputs,
    )

    rng = np.random.RandomState(42)
    clip_np = rng.randn(1, 3, 16, 256, 256).astype("float32")

    def run_pt():
        with torch.no_grad():
            pt_encoder(_np_to_pt(clip_np))

    pt_caps = capture_pt_block_outputs(pt_encoder.blocks, run_pt)
    mx_caps = capture_mlx_block_outputs(mlx_encoder, "blocks", lambda: mlx_encoder(mx.array(clip_np)))

    assert_per_block_relative(pt_caps, mx_caps, _PERBLOCK_REL_THRESH, "2.0-encoder", expect_n=24)


# --------------------------------------------------------------------------- #
# Isolation helper -- only called when the main test fails.
# --------------------------------------------------------------------------- #


def _isolate(pt_encoder, pt_classifier, mlx_encoder, mlx_classifier, clip_np):
    """Bisect the full chain to identify encoder vs classifier divergence."""
    lines = [
        "",
        "=== SSv2 e2e divergence isolation ===",
    ]

    # --- Stage 1: encoder output ---
    with torch.no_grad():
        enc_feats_pt = pt_encoder(_np_to_pt(clip_np))
    enc_feats_mx = mlx_encoder(mx.array(clip_np))
    mx.synchronize()

    enc_np_pt = _pt_to_np(enc_feats_pt)
    enc_np_mx = np.array(enc_feats_mx)

    if enc_np_pt.shape != enc_np_mx.shape:
        lines.append(f"  encoder output  SHAPE MISMATCH pt={enc_np_pt.shape} mx={enc_np_mx.shape}")
    else:
        enc_max_abs = float(np.max(np.abs(enc_np_pt - enc_np_mx)))
        flag = "  <-- ENCODER DIVERGES" if enc_max_abs >= _THRESH else ""
        lines.append(f"  encoder output  max_abs={enc_max_abs:.3e}{flag}")

    # --- Stage 2: classifier on IDENTICAL (PT) encoder features ---
    # Feed PT encoder features to BOTH classifiers so classifier divergence
    # is measured in isolation from any encoder error.
    enc_shared_np = enc_np_pt  # authoritative PT features

    with torch.no_grad():
        pt_logits_shared = pt_classifier(_np_to_pt(enc_shared_np))
    mx_logits_shared = mlx_classifier(mx.array(enc_shared_np))
    mx.synchronize()

    logits_pt_np = _pt_to_np(pt_logits_shared)
    logits_mx_np = np.array(mx_logits_shared)

    if logits_pt_np.shape != logits_mx_np.shape:
        lines.append(f"  classifier      SHAPE MISMATCH pt={logits_pt_np.shape} mx={logits_mx_np.shape}")
    else:
        clf_max_abs = float(np.max(np.abs(logits_pt_np - logits_mx_np)))
        flag = "  <-- CLASSIFIER DIVERGES" if clf_max_abs >= _THRESH else ""
        lines.append(f"  classifier      max_abs={clf_max_abs:.3e}{flag}")

    print("\n".join(lines))
