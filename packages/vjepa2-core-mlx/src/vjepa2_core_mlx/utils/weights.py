# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""Runtime weight loading for the V-JEPA 2.1 MLX encoder.

Two entry points:

* :func:`from_pretrained` — the standard ``-mlx`` fork loader. Given a local
  directory (or a HuggingFace repo id), it loads **pre-converted** split MLX
  safetensors lazily into a :class:`VisionTransformer`. This is the format
  produced by the ``mlx-forge`` recipe (``vjepa2-vit-l-rope``) and is the
  recommended path. Supports the ``VJEPA2_MLX_WEIGHTS_DIR`` env override for
  local-dev / offline use.

* :func:`load_torch_state_dict` — a helper that maps a raw Meta ``torch.hub``
  ``.pt`` state_dict directly into the MLX model, transposing the conv weight
  layout on the fly. This exists because, as of writing, Meta ships V-JEPA 2.1
  encoders **only** as torch ``.pt`` checkpoints (NOT on the HF Hub and NOT as
  MLX safetensors). Use this for a one-off load when you have the ``.pt`` file
  but have not run the conversion recipe.

Key-mapping facts (verified by diffing the upstream PyTorch module's
``state_dict()`` against the MLX module's flattened ``parameters()`` at the
ViT-L RoPE config — zero orphan keys on either side, 300/300 mapped):

* Only ``patch_embed.proj.weight`` differs in layout. It is a Conv2d weight for
  the image encoder (PyTorch ``(O, I, Kh, Kw)`` -> MLX ``(O, Kh, Kw, I)``) or a
  Conv3d weight for the video encoder (PyTorch ``(O, I, Kt, Kh, Kw)`` -> MLX
  ``(O, Kt, Kh, Kw, I)``). The transpose is dispatched on tensor ndim (4 vs 5).
* ``patch_embed.proj.bias`` and every Linear / LayerNorm weight & bias are
  byte-identical in layout — no transpose.
* The learnable bare parameters ``img_mod_embed`` / ``video_mod_embed`` (shape
  ``(1, 1, embed_dim)``) are carried over unchanged.
* ``blocks`` and ``norms_block`` are ``nn.ModuleList`` upstream and plain Python
  lists in MLX; both produce identical dotted keys (``blocks.0.attn.qkv.weight``,
  ``norms_block.3.weight``), so the per-block / per-norm keys map 1:1.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import mlx.core as mx

from vjepa2_core_mlx.models.predictor import (
    VisionTransformerPredictor,
    vit_predictor,
)
from vjepa2_core_mlx.models.vision_transformer import (
    VisionTransformer,
    vit_large_rope,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Iterable

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

#: Environment variable for a local override of the MLX weights directory.
ENV_WEIGHTS_DIR = "VJEPA2_MLX_WEIGHTS_DIR"

# Canonical HF repo for the converted V-JEPA 2.1 ViT-L MLX weights (encoder +
# predictor). `from_pretrained` / `from_pretrained_predictor` download from here
# when no local dir / repo id is given and $VJEPA2_MLX_WEIGHTS_DIR is unset.
# The V-JEPA 2.0 weights live separately at dgrauet/vjepa-2.0-vitl-mlx.
DEFAULT_HF_REPO_ID: str | None = "dgrauet/vjepa-2.1-vitl-mlx"

# Canonical Meta CDN checkpoint for the ViT-L RoPE V-JEPA 2.1 encoder. The
# released weights ship only here (and via torch.hub) — NOT on the HF Hub.
# Resolved from src/hub/backbones.py: VJEPA_BASE_URL + ARCH_NAME_MAP entry.
TORCH_HUB_CHECKPOINT_URL: str | None = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt"

#: Default split safetensors filename for the single-component encoder.
ENCODER_FILENAME = "encoder.safetensors"

#: Conv (patch-embed) weight keys whose layout differs between PyTorch and MLX.
#: The released ViT-L 2.1 encoder has two (img_temporal_dim_size=1). Conv weights
#: are detected generically by ``.proj.weight`` + ndim (4/5); Linear ``proj``
#: weights are ndim 2 and untouched. Listed here for documentation/validation.
CONV_WEIGHT_KEYS = ("patch_embed.proj.weight", "patch_embed_img.proj.weight")

#: Prefixes that Meta's torch.hub checkpoints commonly wrap the encoder under.
#: Tried in order; the first prefix that all encoder keys share is stripped.
_KNOWN_STATE_DICT_PREFIXES = (
    "module.",  # DataParallel / DDP wrapping
    "encoder.",  # {"encoder": ..., "predictor": ...} style ledgers
    "target_encoder.",  # JEPA target/context encoder split
    "backbone.",
)

#: Constructor presets for the supported V-JEPA 2.1 encoder variants.
_VARIANT_BUILDERS = {
    "vit-l-rope": vit_large_rope,
}

#: Constructor presets for the supported V-JEPA 2.1 predictor variants.
_PREDICTOR_BUILDERS = {
    "vit-l-rope": vit_predictor,
}

#: Default instantiation kwargs per predictor variant, matching the released
#: checkpoint's training config (verified against upstream backbones.py).
_PREDICTOR_DEFAULT_CONFIG = {
    "vit-l-rope": dict(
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
    ),
}

#: Default instantiation kwargs per variant, matching the released checkpoint's
#: training config. Required so the built module's parameter tree matches the
#: converted weights (img_temporal_dim_size=1 adds patch_embed_img -> 302 keys;
#: interpolate_rope=True matches the 384px cool-down). Caller kwargs override.
_VARIANT_DEFAULT_CONFIG = {
    "vit-l-rope": dict(
        img_size=(384, 384),
        num_frames=64,
        tubelet_size=2,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        # Released ViT-L 2.1 trains only the final hierarchical norm. With the
        # default (4), return_hierarchical would concat 3 UNTRAINED norms.
        n_output_distillation=1,
    ),
}


# --------------------------------------------------------------------------- #
# Generic conv-weight transpose (PyTorch -> MLX), mirrors mlx_forge.transpose
# --------------------------------------------------------------------------- #


def _transpose_conv_weight(weight: mx.array) -> mx.array:
    """Transpose a conv weight from PyTorch to MLX channels-last layout.

    * Conv2d: ``(O, I, Kh, Kw)`` -> ``(O, Kh, Kw, I)``  (ndim 4)
    * Conv3d: ``(O, I, Kt, Kh, Kw)`` -> ``(O, Kt, Kh, Kw, I)``  (ndim 5)

    Any other rank is returned unchanged (defensive; not expected here).
    """
    if weight.ndim == 5:
        return mx.transpose(weight, (0, 2, 3, 4, 1))
    if weight.ndim == 4:
        return mx.transpose(weight, (0, 2, 3, 1))
    return weight


# --------------------------------------------------------------------------- #
# Split safetensors loading (pre-converted MLX weights)
# --------------------------------------------------------------------------- #


def _resolve_weights_dir(repo_or_dir: str | os.PathLike[str] | None) -> Path:
    """Resolve the directory containing the converted MLX safetensors.

    Resolution order:
      1. Explicit ``repo_or_dir`` if it is an existing local directory.
      2. The ``VJEPA2_MLX_WEIGHTS_DIR`` environment variable.
      3. ``repo_or_dir`` (or ``DEFAULT_HF_REPO_ID``) treated as an HF repo id,
         downloaded via ``huggingface_hub.snapshot_download``.
    """
    if repo_or_dir is not None:
        candidate = Path(repo_or_dir)
        if candidate.is_dir():
            return candidate

    env_dir = os.environ.get(ENV_WEIGHTS_DIR)
    if env_dir:
        env_path = Path(env_dir)
        if env_path.is_dir():
            return env_path
        raise FileNotFoundError(f"{ENV_WEIGHTS_DIR}={env_dir!r} is set but is not a directory.")

    repo_id = repo_or_dir if repo_or_dir is not None else DEFAULT_HF_REPO_ID
    if repo_id is None:
        raise ValueError(
            "No local weights directory found and no HF repo id available. "
            f"Pass a local path / repo id, set ${ENV_WEIGHTS_DIR}, or fill in "
            "DEFAULT_HF_REPO_ID once the converted weights are published."
        )

    # Lazy import so the dependency is only needed for the download path.
    from huggingface_hub import snapshot_download

    local = snapshot_download(repo_id=str(repo_id), allow_patterns=["*.safetensors", "*.json"])
    return Path(local)


def _find_safetensors(weights_dir: Path, component: str = "encoder") -> list[Path]:
    """Return the safetensors files for ``component`` in ``weights_dir``.

    Resolution order (first match wins):
      1. ``split_model.json`` — a component manifest produced by mlx-forge that
         maps ``{"encoder": "encoder.safetensors", "predictor": ...}``. When
         present, returns only the file(s) listed for ``component``.
      2. The canonical single-file name for the component (``ENCODER_FILENAME``
         = ``encoder.safetensors``).
      3. Fall back to globbing ALL ``.safetensors`` files in the directory (the
         legacy behaviour that worked before multi-component directories existed).
    """
    import json

    # (1) split_model.json manifest
    split_json = weights_dir / "split_model.json"
    if split_json.exists():
        manifest = json.loads(split_json.read_text())
        components = manifest.get("components", {})
        if component in components:
            fname = components[component]
            p = weights_dir / fname
            if not p.exists():
                raise FileNotFoundError(
                    f"split_model.json lists {component}={fname!r} but the file does not exist in {weights_dir}"
                )
            return [p]

    # (2) Canonical single-file fallback
    canonical = weights_dir / ENCODER_FILENAME
    if canonical.exists():
        return [canonical]

    # (3) Legacy glob (single-component directory with no manifest)
    files = sorted(weights_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {weights_dir}")
    return files


def load_split_safetensors(
    paths: Iterable[str | os.PathLike[str]],
) -> dict[str, mx.array]:
    """Lazily load and merge weights from one or more MLX safetensors files.

    ``mx.load`` is memory-mapped, so nothing is materialized until the model
    forward (or an explicit ``mx.eval``) touches a tensor.
    """
    weights: dict[str, mx.array] = {}
    for path in paths:
        shard = cast("dict[str, mx.array]", mx.load(str(path)))  # safetensors -> dict
        weights.update(shard)
    return weights


def _build_model(variant: str, **config: Any) -> VisionTransformer:
    """Instantiate the MLX encoder for a named variant."""
    try:
        builder = _VARIANT_BUILDERS[variant]
    except KeyError as exc:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {sorted(_VARIANT_BUILDERS)}.") from exc
    merged = {**_VARIANT_DEFAULT_CONFIG.get(variant, {}), **config}  # caller overrides
    return builder(**merged)


def from_pretrained(
    repo_or_dir: str | os.PathLike[str] | None = None,
    *,
    variant: str = "vit-l-rope",
    strict: bool = True,
    **config: Any,
) -> VisionTransformer:
    """Load a V-JEPA 2.1 MLX encoder from pre-converted split safetensors.

    Args:
        repo_or_dir: Local directory containing the converted safetensors, or a
            HuggingFace repo id to download from. If ``None``, falls back to the
            ``VJEPA2_MLX_WEIGHTS_DIR`` env var, then ``DEFAULT_HF_REPO_ID``.
        variant: Encoder variant key (currently only ``"vit-l-rope"``).
        strict: If True, MLX verifies every model parameter is present in the
            loaded weights (and vice versa) when calling ``update``.
        **config: Forwarded to the variant builder (e.g. ``img_size``,
            ``num_frames``, ``tubelet_size``). Must match the converted weights.

    Returns:
        A :class:`VisionTransformer` with weights loaded (lazily).
    """
    weights_dir = _resolve_weights_dir(repo_or_dir)
    files = _find_safetensors(weights_dir)
    weights = load_split_safetensors(files)

    model = _build_model(variant, **config)
    model.load_weights(list(weights.items()), strict=strict)
    return model


# --------------------------------------------------------------------------- #
# Direct torch.hub .pt state_dict loading
# --------------------------------------------------------------------------- #


def _unwrap_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Unwrap a Meta checkpoint to the bare encoder state_dict.

    Handles two layers of wrapping:
      1. A top-level container dict that nests the weights under a key such as
         ``"encoder"`` / ``"target_encoder"`` / ``"model"`` (alongside optimizer
         state, epoch, etc.).
      2. A shared key prefix on every parameter (``module.``, ``encoder.`` …).
    """
    # (1) Container dict: pick the sub-dict that looks like an encoder state.
    if state_dict and all(not isinstance(v, mx.array) for v in state_dict.values()):
        for container_key in ("ema_encoder", "encoder", "target_encoder", "model", "state_dict"):
            inner = state_dict.get(container_key)
            if isinstance(inner, dict) and inner:
                state_dict = inner
                break

    # (2) Strip a common prefix shared by *all* keys.
    keys = list(state_dict.keys())
    for prefix in _KNOWN_STATE_DICT_PREFIXES:
        if keys and all(k.startswith(prefix) for k in keys):
            state_dict = {k[len(prefix) :]: v for k, v in state_dict.items()}
            keys = list(state_dict.keys())
    return state_dict


def map_torch_state_dict(state_dict: dict[str, Any]) -> dict[str, mx.array]:
    """Map a raw torch ``.pt`` encoder state_dict to MLX weights.

    Unwraps container/prefix wrapping, converts each tensor to ``mx.array``, and
    transposes the single conv weight (``patch_embed.proj.weight``) from PyTorch
    ``(O, I, *K)`` to MLX ``(O, *K, I)`` layout. All other keys (Linear /
    LayerNorm / biases / the modality-embed bare params) are carried over with
    identical layout.

    Tensors are accepted either as ``torch.Tensor`` (converted via numpy) or as
    anything ``mx.array`` already understands (numpy arrays).
    """
    state_dict = _unwrap_state_dict(state_dict)

    out: dict[str, mx.array] = {}
    for key, value in state_dict.items():
        arr = _to_mx(value)
        if key.endswith(".proj.weight") and arr.ndim in (4, 5):
            arr = _transpose_conv_weight(arr)
        out[key] = arr
    return out


def _to_mx(value: Any) -> mx.array:
    """Convert a torch.Tensor / numpy array to an mx.array (fp32 detached)."""
    if isinstance(value, mx.array):
        return value
    # torch.Tensor exposes .detach().cpu().numpy(); avoid importing torch here.
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().float().numpy()
    return mx.array(value)


def load_torch_state_dict(
    model: VisionTransformer | None,
    checkpoint: str | os.PathLike[str] | dict[str, Any],
    *,
    variant: str = "vit-l-rope",
    strict: bool = True,
    map_location: str = "cpu",
    **config: Any,
) -> VisionTransformer:
    """Load a Meta torch.hub ``.pt`` checkpoint into the MLX encoder.

    Meta currently ships V-JEPA 2.1 encoders only as torch ``.pt`` state dicts
    (not on the HF Hub, not as MLX safetensors). This maps/transposes such a
    checkpoint directly, without going through the offline conversion recipe.

    Args:
        model: A pre-built :class:`VisionTransformer`. If ``None``, one is built
            from ``variant`` + ``config``.
        checkpoint: Path to a ``.pt`` file, or an already-loaded state_dict.
        variant: Variant key used only when ``model is None``.
        strict: Passed to ``model.load_weights``.
        map_location: ``torch.load`` map_location (only used for path input).
        **config: Forwarded to the variant builder when ``model is None``.

    Returns:
        The model with weights loaded (lazily).
    """
    raw: dict[str, Any]
    if isinstance(checkpoint, dict):
        raw = cast("dict[str, Any]", checkpoint)
    else:
        # Lazy import: torch is a dev/conversion dependency, not a runtime one.
        import torch

        raw = torch.load(str(checkpoint), map_location=map_location, weights_only=False)

    weights = map_torch_state_dict(raw)

    if model is None:
        model = _build_model(variant, **config)
    model.load_weights(list(weights.items()), strict=strict)
    return model


# --------------------------------------------------------------------------- #
# Predictor variant builder
# --------------------------------------------------------------------------- #


def _build_predictor(variant: str, **config: Any) -> VisionTransformerPredictor:
    """Instantiate the MLX predictor for a named variant."""
    try:
        builder = _PREDICTOR_BUILDERS[variant]
    except KeyError as exc:
        raise ValueError(
            f"Unknown predictor variant {variant!r}; expected one of {sorted(_PREDICTOR_BUILDERS)}."
        ) from exc
    merged = {**_PREDICTOR_DEFAULT_CONFIG.get(variant, {}), **config}
    return builder(**merged)


# --------------------------------------------------------------------------- #
# Predictor safetensors loading (pre-converted MLX weights)
# --------------------------------------------------------------------------- #


def from_pretrained_predictor(
    repo_or_dir: str | os.PathLike[str] | None = None,
    *,
    variant: str = "vit-l-rope",
    strict: bool = True,
    **config: Any,
) -> VisionTransformerPredictor:
    """Load a V-JEPA 2.1 MLX predictor from pre-converted split safetensors.

    Mirrors :func:`from_pretrained` but loads ``predictor.safetensors`` and
    builds a :class:`VisionTransformerPredictor`.

    Args:
        repo_or_dir: Local directory or HuggingFace repo id. Falls back to
            ``VJEPA2_MLX_WEIGHTS_DIR`` env var, then ``DEFAULT_HF_REPO_ID``.
        variant: Predictor variant key (currently only ``"vit-l-rope"``).
        strict: Passed to ``model.load_weights``.
        **config: Forwarded to the variant builder.

    Returns:
        A :class:`VisionTransformerPredictor` with weights loaded (lazily).
    """
    weights_dir = _resolve_weights_dir(repo_or_dir)
    predictor_path = weights_dir / "predictor.safetensors"
    if not predictor_path.exists():
        raise FileNotFoundError(
            f"predictor.safetensors not found in {weights_dir}. "
            "Run the mlx-forge recipe to produce converted weights first."
        )
    weights = load_split_safetensors([predictor_path])
    model = _build_predictor(variant, **config)
    model.load_weights(list(weights.items()), strict=strict)
    return model


# --------------------------------------------------------------------------- #
# Predictor torch.hub .pt state_dict loading
# --------------------------------------------------------------------------- #


def _unwrap_predictor_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Unwrap a Meta checkpoint to the bare predictor state_dict.

    Selects the ``"predictor"`` sub-dict from a container checkpoint, then
    strips any shared ``module.`` / ``backbone.`` prefix from all keys.

    The existing :func:`_unwrap_state_dict` prefers ``ema_encoder``/``encoder``
    first and must NOT be reused for the predictor path.
    """
    # (1) Container dict: pick the "predictor" sub-dict.
    if state_dict and all(not isinstance(v, mx.array) for v in state_dict.values()):
        inner = state_dict.get("predictor")
        if isinstance(inner, dict) and inner:
            state_dict = inner

    # (2) Strip a common prefix shared by *all* keys.
    keys = list(state_dict.keys())
    for prefix in _KNOWN_STATE_DICT_PREFIXES:
        if keys and all(k.startswith(prefix) for k in keys):
            state_dict = {k[len(prefix) :]: v for k, v in state_dict.items()}
            keys = list(state_dict.keys())
    return state_dict


def map_predictor_torch_state_dict(state_dict: dict[str, Any]) -> dict[str, mx.array]:
    """Map a raw torch ``.pt`` predictor state_dict to MLX weights.

    Unwraps container/prefix wrapping, converts each tensor to ``mx.array``.
    The predictor has zero conv weights — every key is Linear / LayerNorm /
    bare-param, identical layout between PyTorch and MLX. No transpose needed.
    """
    state_dict = _unwrap_predictor_state_dict(state_dict)
    return {key: _to_mx(value) for key, value in state_dict.items()}


def load_predictor_torch_state_dict(
    model: VisionTransformerPredictor | None,
    checkpoint: str | os.PathLike[str] | dict[str, Any],
    *,
    variant: str = "vit-l-rope",
    strict: bool = True,
    map_location: str = "cpu",
    **config: Any,
) -> VisionTransformerPredictor:
    """Load a Meta torch.hub ``.pt`` checkpoint into the MLX predictor.

    Pulls the ``"predictor"`` sub-dict from the checkpoint (NOT ``ema_encoder``),
    strips ``module.``/``backbone.`` prefixes, and loads all keys without any
    conv transpose (the predictor has zero conv weights).

    Args:
        model: A pre-built :class:`VisionTransformerPredictor`. If ``None``,
            one is built from ``variant`` + ``config``.
        checkpoint: Path to a ``.pt`` file, or an already-loaded state_dict.
        variant: Variant key used only when ``model is None``.
        strict: Passed to ``model.load_weights``.
        map_location: ``torch.load`` map_location (only used for path input).
        **config: Forwarded to the variant builder when ``model is None``.

    Returns:
        The model with weights loaded (lazily).
    """
    raw: dict[str, Any]
    if isinstance(checkpoint, dict):
        raw = cast("dict[str, Any]", checkpoint)
    else:
        import torch

        raw = torch.load(str(checkpoint), map_location=map_location, weights_only=False)

    weights = map_predictor_torch_state_dict(raw)

    if model is None:
        model = _build_predictor(variant, **config)
    model.load_weights(list(weights.items()), strict=strict)
    return model


__all__ = [
    "DEFAULT_HF_REPO_ID",
    "ENV_WEIGHTS_DIR",
    "TORCH_HUB_CHECKPOINT_URL",
    "from_pretrained",
    "from_pretrained_predictor",
    "load_predictor_torch_state_dict",
    "load_split_safetensors",
    "load_torch_state_dict",
    "map_predictor_torch_state_dict",
    "map_torch_state_dict",
]
