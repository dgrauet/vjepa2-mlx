"""Shared pytest fixtures for the V-JEPA 2.1 -> MLX parity / smoke tests.

Wires up two things every parity test needs:

1. The PyTorch *oracle*. The upstream reference lives under ``<repo>/.reference``
   with THREE importable roots, all resolved by putting ``.reference`` on
   ``sys.path`` (done below):

     * ``vjepa_2_1/...`` -- implicit namespace package (no ``__init__.py``), the
       original layer/patch-embed oracle used by the layer-level parity tests::

           from vjepa_2_1.models.utils import modules as pt_modules
           from vjepa_2_1.models.utils import patch_embed as pt_patch_embed

     * ``app/vjepa_2_1/...`` -- regular package (has ``__init__.py``) mirroring
       upstream's real module path, so the full encoder oracle imports cleanly::

           from app.vjepa_2_1.models.vision_transformer import VisionTransformer

       (upstream ``vision_transformer.py`` does
       ``from app.vjepa_2_1.models.utils.modules import Block`` etc.)

     * ``src/...`` -- minimal helper packages fetched from upstream raw GitHub so
       the encoder's top-level imports resolve:
       ``src/utils/tensors.py`` (``trunc_normal_``) and
       ``src/masks/utils.py`` (``apply_masks``).

2. A weight-copy fixture (``copy_pt_into_mx``) that transplants a PyTorch
   module's parameters into the matching MLX module. ``nn.Linear`` /
   ``nn.LayerNorm`` weights are byte-identical between the two frameworks, so
   they copy straight across. Conv weights need the PyTorch ``(O, I, *K)`` ->
   MLX ``(O, *K, I)`` transpose; callers pass the conv key(s) + dimensionality.

Both sides MUST be seeded from the SAME numpy arrays: ``mx.random`` and
``torch.manual_seed`` are not cross-compatible. Use
``_helpers.make_seeded_input`` for inputs and ``copy_pt_into_mx`` for weights.
"""

from __future__ import annotations

import os
import sys

import pytest

# --------------------------------------------------------------------------- #
# 1. Put the PyTorch reference oracle on sys.path.
# --------------------------------------------------------------------------- #

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
_REFERENCE_DIR = os.path.join(_REPO_ROOT, ".reference")

# The vendored PyTorch oracle (.reference/) is gitignored, so it is absent on CI
# runners and any fresh clone. The parity tests import upstream modules from it
# (`app.vjepa_2_1.*`, `vjepa_2_1.*`, `src.*`); without it, collecting them errors.
# Skip the whole parity directory in that case so smoke tests still run.
collect_ignore: list[str] = []
if os.path.isdir(_REFERENCE_DIR):
    if _REFERENCE_DIR not in sys.path:
        # Insert ahead of site-packages so `vjepa_2_1` resolves to the local
        # reference oracle, never an installed package of the same name.
        sys.path.insert(0, _REFERENCE_DIR)
else:
    collect_ignore.append("parity")

# Make the parity _helpers importable from any test module regardless of how
# pytest is invoked (the parity dir has an __init__.py but the helper lives
# beside it, so the package path is the robust handle).
_PARITY_DIR = os.path.join(_THIS_DIR, "parity")
if _PARITY_DIR not in sys.path:
    sys.path.insert(0, _PARITY_DIR)


# --------------------------------------------------------------------------- #
# 2. Weight transplant: PyTorch module -> MLX module.
# --------------------------------------------------------------------------- #


@pytest.fixture
def copy_pt_into_mx():
    """Return a function ``copy(pt_module, mx_module, conv_ndim_by_key=None)``.

    Copies every entry of ``pt_module.state_dict()`` into ``mx_module``.
    For RoPEAttention / PatchEmbed the parameter *names* already line up
    (``qkv.weight``, ``qkv.bias``, ``proj.weight``, ``proj.bias`` for attention;
    ``proj.weight`` / ``proj.bias`` for patch embed), so no key remapping is
    needed -- only the conv-weight transpose.

    Args:
        conv_ndim_by_key: optional ``{state_dict_key: conv_ndim}`` map. Any key
            present here has its weight transposed ``(O,I,*K) -> (O,*K,I)`` via
            ``_helpers.transpose_pt_conv`` before being loaded. ``conv_ndim`` is
            2 for Conv2d (PatchEmbed) and 3 for Conv3d (PatchEmbed3D).
    """
    # Imported lazily so smoke tests (MLX-only) never import torch via this file.
    from _helpers import load_pt_state_into_mx  # type: ignore

    def _copy(pt_module, mx_module, conv_ndim_by_key=None):
        conv_ndim_by_key = conv_ndim_by_key or {}
        conv_keys = set(conv_ndim_by_key.keys())
        load_pt_state_into_mx(
            mx_module,
            pt_module.state_dict(),
            rename=None,
            conv_keys=conv_keys,
            conv_ndim_by_key=conv_ndim_by_key,
        )

    return _copy
