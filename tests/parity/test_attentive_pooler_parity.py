"""Parity tests for the V-JEPA 2.0 attentive pooler + classifier.

Tests compare the MLX port against the upstream PyTorch oracle at
``.reference/src/models/attentive_pooler.py``.

Markers
-------
``@pytest.mark.parity`` -- requires both torch and MLX.

Run
---
    PYTHONPATH=packages/vjepa2-core-mlx/src:.reference \
        python3 -m pytest tests/parity/test_attentive_pooler_parity.py -q
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import numpy as np
import torch

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten as mx_tree_flatten

from _helpers import assert_parity, make_seeded_input, load_pt_state_into_mx  # noqa: E402

# --------------------------------------------------------------------------- #
# Import upstream oracle + MLX port (skip if not available)
# --------------------------------------------------------------------------- #

from src.models.attentive_pooler import AttentiveClassifier as PTClf  # noqa: E402

mx_ap = pytest.importorskip(
    "vjepa2_core_mlx.v2.models.attentive_pooler",
    reason="AttentivePooler MLX port not yet available",
)
MXClf = mx_ap.AttentiveClassifier
MXPooler = mx_ap.AttentivePooler

# --------------------------------------------------------------------------- #
# Shared config -- mirrors the SSv2 probe (embed_dim=1024, num_heads=16,
# num_classes=174, depth=1, complete_block=True, num_queries=1).
# --------------------------------------------------------------------------- #

_EMBED_DIM = 1024
_NUM_HEADS = 16
_NUM_CLASSES = 174
_DEPTH = 1        # depth=1: no self-attn blocks; only the CrossAttentionBlock
_MLP_RATIO = 4.0
_QKV_BIAS = True
_COMPLETE_BLOCK = True

_B = 1
_SEQ_LEN = 256    # matches checkpoint description: (1, 256, 1024) input features


# --------------------------------------------------------------------------- #
# Helper: build a matched PT + MLX classifier pair and copy weights.
# --------------------------------------------------------------------------- #


def _build_and_copy():
    """Return ``(pt_clf, mx_clf)`` with matched weights.

    Builds both classifiers at the SSv2 probe config, asserts key-set equality,
    then copies PT weights into the MLX model.
    """
    pt_clf = PTClf(
        embed_dim=_EMBED_DIM,
        num_heads=_NUM_HEADS,
        mlp_ratio=_MLP_RATIO,
        depth=_DEPTH,
        qkv_bias=_QKV_BIAS,
        num_classes=_NUM_CLASSES,
        complete_block=_COMPLETE_BLOCK,
    )
    pt_clf.eval()

    mx_clf = MXClf(
        embed_dim=_EMBED_DIM,
        num_heads=_NUM_HEADS,
        mlp_ratio=_MLP_RATIO,
        depth=_DEPTH,
        qkv_bias=_QKV_BIAS,
        num_classes=_NUM_CLASSES,
        complete_block=_COMPLETE_BLOCK,
    )

    # --- assert key-set equality -------------------------------------------
    pt_keys = set(pt_clf.state_dict().keys())
    mx_keys = {k for k, _ in mx_tree_flatten(mx_clf.parameters())}

    assert pt_keys == mx_keys, (
        "AttentiveClassifier key-set mismatch between PT and MLX:\n"
        f"  PT only : {sorted(pt_keys - mx_keys)}\n"
        f"  MLX only: {sorted(mx_keys - pt_keys)}"
    )

    # --- copy PT weights into MLX ------------------------------------------
    load_pt_state_into_mx(mx_clf, pt_clf.state_dict())

    return pt_clf, mx_clf


# --------------------------------------------------------------------------- #
# Test 1 -- key-set equality (standalone, no forward pass needed)
# --------------------------------------------------------------------------- #


@pytest.mark.parity
def test_attentive_classifier_key_set():
    """PT and MLX AttentiveClassifier expose the same parameter key set."""
    _build_and_copy()  # assertion is inside; passes iff keys match


# --------------------------------------------------------------------------- #
# Test 2 -- critical attribute layout for SSv2 probe checkpoint mapping
# --------------------------------------------------------------------------- #


@pytest.mark.parity
def test_attentive_classifier_attribute_layout():
    """Verify exact attribute names required by the SSv2 probe checkpoint.

    Exercises:
    * ``pooler.query_tokens``
    * ``pooler.cross_attention_block``
    * ``pooler.cross_attention_block.xattn.q`` / ``...xattn.kv``
    * ``linear``
    """
    mx_clf = MXClf(
        embed_dim=_EMBED_DIM,
        num_heads=_NUM_HEADS,
        mlp_ratio=_MLP_RATIO,
        depth=_DEPTH,
        qkv_bias=_QKV_BIAS,
        num_classes=_NUM_CLASSES,
        complete_block=_COMPLETE_BLOCK,
    )

    # Top-level
    assert hasattr(mx_clf, "pooler"), "AttentiveClassifier must expose .pooler"
    assert hasattr(mx_clf, "linear"), "AttentiveClassifier must expose .linear"

    pooler = mx_clf.pooler

    # Pooler attributes
    assert hasattr(pooler, "query_tokens"), "AttentivePooler must expose .query_tokens"
    assert hasattr(pooler, "cross_attention_block"), (
        "AttentivePooler must expose .cross_attention_block"
    )
    assert hasattr(pooler, "blocks"), "AttentivePooler must expose .blocks"

    # query_tokens shape: (1, num_queries, embed_dim)
    assert pooler.query_tokens.shape == (1, 1, _EMBED_DIM), (
        f"query_tokens shape {pooler.query_tokens.shape} != (1, 1, {_EMBED_DIM})"
    )

    # CrossAttentionBlock sub-attributes
    cab = pooler.cross_attention_block
    assert hasattr(cab, "xattn"), "cross_attention_block must expose .xattn"
    assert hasattr(cab.xattn, "q"), "xattn must expose .q (Linear)"
    assert hasattr(cab.xattn, "kv"), "xattn must expose .kv (Linear)"

    # depth=1: blocks is None
    assert pooler.blocks is None, (
        f"depth={_DEPTH} -> blocks should be None, got {type(pooler.blocks)}"
    )

    # linear shape: (num_classes, embed_dim) weight
    assert mx_clf.linear.weight.shape == (_NUM_CLASSES, _EMBED_DIM), (
        f"linear.weight shape {mx_clf.linear.weight.shape} != "
        f"({_NUM_CLASSES}, {_EMBED_DIM})"
    )


# --------------------------------------------------------------------------- #
# Test 3 -- forward parity: (1, 256, 1024) -> (1, 174) logits, max_abs < 5e-5
# --------------------------------------------------------------------------- #


@pytest.mark.parity
def test_attentive_classifier_forward_parity():
    """AttentiveClassifier forward parity: max_abs < 5e-5.

    Feeds identical (1, 256, 1024) feature tensors through the PT oracle and
    the MLX port (after weight transplant) and compares the 174-logit output.
    """
    pt_clf, mx_clf = _build_and_copy()

    x_np = make_seeded_input((_B, _SEQ_LEN, _EMBED_DIM), seed=42)

    with torch.no_grad():
        pt_out = pt_clf(torch.from_numpy(x_np))

    mx_out = mx_clf(mx.array(x_np))
    mx.eval(mx_out)

    assert pt_out.shape == torch.Size([_B, _NUM_CLASSES]), (
        f"PT output shape {pt_out.shape} unexpected"
    )

    assert_parity(pt_out, mx_out, threshold=5e-5, name="AttentiveClassifier logits")


# --------------------------------------------------------------------------- #
# Test 4 -- depth=2 variant (exercises pooler.blocks weight mapping)
# --------------------------------------------------------------------------- #


@pytest.mark.parity
def test_attentive_classifier_depth2_parity():
    """AttentiveClassifier with depth=2: exercises pooler.blocks.0.* key mapping.

    depth=2 -> pooler has 1 self-attention Block (``pooler.blocks.0.*``) plus
    the CrossAttentionBlock.  Verifies key-set equality and forward parity.
    """
    depth2_kwargs = dict(
        embed_dim=256,
        num_heads=4,
        mlp_ratio=4.0,
        depth=2,
        qkv_bias=True,
        num_classes=10,
        complete_block=True,
    )

    pt_clf = PTClf(**depth2_kwargs)
    pt_clf.eval()

    mx_clf = MXClf(**depth2_kwargs)

    # Key-set equality
    pt_keys = set(pt_clf.state_dict().keys())
    mx_keys = {k for k, _ in mx_tree_flatten(mx_clf.parameters())}
    assert pt_keys == mx_keys, (
        "depth=2 key-set mismatch:\n"
        f"  PT only : {sorted(pt_keys - mx_keys)}\n"
        f"  MLX only: {sorted(mx_keys - pt_keys)}"
    )

    # Blocks should be a list of length 1 (depth - 1)
    assert mx_clf.pooler.blocks is not None, "depth=2 -> blocks must not be None"
    assert len(mx_clf.pooler.blocks) == 1, (
        f"depth=2 -> expected 1 block, got {len(mx_clf.pooler.blocks)}"
    )

    # Copy weights + forward parity
    load_pt_state_into_mx(mx_clf, pt_clf.state_dict())

    x_np = make_seeded_input((_B, 64, 256), seed=7)

    with torch.no_grad():
        pt_out = pt_clf(torch.from_numpy(x_np))

    mx_out = mx_clf(mx.array(x_np))
    mx.eval(mx_out)

    assert_parity(pt_out, mx_out, threshold=5e-5, name="AttentiveClassifier depth=2 logits")


# --------------------------------------------------------------------------- #
# Test 5 -- complete_block=False (bare CrossAttention, no residual/MLP)
# --------------------------------------------------------------------------- #


@pytest.mark.parity
def test_attentive_pooler_no_complete_block_parity():
    """AttentivePooler with complete_block=False: bare CrossAttention branch.

    Verifies key-set equality and forward parity when the pooler uses a bare
    CrossAttention (no norm, no residual, no MLP).
    """
    from src.models.attentive_pooler import AttentivePooler as PTPooler

    pooler_kwargs = dict(
        num_queries=1,
        embed_dim=128,
        num_heads=4,
        mlp_ratio=4.0,
        depth=1,
        qkv_bias=True,
        complete_block=False,
    )

    pt_pooler = PTPooler(**pooler_kwargs)
    pt_pooler.eval()

    mx_pooler = MXPooler(**pooler_kwargs)

    pt_keys = set(pt_pooler.state_dict().keys())
    mx_keys = {k for k, _ in mx_tree_flatten(mx_pooler.parameters())}
    assert pt_keys == mx_keys, (
        "complete_block=False key-set mismatch:\n"
        f"  PT only : {sorted(pt_keys - mx_keys)}\n"
        f"  MLX only: {sorted(mx_keys - pt_keys)}"
    )

    load_pt_state_into_mx(mx_pooler, pt_pooler.state_dict())

    x_np = make_seeded_input((_B, 32, 128), seed=11)

    with torch.no_grad():
        pt_out = pt_pooler(torch.from_numpy(x_np))

    mx_out = mx_pooler(mx.array(x_np))
    mx.eval(mx_out)

    assert_parity(pt_out, mx_out, threshold=5e-5, name="AttentivePooler complete_block=False")
