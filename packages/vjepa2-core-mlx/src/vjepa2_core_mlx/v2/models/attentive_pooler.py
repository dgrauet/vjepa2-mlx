"""MLX transpose of ``src/models/attentive_pooler.py`` (V-JEPA 2.0).

Faithful 1:1 port of ``AttentivePooler`` and ``AttentiveClassifier`` to Apple
MLX.  Class names, attribute names, and forward-pass call order mirror the
PyTorch oracle exactly so that the SSv2 attentive-probe checkpoint loads
without any key renaming.

Checkpoint attribute layout
---------------------------
``AttentiveClassifier``:
    ``pooler.query_tokens``                    (1, num_queries, embed_dim)
    ``pooler.cross_attention_block.norm1``
    ``pooler.cross_attention_block.norm2``
    ``pooler.cross_attention_block.xattn.q``   Linear embed_dim→embed_dim
    ``pooler.cross_attention_block.xattn.kv``  Linear embed_dim→2*embed_dim
    ``pooler.cross_attention_block.mlp.fc1``
    ``pooler.cross_attention_block.mlp.fc2``
    ``pooler.blocks.N.*``                      (only when depth > 1)
    ``linear.weight`` / ``linear.bias``        (num_classes, embed_dim)

Notes
-----
* ``__call__``, not ``forward`` — MLX convention.
* Dropout / DropPath are identity at inference.
* ``complete_block=True`` → ``cross_attention_block`` is a
  :class:`~vjepa2_core_mlx.v2.models.utils.modules.CrossAttentionBlock`.
  ``complete_block=False`` → bare
  :class:`~vjepa2_core_mlx.v2.models.utils.modules.CrossAttention`.
* ``blocks`` is ``None`` when ``depth <= 1``; a Python list of ``depth-1``
  :class:`~vjepa2_core_mlx.v2.models.utils.modules.Block` instances otherwise.
  MLX ``nn.Module`` treats a plain list as an attribute container with numeric
  keys (``blocks.0``, ``blocks.1``, …), matching the PyTorch
  ``nn.ModuleList`` key convention.
"""

import mlx.core as mx
import mlx.nn as nn

from vjepa2_core_mlx.v2.models.utils.modules import Block, CrossAttention, CrossAttentionBlock


class AttentivePooler(nn.Module):
    """Attentive Pooler.

    Faithful MLX transpose of the upstream ``AttentivePooler``.  Attribute
    names are identical to the PyTorch original so checkpoint keys map
    directly without remapping.

    Parameters
    ----------
    num_queries : int
        Number of learnable query tokens.  The SSv2 probe uses ``1``.
    embed_dim : int
        Token embedding dimension.
    num_heads : int
        Number of attention heads.
    mlp_ratio : float
        Hidden dimension multiplier for the MLP inside ``CrossAttentionBlock``.
    depth : int
        Total number of "cross + self-attn" stages.  When ``depth == 1``
        (default) only the cross-attention block is applied; ``depth > 1``
        adds ``depth - 1`` self-attention :class:`Block` layers that process
        the input features *before* the cross-attention step.
    qkv_bias : bool
        Whether to include bias terms in the QKV projections.
    complete_block : bool
        If ``True`` the cross-attention step is wrapped in a residual
        :class:`CrossAttentionBlock` (norm + xattn + residual + MLP).
        If ``False`` a bare :class:`CrossAttention` is used (no residual, no
        MLP).  The SSv2 probe uses ``True``.
    """

    def __init__(
        self,
        num_queries=1,
        embed_dim=768,
        num_heads=12,
        mlp_ratio=4.0,
        depth=1,
        norm_layer=nn.LayerNorm,
        init_std=0.02,
        qkv_bias=True,
        complete_block=True,
        use_activation_checkpointing=False,
    ):
        super().__init__()
        self.use_activation_checkpointing = use_activation_checkpointing

        # Learnable query token(s): (1, num_queries, embed_dim)
        self.query_tokens = mx.zeros((1, num_queries, embed_dim))

        self.complete_block = complete_block
        if complete_block:
            self.cross_attention_block = CrossAttentionBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                norm_layer=norm_layer,
            )
        else:
            self.cross_attention_block = CrossAttention(
                dim=embed_dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
            )

        # Self-attention blocks applied to the *input* before cross-attention.
        # Created only when depth > 1; upstream stores None otherwise.
        self.blocks = None
        if depth > 1:
            self.blocks = [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=False,
                    norm_layer=norm_layer,
                )
                for _ in range(depth - 1)
            ]

    def __call__(self, x):
        # Run self-attention blocks over input features first (if any).
        if self.blocks is not None:
            for blk in self.blocks:
                x = blk(x)

        # Repeat query tokens across the batch dimension.
        B = x.shape[0]
        q = mx.repeat(self.query_tokens, B, axis=0)  # (B, num_queries, embed_dim)

        # Cross-attend queries over the (optionally self-attended) features.
        q = self.cross_attention_block(q, x)
        return q


class AttentiveClassifier(nn.Module):
    """Attentive Classifier.

    Wraps :class:`AttentivePooler` with a linear classification head.
    Faithful MLX transpose of the upstream ``AttentiveClassifier``.

    Parameters
    ----------
    embed_dim : int
        Token embedding dimension.
    num_heads : int
        Number of attention heads.
    mlp_ratio : float
        MLP hidden-dimension multiplier.
    depth : int
        Passed through to :class:`AttentivePooler`.
    qkv_bias : bool
        Whether to use bias terms in QKV projections.
    num_classes : int
        Number of output classes (174 for SSv2).
    complete_block : bool
        Passed through to :class:`AttentivePooler`.
    """

    def __init__(
        self,
        embed_dim=768,
        num_heads=12,
        mlp_ratio=4.0,
        depth=1,
        norm_layer=nn.LayerNorm,
        init_std=0.02,
        qkv_bias=True,
        num_classes=1000,
        complete_block=True,
        use_activation_checkpointing=False,
    ):
        super().__init__()
        self.pooler = AttentivePooler(
            num_queries=1,
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            depth=depth,
            norm_layer=norm_layer,
            init_std=init_std,
            qkv_bias=qkv_bias,
            complete_block=complete_block,
            use_activation_checkpointing=use_activation_checkpointing,
        )
        self.linear = nn.Linear(embed_dim, num_classes, bias=True)

    def __call__(self, x):
        x = self.pooler(x).squeeze(1)  # (B, embed_dim)
        x = self.linear(x)             # (B, num_classes)
        return x
