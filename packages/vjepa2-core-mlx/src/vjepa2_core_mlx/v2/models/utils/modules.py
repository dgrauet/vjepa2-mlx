"""MLX transpose of upstream ``src/models/utils/modules.py`` (V-JEPA **2.0**).

Faithful 1:1 port of the V-JEPA 2.0 attention / FFN / RoPE building blocks to
Apple MLX.  Class names, method decomposition, and forward-pass call order
mirror the PyTorch oracle exactly (see ``.reference/src/models/utils/modules.py``).

This subpackage is SEPARATE from ``vjepa2_core_mlx.models`` (the 2.1 modules).
Do NOT import from or modify the 2.1 modules to implement these 2.0 variants.

Notable differences vs the 2.1 port
-------------------------------------
* ``rotate_queries_or_keys(x, pos)`` is **2-arg** here — no ``n_registers`` /
  ``has_cls_first`` — and uses **tile** semantics for sin/cos expansion
  (``[s0,s1,...,s_{D/2-1}, s0,s1,...,s_{D/2-1}]``) rather than
  repeat-interleave.  This matches the upstream 2.0 "subtle bug" that is
  intentionally preserved for pretrained-weight compatibility.
* ``RoPEAttention.__call__`` returns a single tensor ``x`` (not a tuple).
* ``Block.__call__`` returns a single tensor ``x`` (not a tuple).
* ``CrossAttention`` exposes ``.q`` (Linear dim→dim) and ``.kv``
  (Linear dim→2*dim) projection attributes — the SSv2 probe checkpoint keys
  use these exact names.
* ``CrossAttentionBlock`` holds the cross-attention layer as ``.xattn``.

Omitted symbols (out of scope — V-JEPA 2-AC world-model)
----------------------------------------------------------
``build_action_block_causal_attention_mask``, ``ACRoPEAttention``, ``ACBlock``
are NOT ported here.  They are only needed by the action-conditioned (2-AC)
world model, which is out of scope for the SSv2 attentive-probe pipeline.

Notable, intentional transposes (math identical, mechanism differs)
--------------------------------------------------------------------
* ``rotate_queries_or_keys`` hand-rolls the RoPE rotation; ``mx.fast.rope``
  is NOT used (positions are per-token, 3-D-derived, fractional).
* Attention uses ``mx.fast.scaled_dot_product_attention`` with q,k,v in shape
  ``(B, num_heads, N, head_dim)``, ``scale=head_dim**-0.5``.
* ``nn.Linear`` / ``nn.LayerNorm`` weights are byte-identical to PyTorch.
* Dropout / DropPath are identity at inference (no training path exercised).
"""

import mlx.core as mx
import mlx.nn as nn


def rotate_queries_or_keys(x, pos):
    """Apply 3-D RoPE rotation to a slice of q or k.

    Replicates the upstream 2.0 body exactly, including the intentional
    "tile" expansion of sin/cos (``repeat(1,1,1,2)`` in PyTorch) that
    preserves pretrained-weight compatibility.

    Parameters
    ----------
    x   : (B, num_heads, N, D) — the head-dim slice to rotate.
    pos : broadcastable position tensor; shape ``(N,)`` or ``(B, num_heads, N)``.
    """
    B, num_heads, N, D = x.shape
    assert D % 2 == 0, "Embedding dimension must be a multiple of 2 for block matrix rotation"

    # -- compute angle for each position
    omega = mx.arange(D // 2, dtype=x.dtype)
    omega = omega / (D / 2.0)
    omega = 1.0 / 10000**omega  # (D/2,)
    freq = pos[..., None] * omega  # (..., N, D/2)  outer product

    # -- build sin/cos tables
    emb_sin = mx.sin(freq)  # (..., N, D/2)
    emb_cos = mx.cos(freq)  # (..., N, D/2)

    # Tile (NOT repeat_interleave): [s0,s1,...,s_{D/2-1}, s0,s1,...,s_{D/2-1}]
    # PyTorch equivalent: .squeeze(-1).repeat(1,1,1,2)
    emb_sin = mx.concatenate([emb_sin, emb_sin], axis=-1)  # (..., N, D)
    emb_cos = mx.concatenate([emb_cos, emb_cos], axis=-1)  # (..., N, D)

    # Adjacent-pair rotation: pairs are (x[0],x[1]), (x[2],x[3]), ...
    # PyTorch: unflatten(-1, (-1, 2)) → y1,y2 = unbind(-1) → stack((-y2, y1), -1) → flatten(-2)
    y = x.reshape(*x.shape[:-1], -1, 2)
    y1 = y[..., 0]
    y2 = y[..., 1]
    y = mx.stack([-y2, y1], axis=-1)
    y = y.reshape(*y.shape[:-2], -1)

    return (x * emb_cos) + (y * emb_sin)


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def __call__(self, x):
        # Inference-only port: drop_path is identity when not training.
        return x

    def extra_repr(self):
        return f"p={self.drop_prob}"


class MLP(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def __call__(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class SwiGLUFFN(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.SiLU,
        drop=0.0,
        wide_silu=True,
    ):
        super().__init__()
        out_features = out_features or in_features
        swiglu_hidden_features = hidden_features = hidden_features or in_features
        if wide_silu:
            swiglu_hidden_features = int(2 * hidden_features / 3)
            align_as = 8
            swiglu_hidden_features = (swiglu_hidden_features + align_as - 1) // align_as * align_as
        self.fc1 = nn.Linear(in_features, swiglu_hidden_features)
        self.fc2 = nn.Linear(in_features, swiglu_hidden_features)
        self.act = act_layer()
        self.fc3 = nn.Linear(swiglu_hidden_features, out_features)

    def __call__(self, x):
        x1 = self.fc1(x)
        x2 = self.fc2(x)
        hidden = nn.silu(x1) * x2
        return self.fc3(hidden)


class RoPEAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        use_sdpa=True,
        grid_size=14,
        is_causal=False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop_prob = proj_drop
        self.proj_drop = nn.Dropout(proj_drop)
        self.use_sdpa = use_sdpa
        # Per-axis RoPE dims — each axis gets the same even slice of head_dim//3
        self.d_dim = int(2 * ((head_dim // 3) // 2))
        self.h_dim = int(2 * ((head_dim // 3) // 2))
        self.w_dim = int(2 * ((head_dim // 3) // 2))
        self.grid_size = grid_size
        self.is_causal = is_causal

    def _get_frame_pos(self, ids, H_patches=None, W_patches=None):
        if H_patches is None or W_patches is None:
            tokens_per_frame = int(self.grid_size * self.grid_size)
        else:
            tokens_per_frame = int(H_patches * W_patches)
        return ids // tokens_per_frame

    def _get_height_pos(self, ids, H_patches=None, W_patches=None):
        if H_patches is None or W_patches is None:
            tokens_per_frame = int(self.grid_size * self.grid_size)
            tokens_per_row = self.grid_size
        else:
            tokens_per_frame = int(H_patches * W_patches)
            tokens_per_row = W_patches
        frame_ids = self._get_frame_pos(ids, H_patches, W_patches)
        ids = ids - tokens_per_frame * frame_ids
        return ids // tokens_per_row

    def separate_positions(self, ids, H_patches=None, W_patches=None):
        if H_patches is None or W_patches is None:
            tokens_per_frame = int(self.grid_size * self.grid_size)
            tokens_per_row = self.grid_size
        else:
            tokens_per_frame = int(H_patches * W_patches)
            tokens_per_row = W_patches
        frame_ids = self._get_frame_pos(ids, H_patches, W_patches)
        height_ids = self._get_height_pos(ids, H_patches, W_patches)
        width_ids = (ids - tokens_per_frame * frame_ids) - tokens_per_row * height_ids
        return frame_ids, height_ids, width_ids

    def __call__(self, x, mask=None, attn_mask=None, T=None, H_patches=None, W_patches=None):
        B, N, C = x.shape
        grid_depth = int(N // (self.grid_size * self.grid_size))

        # unflatten(-1, (3, num_heads, -1)).permute(2, 0, 3, 1, 4)
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1)
        qkv = qkv.transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, num_heads, N, head_dim]

        if mask is not None:
            mask = mx.repeat(mask[:, None, :], self.num_heads, axis=1)
            d_mask, h_mask, w_mask = self.separate_positions(mask, H_patches, W_patches)
        else:
            if T is None or H_patches is None or W_patches is None:
                mask = mx.arange(int(grid_depth * self.grid_size * self.grid_size))
            else:
                mask = mx.arange(int(T * H_patches * W_patches))
            d_mask, h_mask, w_mask = self.separate_positions(mask, H_patches, W_patches)

        s = 0
        # Rotate depth
        qd = rotate_queries_or_keys(q[..., s : s + self.d_dim], pos=d_mask)
        kd = rotate_queries_or_keys(k[..., s : s + self.d_dim], pos=d_mask)
        s += self.d_dim
        # Rotate height
        qh = rotate_queries_or_keys(q[..., s : s + self.h_dim], pos=h_mask)
        kh = rotate_queries_or_keys(k[..., s : s + self.h_dim], pos=h_mask)
        s += self.h_dim
        # Rotate width
        qw = rotate_queries_or_keys(q[..., s : s + self.w_dim], pos=w_mask)
        kw = rotate_queries_or_keys(k[..., s : s + self.w_dim], pos=w_mask)
        s += self.w_dim

        # Combine rotated dimensions (with unrotated tail if head_dim not fully covered)
        if s < self.head_dim:
            qr = q[..., s:]
            kr = k[..., s:]
            q = mx.concatenate([qd, qh, qw, qr], axis=-1)
            k = mx.concatenate([kd, kh, kw, kr], axis=-1)
        else:
            q = mx.concatenate([qd, qh, qw], axis=-1)
            k = mx.concatenate([kd, kh, kw], axis=-1)

        if self.use_sdpa:
            x = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        else:
            attn = (q @ mx.swapaxes(k, -2, -1)) * self.scale
            attn = mx.softmax(attn, axis=-1)
            x = attn @ v

        x = mx.swapaxes(x, 1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        use_sdpa=True,
        is_causal=False,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop_prob = proj_drop
        self.proj_drop = nn.Dropout(proj_drop)
        self.use_sdpa = use_sdpa
        self.is_causal = is_causal

    def __call__(self, x, mask=None, attn_mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, num_heads, N, head_dim]

        if self.use_sdpa:
            x = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        else:
            attn = (q @ mx.swapaxes(k, -2, -1)) * self.scale
            attn = mx.softmax(attn, axis=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = mx.swapaxes(x, 1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        wide_silu=True,
        norm_layer=nn.LayerNorm,
        use_sdpa=True,
        is_causal=False,
        grid_size=16,
        use_rope=False,
        **kwargs,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.use_rope = use_rope
        if use_rope:
            self.attn = RoPEAttention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                use_sdpa=use_sdpa,
                is_causal=is_causal,
                grid_size=grid_size,
                proj_drop=drop,
            )
        else:
            self.attn = Attention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                use_sdpa=use_sdpa,
                is_causal=is_causal,
                proj_drop=drop,
            )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        if act_layer is nn.SiLU:
            self.mlp = SwiGLUFFN(
                in_features=dim,
                hidden_features=mlp_hidden_dim,
                act_layer=act_layer,
                wide_silu=wide_silu,
                drop=drop,
            )
        else:
            self.mlp = MLP(
                in_features=dim,
                hidden_features=mlp_hidden_dim,
                act_layer=act_layer,
                drop=drop,
            )

    def __call__(self, x, mask=None, attn_mask=None, T=None, H_patches=None, W_patches=None):
        if self.use_rope:
            # self.attn is RoPEAttention under use_rope; ty unions to base Attention
            y = self.attn(self.norm1(x), mask=mask, attn_mask=attn_mask, T=T, H_patches=H_patches, W_patches=W_patches)  # ty: ignore[unknown-argument]
        else:
            y = self.attn(self.norm1(x), mask=mask, attn_mask=attn_mask)
        x = x + self.drop_path(y)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class CrossAttention(nn.Module):
    """Cross-attention with separate ``q`` and ``kv`` projection matrices.

    Attribute layout matches the SSv2 attentive-probe checkpoint keys:
    ``...xattn.q.weight`` and ``...xattn.kv.weight``.
    """

    def __init__(self, dim, num_heads=12, qkv_bias=False, use_sdpa=True):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, int(dim * 2), bias=qkv_bias)
        self.use_sdpa = use_sdpa

    def __call__(self, q, x):
        B, n, C = q.shape
        q = self.q(q).reshape(B, n, self.num_heads, C // self.num_heads)
        q = q.transpose(0, 2, 1, 3)  # (B, num_heads, n, head_dim)

        B, N, C = x.shape
        kv = self.kv(x).reshape(B, N, 2, self.num_heads, C // self.num_heads)
        kv = kv.transpose(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]  # (B, num_heads, N, head_dim)

        if self.use_sdpa:
            q = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        else:
            xattn = (q @ mx.swapaxes(k, -2, -1)) * self.scale
            xattn = mx.softmax(xattn, axis=-1)
            q = xattn @ v

        q = mx.swapaxes(q, 1, 2).reshape(B, n, C)
        return q


class CrossAttentionBlock(nn.Module):
    """Residual cross-attention block.

    Holds cross-attention as ``.xattn`` — matches upstream source and
    SSv2 probe checkpoint key prefix ``...xattn.*``.
    """

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.xattn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer)

    def __call__(self, q, x):
        y = self.xattn(q, self.norm1(x))
        q = q + y
        q = q + self.mlp(self.norm2(q))
        return q
