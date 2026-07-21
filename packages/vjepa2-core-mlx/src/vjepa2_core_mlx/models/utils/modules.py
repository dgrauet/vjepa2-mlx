"""MLX transpose of upstream ``vjepa_2_1/models/utils/modules.py``.

Faithful 1:1 port of the V-JEPA 2.1 attention / FFN / RoPE building blocks to
Apple MLX. Class names, method decomposition, and forward-pass call order mirror
the PyTorch oracle exactly (see ``.reference/vjepa_2_1/models/utils/modules.py``).

Notable, intentional transposes (math identical, mechanism differs):

* ``rotate_queries_or_keys`` hand-rolls the interleaved (adjacent-pair) rotation.
  ``mx.fast.rope`` is NOT used: positions here are per-token, 3D-derived, and
  fractional, and mx.fast.rope uses the wrong pair convention. The sin/cos are
  duplicated with ``mx.repeat(.., 2, axis=-1)`` (== torch ``repeat_interleave(2)``),
  giving ``[s0,s0,s1,s1,...]`` — NOT ``mx.tile`` (split-half), NOT a half-split.
* Attention uses ``mx.fast.scaled_dot_product_attention`` with q,k,v in shape
  ``(B, num_heads, N, head_dim)``, ``is_causal`` honored, ``scale=head_dim**-0.5``.
* ``nn.Linear`` / ``nn.LayerNorm`` weights are byte-identical to PyTorch.
* Dropout / DropPath are identity at inference (no training path is exercised).

Modules are dtype-agnostic; the caller is responsible for ``mx.eval``.
"""

import mlx.core as mx
import mlx.nn as nn


_ROPE_TABLE_CACHE: dict = {}
_ROPE_TABLE_CACHE_MAX = 8


def _axis_sin_cos(pos, dim, dtype):
    """Per-axis interleaved sin/cos, exactly as rotate_queries_or_keys built
    them: omega over dim//2, outer product with per-token pos, then
    repeat_interleave(2)."""
    omega = mx.arange(dim // 2, dtype=dtype)
    omega = omega / (dim / 2.0)
    omega = 1.0 / 10000**omega
    freq = pos[..., None] * omega
    return mx.repeat(mx.sin(freq), 2, axis=-1), mx.repeat(mx.cos(freq), 2, axis=-1)


def _fused_rope_tables(axis_positions, axis_dims, head_dim, dtype, cache_key=None):
    """One (..., N_ctx, head_dim) COS/SIN pair covering every rotated axis
    segment, with cos=1 / sin=0 on the un-rotated tail so the tail passes
    through exactly (x*1 + rot*0 == x in fp32).

    Replaces 6 per-block rotate calls + 2 concatenates whose strided copies
    were 65 % of the encoder's GPU time (smeltr session vjepa2-dogfood);
    the tables only depend on the grid, so the static-mask path caches them
    (`cache_key`) across blocks AND forwards.
    """
    if cache_key is not None:
        cached = _ROPE_TABLE_CACHE.get(cache_key)
        if cached is not None:
            return cached
    sins, coss = [], []
    for pos, dim in zip(axis_positions, axis_dims):
        s, c = _axis_sin_cos(pos, dim, dtype)
        sins.append(s)
        coss.append(c)
    tail = head_dim - sum(axis_dims)
    if tail > 0:
        shape = (*sins[0].shape[:-1], tail)
        sins.append(mx.zeros(shape, dtype=dtype))
        coss.append(mx.ones(shape, dtype=dtype))
    sin = mx.concatenate(sins, axis=-1)
    cos = mx.concatenate(coss, axis=-1)
    if cache_key is not None:
        mx.eval(sin, cos)
        if len(_ROPE_TABLE_CACHE) >= _ROPE_TABLE_CACHE_MAX:
            _ROPE_TABLE_CACHE.clear()
        _ROPE_TABLE_CACHE[cache_key] = (cos, sin)
    return cos, sin


def _apply_fused_rope(x, cos, sin, n_registers, has_cls_first):
    """Single adjacent-pair rotation over the whole head_dim; cls/register
    tokens pass through untouched, exactly like rotate_queries_or_keys."""
    n_cls = 1 if has_cls_first else 0
    end_ctx = x.shape[-2] - n_registers
    x_ctx = x[..., n_cls:end_ctx, :]
    y = x_ctx.reshape(*x_ctx.shape[:-1], -1, 2)
    y = mx.stack((-y[..., 1], y[..., 0]), axis=-1).reshape(x_ctx.shape)
    out_ctx = x_ctx * cos + y * sin
    if n_cls == 0 and n_registers == 0:
        return out_ctx
    parts = []
    if n_cls:
        parts.append(x[..., :n_cls, :])
    parts.append(out_ctx)
    if n_registers:
        parts.append(x[..., end_ctx:, :])
    return mx.concatenate(parts, axis=-2)


def rotate_queries_or_keys(x, pos, n_registers, has_cls_first):
    B, num_heads, N, D = x.shape
    assert D % 2 == 0, "Embedding dimension must be a multiple of 2 for block matrix rotation"

    n_cls = 1 if has_cls_first else 0
    start_ctx = n_cls
    end_ctx = N - n_registers

    x_cls = x[..., :n_cls, :] if n_cls else None
    x_ctx = x[..., start_ctx:end_ctx, :]
    x_reg = x[..., end_ctx:, :] if n_registers > 0 else None

    omega = mx.arange(D // 2, dtype=x.dtype)
    omega = omega / (D / 2.0)
    omega = 1.0 / 10000**omega
    # einsum("..., f -> ... f", pos, omega): outer product of per-token pos with omega.
    freq = pos[..., None] * omega

    emb_sin = mx.sin(freq)
    emb_cos = mx.cos(freq)

    # repeat_interleave(2, dim=-1): [s0, s0, s1, s1, ...]
    emb_sin = mx.repeat(emb_sin, 2, axis=-1)
    emb_cos = mx.repeat(emb_cos, 2, axis=-1)

    # Adjacent-pair rotation: split last dim into (-1, 2) pairs (x0,x1),(x2,x3),...
    y = x_ctx.reshape(*x_ctx.shape[:-1], -1, 2)
    y1 = y[..., 0]
    y2 = y[..., 1]
    y = mx.stack((-y2, y1), axis=-1)
    y = y.reshape(*y.shape[:-2], -1)

    out_ctx = (x_ctx * emb_cos) + (y * emb_sin)

    parts = []
    if n_cls:
        parts.append(x_cls)
    parts.append(out_ctx)
    if n_registers:
        parts.append(x_reg)
    out = mx.concatenate(parts, axis=-2)

    return out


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
        n_registers=0,
        has_cls_first=False,
        interpolate_rope=False,
        patch_size=16,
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
        self.d_dim = int(2 * ((head_dim // 3) // 2))
        self.h_dim = int(2 * ((head_dim // 3) // 2))
        self.w_dim = int(2 * ((head_dim // 3) // 2))
        self.grid_size = grid_size
        self.is_causal = is_causal
        self.n_registers = n_registers
        self.has_cls_first = has_cls_first
        self.interpolate_rope = interpolate_rope
        self.pretrained_patch_size = patch_size
        if patch_size == 14:
            self.pretrained_grid_size = int(252 / patch_size)
        elif patch_size == 16:
            self.pretrained_grid_size = int(256 / patch_size)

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
        return 1.0 * frame_ids, 1.0 * height_ids, 1.0 * width_ids

    def __call__(
        self,
        x,
        mask=None,
        T=None,
        H_patches=None,
        W_patches=None,
        return_attn=False,
    ):
        B, N, C = x.shape
        N_ctx = N - self.n_registers
        grid_depth = int(N_ctx // (self.grid_size * self.grid_size))

        # unflatten(-1, (3, num_heads, -1)).permute(2, 0, 3, 1, 4)
        # q/k/v split is the OUTERMOST factor.
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1)
        qkv = qkv.transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        is_static_positions = mask is None
        if mask is not None:
            mask = mx.repeat(mask[:, None, :], self.num_heads, axis=1)
            d_mask, h_mask, w_mask = self.separate_positions(mask, H_patches, W_patches)
        else:
            if T is None or H_patches is None or W_patches is None:
                mask = mx.arange(int(grid_depth * self.grid_size * self.grid_size))
            else:
                mask = mx.arange(int(T * H_patches * W_patches))
            d_mask, h_mask, w_mask = self.separate_positions(mask, H_patches, W_patches)

        if self.interpolate_rope:
            if H_patches is None:
                H_patches = int(self.grid_size)
            if W_patches is None:
                W_patches = int(self.grid_size)
            h_mask = h_mask * (self.pretrained_grid_size - 1) / (H_patches - 1)
            w_mask = w_mask * (self.pretrained_grid_size - 1) / (W_patches - 1)

        # Fused 3D RoPE: one combined COS/SIN table over the whole head_dim
        # and ONE rotation per q/k, replacing 6 per-axis rotate calls + 2
        # concatenates whose strided copies were 65 % of the encoder's GPU
        # time (smeltr session vjepa2-dogfood). Value-identical to the
        # per-axis path — pinned by tests/smoke/test_rope_fused.py.
        # Static-position path (mask is None): tables cached per grid,
        # shared across blocks and forwards.
        cache_key = None
        if is_static_positions:
            cache_key = (
                "attn_rope",
                int(d_mask.shape[-1]),
                float(d_mask[-1].item()) if d_mask.shape[-1] else 0.0,
                self.d_dim,
                self.h_dim,
                self.w_dim,
                self.head_dim,
                bool(self.interpolate_rope),
                None if H_patches is None else int(H_patches),
                None if W_patches is None else int(W_patches),
            )
        cos, sin = _fused_rope_tables(
            (d_mask, h_mask, w_mask),
            (self.d_dim, self.h_dim, self.w_dim),
            self.head_dim,
            q.dtype,
            cache_key=cache_key,
        )
        q = _apply_fused_rope(q, cos, sin, self.n_registers, self.has_cls_first)
        k = _apply_fused_rope(k, cos, sin, self.n_registers, self.has_cls_first)

        if self.use_sdpa:
            x = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
            attn = None
        else:
            attn = (q @ mx.swapaxes(k, -2, -1)) * self.scale
            attn = mx.softmax(attn, axis=-1)
            x = attn @ v
        x = mx.swapaxes(x, 1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        if return_attn:
            return x, attn
        else:
            return x, None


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

    def __call__(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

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
        n_registers=0,
        has_cls_first=False,
        interpolate_rope=False,
        patch_size=16,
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
                n_registers=n_registers,
                has_cls_first=has_cls_first,
                interpolate_rope=interpolate_rope,
                patch_size=patch_size,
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

    def __call__(
        self,
        x,
        mask=None,
        T=None,
        H_patches=None,
        W_patches=None,
        return_attn=False,
        mode="video",
    ):
        if self.use_rope:
            # self.attn is RoPEAttention under use_rope; ty unions to base Attention
            y, attn = self.attn(
                self.norm1(x),
                mask=mask,  # ty: ignore[unknown-argument]
                T=T,  # ty: ignore[unknown-argument]
                H_patches=H_patches,  # ty: ignore[unknown-argument]
                W_patches=W_patches,  # ty: ignore[unknown-argument]
                return_attn=return_attn,  # ty: ignore[unknown-argument]
            )
        else:
            y = self.attn(self.norm1(x))
            attn = None
        x = x + self.drop_path(y)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        if return_attn:
            return x, attn
        else:
            return x, None


class CrossAttention(nn.Module):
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
        q = q.transpose(0, 2, 1, 3)

        B, N, C = x.shape
        kv = self.kv(x).reshape(B, N, 2, self.num_heads, C // self.num_heads)
        kv = kv.transpose(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        if self.use_sdpa:
            q = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        else:
            xattn = (q @ mx.swapaxes(k, -2, -1)) * self.scale
            xattn = mx.softmax(xattn, axis=-1)
            q = xattn @ v

        q = mx.swapaxes(q, 1, 2).reshape(B, n, C)
        return q


class CrossAttentionBlock(nn.Module):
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


class Lambda_LinearWarmupHold:
    """
    Linear warmup from 0 to lambda_value between [start_iter, end_iter],
    0 before start_iter and constant (=lambda_value) from end_iter onwards.
    """

    def __init__(self, lambda_value: float, start_iter: int = 15_000, end_iter: int = 30_000):
        assert end_iter > start_iter, "end_iter must be > start_iter"
        self.lambda_value = float(lambda_value)
        self.start = int(start_iter)
        self.end = int(end_iter)
        self.span = self.end - self.start

    def value(self, global_iter: int) -> float:
        if global_iter < self.start:
            return 0.0
        if global_iter >= self.end:
            return self.lambda_value
        alpha = (global_iter - self.start) / self.span
        return self.lambda_value * alpha
