# vjepa2-mlx — Port Interface Contract

**This file is the shared contract for the parallel port effort.** Every agent
ports ONE upstream file into MLX and must conform to the signatures below so the
pieces integrate without rework. Do not edit files you do not own.

## Golden rule (from the `mlx-porting` skill)

A port is a **transpose**, not a redesign. Mirror upstream file paths, class
names, method decomposition, and forward-pass call order **1:1**. The PyTorch
reference under `.reference/vjepa_2_1/` is the oracle — read the exact bytes
there, do not paraphrase from memory. Match first; optimize never (during the
port). If something looks redundant upstream, keep it.

## Target config (ViT-L RoPE) — the only config we port first

`embed_dim=1024, depth=24, num_heads=16, patch_size=16, qkv_bias=True,
mlp_ratio=4, norm_layer=LayerNorm(eps=1e-6), use_rope=True`.
Derived: `head_dim = 1024 // 16 = 64`. ViT-L uses `cls_token=None`,
`n_registers=0`, `has_cls_first=False` → **all tokens are rotated, no CLS/register
exclusion to handle** for current checkpoints (keep the params for fidelity, but
the slicing degenerates to the full sequence).

## MLX conventions (apply everywhere)

- **Framework:** `import mlx.core as mx`, `import mlx.nn as nn`. Build modules as `nn.Module`.
- **Linear / LayerNorm / Embedding:** identical weight layout to PyTorch — no transpose.
- **Conv weights:** PyTorch `(O, I, *K)` → MLX `(O, *K, I)`, and MLX conv input is
  **channels-last**. The conversion recipe handles the weight transpose; module
  code must accept channels-last conv inputs. Use `mlx_arsenal.layout.convert_conv_weights`
  / `PatchEmbed2d` / `PatchEmbed3d` where byte-identical (diff first — do NOT assume
  arsenal matches upstream's `flatten(2).transpose(1,2)` output ordering).
- **Attention:** use `mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim**-0.5)`,
  `is_causal=False`. q,k,v shape `(B, num_heads, N, head_dim)`.
- **RoPE: hand-roll it. Do NOT use `mx.fast.rope`.** (Reasons in the trap list —
  positions are per-token, 3D-derived, and fractional; mx.fast.rope only takes a
  scalar integer offset and the wrong pair convention.)
- **Lazy eval:** do not insert `mx.eval` inside module forward; the caller handles it.
- **Dtype:** write modules dtype-agnostic; parity runs in fp32.

## The four RoPE traps (verbatim upstream — get these exactly right)

From `.reference/vjepa_2_1/models/utils/modules.py`:

1. **Interleaved (adjacent-pair) rotation, NOT split-half.**
   ```python
   omega = arange(D//2); omega /= D/2.0; omega = 1.0 / 10000**omega
   freq = einsum("..., f -> ... f", pos, omega)          # pos is per-token
   emb_sin = freq.sin().repeat_interleave(2, dim=-1)     # [s0,s0,s1,s1,...]
   emb_cos = freq.cos().repeat_interleave(2, dim=-1)
   y = x.unflatten(-1, (-1, 2)); y1, y2 = y.unbind(-1)   # adjacent pairs (x0,x1),(x2,x3)
   y = stack((-y2, y1), -1).flatten(-2)
   out = x * emb_cos + y * emb_sin
   ```
   MLX `repeat_interleave(2)` = `mx.repeat(a, 2, axis=-1)` (NOT `mx.tile`).
2. **Per-axis head_dim split with floor-to-even + UNROTATED remainder.**
   `d_dim = h_dim = w_dim = 2*((head_dim//3)//2)`. For head_dim=64 → 20/20/20,
   leaving **4 tail dims passed through unrotated**: `cat([qd, qh, qw, qr])`.
3. **QKV reshape nesting `(3, num_heads, head_dim)`:**
   `qkv(x).unflatten(-1, (3, num_heads, -1)).permute(2,0,3,1,4)` → q,k,v each
   `(B, num_heads, N, head_dim)`. The q/k/v split is the OUTERMOST factor.
4. **Position ids** from `arange(T*H*W)` (frame-major, then row-major):
   `frame = ids // (H*W)`; `height = (ids - H*W*frame) // W`; `width = remainder`.
   `interpolate_rope` scales **height & width only** by `(grid_pretrained-1)/(N-1)`
   with `grid_pretrained = 256/16 = 16`; temporal axis is never interpolated.

## File ownership & required public signatures

### Agent A — `models/utils/modules.py`
Port the whole file. Required public API (same names as upstream):

```python
def rotate_queries_or_keys(x: mx.array, pos: mx.array, n_registers: int, has_cls_first: bool) -> mx.array
class DropPath(nn.Module)        # identity at inference (drop_prob ignored)
class MLP(nn.Module)             # fc1 -> GELU -> fc2
class SwiGLUFFN(nn.Module)       # fc1/fc2 -> SiLU gate -> fc3  (port for fidelity even if ViT-L uses MLP)
class Attention(nn.Module)       # non-RoPE attention (port for fidelity)
class RoPEAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None,
                 use_sdpa=True, grid_size=14, is_causal=False, n_registers=0,
                 has_cls_first=False, interpolate_rope=False, patch_size=16): ...
    def separate_positions(self, ids, H_patches=None, W_patches=None) -> tuple  # (frame, height, width) floats
    def forward(self, x, mask=None, T=None, H_patches=None, W_patches=None, return_attn=False) -> tuple[mx.array, mx.array | None]
class Block(nn.Module):          # norm1 -> attn -> residual; norm2 -> mlp -> residual
    def forward(self, x, mask=None, T=None, H_patches=None, W_patches=None, return_attn=False) -> mx.array | tuple
class CrossAttention(nn.Module)  # port for fidelity
class CrossAttentionBlock(nn.Module)
```
Weights `qkv`, `proj` are `nn.Linear`; `RoPEAttention.scale = head_dim**-0.5`.
v is never rotated. After per-axis rotation, recombine `cat([qd,qh,qw,(qr)])`.

### Agent B — `models/utils/patch_embed.py`
Port the whole file. Required public API:

```python
class PatchEmbed(nn.Module):    # 2D: nn.Conv2d(in_chans, embed_dim, k=patch_size, s=patch_size)
    def __init__(self, patch_size=16, in_chans=3, embed_dim=768): ...
    def forward(self, x) -> mx.array            # out: (B, N, embed_dim)
class PatchEmbed3D(nn.Module):  # video: Conv3d(in, embed, k=(tubelet,patch,patch), s=same)
    def __init__(self, patch_size=16, tubelet_size=2, in_chans=3, embed_dim=768): ...
    def forward(self, x, **kwargs) -> mx.array  # out: (B, N, embed_dim)
class AudioPatchEmbed(nn.Module)  # port for fidelity
```
Upstream takes `(B,C,H,W)` / `(B,C,T,H,W)` then `proj(x).flatten(2).transpose(1,2)`
→ `(B, N, embed_dim)`. In MLX, conv is channels-last: accept the input already in
the layout the encoder will provide (document which you chose at the top of the
file). Preserve the exact output token ordering — it must match upstream's
`flatten(2).transpose(1,2)` so RoPE position ids line up. NOTE: the per-modality
selection and the learnable `img_mod_embed`/`video_mod_embed` tokens live in
`vision_transformer.py` (NOT your file) — do not add them here.

### Agent C — `tests/parity/` scaffolding (owns tests/ only)
`tests/parity/_helpers.py` already exists (copied from the skill). Write three
parity test files that import from the contract paths above and assert PT↔MLX
`max_abs` within thresholds. Tests must `pytest.importorskip("torch")` and inject
identical numpy inputs/positions on both sides (MLX RNG is not torch-compatible):
- `test_rope_parity.py` — `rotate_queries_or_keys` alone (random x, explicit float `pos`),
  AND a guard asserting the result DIFFERS from a split-half rotation (catches trap #1).
- `test_rope_attention_parity.py` — full `RoPEAttention.forward` at the ViT-L config
  (head_dim=64 → 20/20/20 split, 4 tail dims), small grid e.g. T=2,H=4,W=4.
- `test_patch_embed_parity.py` — `PatchEmbed` and `PatchEmbed3D` output vs upstream.
Use upstream classes from `.reference/vjepa_2_1/...` as the PT side by importing
the file directly (add `.reference` to sys.path in a conftest fixture).

## Parity thresholds (fp32 here, not fp16)
- single function / layer: `max_abs < 1e-5` ideal, `< 1e-4` acceptable.
- `RoPEAttention.forward`: `< 5e-5`.
- Anything `> 1e-2` is a port bug, not numerical drift — isolate, do not relax.

## Out of scope for this wave (the lead integrates these after)
`vision_transformer.py` encoder shell (depends on A+B; owns modality embeds +
hierarchical multi-level concat), `utils/weights.py`, and the mlx-forge
conversion recipe (delegated to the `mlx-recipe` skill).
