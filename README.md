# vjepa2-mlx

Pure [MLX](https://github.com/ml-explore/mlx) port of **V-JEPA 2.1** image/video
encoders for inference on Apple Silicon.

> Port of [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2)
> (`app/vjepa_2_1/`), MIT-licensed. Original weights © Meta Platforms, Inc.

## Status

🚧 **Pre-alpha — scaffolding in progress.** Target first: **ViT-L** RoPE encoder
(embed_dim 1024, 24 layers, 16 heads, patch 16).

| Component | State |
|---|---|
| 3D RoPE attention (`models/utils/modules.py`) | ✅ ported, fp32 parity-locked |
| Multimodal tokenizer (`models/utils/patch_embed.py`) | ✅ ported, fp32 parity-locked |
| ViT encoder shell (`models/vision_transformer.py`) | ✅ ported, **fp32 parity-locked** (max_abs 3.6e-6) |
| Weight loading (`utils/weights.py`) | ✅ `from_pretrained` + torch.hub `.pt` loader |
| Weight conversion (mlx-forge recipe) | ✅ `vjepa2-vit-l-rope` (300/300 keys, round-trip OK) |
| Real-weight golden features + quant | pending (needs Meta torch.hub checkpoint URL) |

Tests: **14/14 green** (8 unit + encoder parity + 5 smoke). Run with
`PYTHONPATH=packages/vjepa2-core-mlx/src python3 -m pytest tests/ -q`.

Encoder fp32 parity vs upstream PyTorch: **max_abs 3.6e-6** (global + dense
hierarchical), full 12-layer path. The conversion recipe lives in the shared
`mlx-forge` tool (`recipes/vjepa2_vit_l_rope.py`), per house convention.

## Layout

```
packages/vjepa2-core-mlx/src/vjepa2_core_mlx/
├── models/
│   ├── vision_transformer.py     # VisionTransformer encoder + vit_large_rope()
│   └── utils/
│       ├── modules.py            # rotate_queries_or_keys, RoPEAttention, Block, MLP
│       ├── patch_embed.py        # PatchEmbed (2D), PatchEmbed3D (conv 16x16x2)
│       └── pos_embs.py           # sinusoidal pos embeds (non-RoPE path)
└── utils/weights.py              # HF / torch.hub checkpoint loading
tests/{parity,smoke}/
```

File paths and class names mirror upstream 1:1 (isomorphic port — see `INTERFACE.md`).

## Quick start

_TODO once parity is green._

## License

MIT (see `LICENSE`). Preserves Meta's upstream MIT license.
