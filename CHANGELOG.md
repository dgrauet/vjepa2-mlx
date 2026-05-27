# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Per-block parity tests locking every transformer block of the 2.1 encoder,
  2.1 predictor, and 2.0 SSv2 encoder individually against the PyTorch reference.
- intendant governance: CI workflow, pre-commit hooks, release-please, ADRs.

## [0.1.0]

### Added

- Pure MLX port of V-JEPA 2.1 and 2.0 image/video models for Apple Silicon.
- 2.1 ViT encoder, 2.1 predictor (world-model), eval preprocessor.
- 2.0 ViT encoder and attentive-probe classifiers (SSv2/Diving48/EK100).
- Full JEPA training stack: schedulers, loss, EMA, 3D masking, video data
  pipeline, and distributed training via `mx.distributed`.
- Parity-locked against the upstream PyTorch reference at every layer.
