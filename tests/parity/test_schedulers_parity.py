# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Parity tests: upstream PyTorch schedulers vs MLX pure-function ports.

Drives each upstream schedule by wrapping a dummy SGD optimizer, stepping
through N iterations, recording the optimizer-side values, then comparing
against the MLX ``.value(step)`` and ``.step()`` APIs.

Tolerance: fp64 pure-math vs fp64 pure-math -> max_abs < 1e-6.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parity
def test_warmup_cosine_schedule_parity():
    from src.utils.schedulers import WarmupCosineSchedule as PT_WCS  # ty: ignore[unresolved-import]  # via .reference

    from vjepa2_core_mlx.training.schedulers import WarmupCosineSchedule as MX_WCS

    N = 100
    warmup_steps = 10
    start_lr = 1e-6
    ref_lr = 1e-3
    T_max = N
    final_lr = 1e-5

    # --- upstream (optimizer-coupled) ---
    dummy_param = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([dummy_param], lr=0.1)
    pt_sched = PT_WCS(opt, warmup_steps=warmup_steps, start_lr=start_lr, ref_lr=ref_lr, T_max=T_max, final_lr=final_lr)
    pt_values = []
    for _ in range(N):
        pt_sched.step()
        pt_values.append(opt.param_groups[0]["lr"])
    pt_arr = np.array(pt_values)

    # --- MLX (pure function), via .value(step) ---
    mx_sched = MX_WCS(warmup_steps=warmup_steps, start_lr=start_lr, ref_lr=ref_lr, T_max=T_max, final_lr=final_lr)
    mx_value_arr = np.array([mx_sched.value(s) for s in range(1, N + 1)])

    # --- MLX, via .step() ---
    mx_sched2 = MX_WCS(warmup_steps=warmup_steps, start_lr=start_lr, ref_lr=ref_lr, T_max=T_max, final_lr=final_lr)
    mx_step_arr = np.array([mx_sched2.step() for _ in range(N)])

    max_abs_value = float(np.max(np.abs(pt_arr - mx_value_arr)))
    max_abs_step = float(np.max(np.abs(pt_arr - mx_step_arr)))

    assert max_abs_value < 1e-6, f"WarmupCosineSchedule .value(): max_abs={max_abs_value}"
    assert max_abs_step < 1e-6, f"WarmupCosineSchedule .step(): max_abs={max_abs_step}"


@pytest.mark.parity
def test_cosine_wd_schedule_parity():
    from src.utils.schedulers import CosineWDSchedule as PT_CWD  # ty: ignore[unresolved-import]  # via .reference

    from vjepa2_core_mlx.training.schedulers import CosineWDSchedule as MX_CWD

    N = 100
    ref_wd = 0.04
    final_wd = 0.0
    T_max = N

    # --- upstream ---
    dummy_param = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([dummy_param], lr=0.1, weight_decay=0.0)
    pt_sched = PT_CWD(opt, ref_wd=ref_wd, T_max=T_max, final_wd=final_wd)
    pt_values = []
    for _ in range(N):
        pt_sched.step()
        pt_values.append(opt.param_groups[0]["weight_decay"])
    pt_arr = np.array(pt_values)

    # --- MLX via .value(step) ---
    mx_sched = MX_CWD(ref_wd=ref_wd, T_max=T_max, final_wd=final_wd)
    mx_value_arr = np.array([mx_sched.value(s) for s in range(1, N + 1)])

    # --- MLX via .step() ---
    mx_sched2 = MX_CWD(ref_wd=ref_wd, T_max=T_max, final_wd=final_wd)
    mx_step_arr = np.array([mx_sched2.step() for _ in range(N)])

    max_abs_value = float(np.max(np.abs(pt_arr - mx_value_arr)))
    max_abs_step = float(np.max(np.abs(pt_arr - mx_step_arr)))

    assert max_abs_value < 1e-6, f"CosineWDSchedule .value(): max_abs={max_abs_value}"
    assert max_abs_step < 1e-6, f"CosineWDSchedule .step(): max_abs={max_abs_step}"


@pytest.mark.parity
def test_wsd_schedule_parity():
    from src.utils.schedulers import WSDSchedule as PT_WSD  # ty: ignore[unresolved-import]  # via .reference

    from vjepa2_core_mlx.training.schedulers import WSDSchedule as MX_WSD

    N = 100
    warmup_steps = 10
    anneal_steps = 20
    T_max = N
    start_lr = 1e-6
    ref_lr = 1e-3
    final_lr = 1e-5

    # --- upstream ---
    dummy_param = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([dummy_param], lr=0.1)
    pt_sched = PT_WSD(
        opt,
        warmup_steps=warmup_steps,
        anneal_steps=anneal_steps,
        T_max=T_max,
        start_lr=start_lr,
        ref_lr=ref_lr,
        final_lr=final_lr,
    )
    pt_values = []
    for _ in range(N):
        pt_sched.step()
        pt_values.append(opt.param_groups[0]["lr"])
    pt_arr = np.array(pt_values)

    # --- MLX via .value(step) ---
    mx_sched = MX_WSD(
        warmup_steps=warmup_steps,
        anneal_steps=anneal_steps,
        T_max=T_max,
        start_lr=start_lr,
        ref_lr=ref_lr,
        final_lr=final_lr,
    )
    mx_value_arr = np.array([mx_sched.value(s) for s in range(1, N + 1)])

    # --- MLX via .step() ---
    mx_sched2 = MX_WSD(
        warmup_steps=warmup_steps,
        anneal_steps=anneal_steps,
        T_max=T_max,
        start_lr=start_lr,
        ref_lr=ref_lr,
        final_lr=final_lr,
    )
    mx_step_arr = np.array([mx_sched2.step() for _ in range(N)])

    max_abs_value = float(np.max(np.abs(pt_arr - mx_value_arr)))
    max_abs_step = float(np.max(np.abs(pt_arr - mx_step_arr)))

    assert max_abs_value < 1e-6, f"WSDSchedule .value(): max_abs={max_abs_value}"
    assert max_abs_step < 1e-6, f"WSDSchedule .step(): max_abs={max_abs_step}"


@pytest.mark.parity
def test_momentum_schedule_parity():
    """Linear momentum schedule matches the upstream generator expression."""
    from vjepa2_core_mlx.training.schedulers import momentum_schedule

    ema0 = 0.996
    ema1 = 1.0
    # Simulate: ipe=10, num_epochs=30, ipe_scale=1.0 -> total_steps=300
    total_steps = 300
    N = total_steps + 1  # range(int(ipe*num_epochs) + 1)

    # Upstream generator (pure Python, no torch needed)
    upstream = [ema0 + i * (ema1 - ema0) / total_steps for i in range(N)]

    m = momentum_schedule(ema0, ema1, total_steps)
    mlx_vals = [m(i) for i in range(N)]

    upstream_arr = np.array(upstream)
    mlx_arr = np.array(mlx_vals)

    max_abs = float(np.max(np.abs(upstream_arr - mlx_arr)))
    assert max_abs < 1e-12, f"momentum_schedule max_abs={max_abs}"
