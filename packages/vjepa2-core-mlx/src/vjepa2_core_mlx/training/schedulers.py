# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""MLX-adapted training schedulers.

Pure-function transpose of ``src/utils/schedulers.py`` from the upstream
reference.  The PyTorch originals mutate ``optimizer.param_groups`` on each
``.step()``; the MLX versions decouple from any optimizer.  Each schedule
exposes:

  * ``.value(step: int) -> float`` — return the scalar value for an
    arbitrary step index (zero-based, counting from before the first
    increment, i.e. step=1 corresponds to the state after the first
    upstream ``.step()`` call).
  * ``.step() -> float`` — advance internal counter and return the value;
    equivalent to one ``.step()`` call in the upstream optimizer-coupled API.

The math is identical to upstream, including the warmup boundary condition:
during warmup the upstream increments ``_step`` *before* computing
``progress``, so at ``_step == 1`` progress is ``1 / warmup_steps``, NOT 0.
``value(step)`` mirrors this: ``value(1)`` yields the first ramp value.

``momentum_schedule(ema0, ema1, total_steps)`` mirrors the generator used in
``app/vjepa_2_1/train.py``::

    ema[0] + i * (ema[1] - ema[0]) / (ipe * num_epochs * ipe_scale)

where ``total_steps = ipe * num_epochs * ipe_scale``.
"""

from __future__ import annotations

import math


class WarmupCosineSchedule:
    """Warmup-then-cosine LR schedule.

    Mirrors ``WarmupCosineSchedule`` from ``src/utils/schedulers.py``.
    Warmup: linear ramp from ``start_lr`` to ``ref_lr`` over ``warmup_steps``.
    Cosine: ``ref_lr`` → ``final_lr`` over the remaining ``T_max - warmup_steps``
    steps.
    """

    def __init__(
        self,
        warmup_steps: int,
        start_lr: float,
        ref_lr: float,
        T_max: int,
        final_lr: float = 0.0,
    ) -> None:
        self.start_lr = start_lr
        self.ref_lr = ref_lr
        self.final_lr = final_lr
        self.warmup_steps = warmup_steps
        self.T_max = T_max - warmup_steps
        self._step = 0.0

    def value(self, step: int) -> float:
        """Return the LR value for the given step index (1-based, as upstream)."""
        if step < self.warmup_steps:
            progress = float(step) / float(max(1, self.warmup_steps))
            return self.start_lr + progress * (self.ref_lr - self.start_lr)
        else:
            progress = float(step - self.warmup_steps) / float(max(1, self.T_max))
            return max(
                self.final_lr,
                self.final_lr + (self.ref_lr - self.final_lr) * 0.5 * (1.0 + math.cos(math.pi * progress)),
            )

    def step(self) -> float:
        """Advance internal counter and return the new LR."""
        self._step += 1
        return self.value(int(self._step))


class CosineWDSchedule:
    """Cosine weight-decay schedule.

    Mirrors ``CosineWDSchedule`` from ``src/utils/schedulers.py``.
    Cosine: ``ref_wd`` → ``final_wd`` over ``T_max`` steps.
    """

    def __init__(
        self,
        ref_wd: float,
        T_max: int,
        final_wd: float = 0.0,
    ) -> None:
        self.ref_wd = ref_wd
        self.final_wd = final_wd
        self.T_max = T_max
        self._step = 0.0

    def value(self, step: int) -> float:
        """Return the WD value for the given step index (1-based, as upstream)."""
        progress = step / self.T_max
        new_wd = self.final_wd + (self.ref_wd - self.final_wd) * 0.5 * (1.0 + math.cos(math.pi * progress))
        if self.final_wd <= self.ref_wd:
            return max(self.final_wd, new_wd)
        else:
            return min(self.final_wd, new_wd)

    def step(self) -> float:
        """Advance internal counter and return the new WD."""
        self._step += 1
        return self.value(int(self._step))


class WSDSchedule:
    """Warmup-Stable-Decay (WSD) LR schedule.

    Mirrors ``WSDSchedule`` from ``src/utils/schedulers.py``.
    Warmup: linear ramp from ``start_lr`` to ``ref_lr`` over ``warmup_steps``.
    Stable: hold ``ref_lr`` for ``T_max - warmup_steps - anneal_steps`` steps.
    Decay: linear decay from ``ref_lr`` to ``final_lr`` over ``anneal_steps``.
    """

    def __init__(
        self,
        warmup_steps: int,
        anneal_steps: int,
        T_max: int,
        start_lr: float,
        ref_lr: float,
        final_lr: float = 0.0,
    ) -> None:
        self.start_lr = start_lr
        self.ref_lr = ref_lr
        self.final_lr = final_lr
        self.anneal_steps = anneal_steps
        self.warmup_steps = warmup_steps
        self.T_max = T_max - warmup_steps - anneal_steps
        self._step = 0.0

    def value(self, step: int) -> float:
        """Return the LR value for the given step index (1-based, as upstream)."""
        if step < self.warmup_steps:
            progress = float(step) / float(max(1, self.warmup_steps))
            return self.start_lr + progress * (self.ref_lr - self.start_lr)
        elif step < self.T_max + self.warmup_steps:
            return self.ref_lr
        else:
            _step = step - (self.T_max + self.warmup_steps)
            progress = float(_step) / float(max(1, self.anneal_steps))
            return self.ref_lr + progress * (self.final_lr - self.ref_lr)

    def step(self) -> float:
        """Advance internal counter and return the new LR."""
        self._step += 1
        return self.value(int(self._step))


def momentum_schedule(ema0: float, ema1: float, total_steps: int):
    """Linear momentum schedule matching upstream ``app/vjepa_2_1/train.py``.

    The upstream generator is::

        ema[0] + i * (ema[1] - ema[0]) / (ipe * num_epochs * ipe_scale)
        for i in range(int(ipe * num_epochs) + 1)

    where ``total_steps = ipe * num_epochs * ipe_scale``.

    Returns a function ``m(step) -> float`` where step is 0-based (matching
    the generator index ``i``).
    """

    def _value(step: int) -> float:
        return ema0 + step * (ema1 - ema0) / total_steps

    return _value
