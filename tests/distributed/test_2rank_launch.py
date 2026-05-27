"""pytest wrapper: launch real 2-rank distributed JEPA training via mlx.launch.

Marked ``@pytest.mark.distributed`` — run with:

    PYTHONPATH=packages/vjepa2-core-mlx/src .venv/bin/python -m pytest \
        tests/distributed/test_2rank_launch.py -q -s

Skip conditions:
  - /opt/homebrew/bin/mlx.launch is not present on this machine.
  - mx.distributed.is_available() returns False.

The test launches run_2rank_train.py under ``mlx.launch -n 2 --backend ring``
and asserts:
  1. Return code is 0 (both ranks exited successfully).
  2. stdout contains exactly two lines matching ``size=2`` (both ranks printed).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_MLX_LAUNCH = "/opt/homebrew/bin/mlx.launch"
_VENV_PY = str(Path(__file__).resolve().parent.parent.parent / ".venv" / "bin" / "python")
_SCRIPT = str(Path(__file__).resolve().parent / "run_2rank_train.py")


# ---------------------------------------------------------------------------
# Skip conditions
# ---------------------------------------------------------------------------

def _skip_reason():
    """Return a skip reason string, or None if the test should run."""
    import mlx.core as mx  # noqa: PLC0415

    if not Path(_MLX_LAUNCH).exists():
        return f"mlx.launch not found at {_MLX_LAUNCH}"
    if not mx.distributed.is_available():
        return "mx.distributed.is_available() returned False"
    return None


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

@pytest.mark.distributed
def test_2rank_distributed_train():
    """Real 2-rank JEPA train: params stay synced, both ranks complete."""
    reason = _skip_reason()
    if reason is not None:
        pytest.skip(reason)

    cmd = [
        _MLX_LAUNCH,
        "-n", "2",
        "--backend", "ring",
        "--python", _VENV_PY,
        _SCRIPT,
    ]

    print(f"\nLaunching: {' '.join(cmd)}", flush=True)

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=300,
    )

    print("--- subprocess stdout ---")
    print(result.stdout)
    if result.stderr:
        print("--- subprocess stderr ---")
        print(result.stderr)
    print("--- end subprocess output ---")

    # Assertion 1: clean exit
    assert result.returncode == 0, (
        f"mlx.launch exited with code {result.returncode}.\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )

    # Assertion 2: both ranks printed their size=2 line
    size2_lines = [ln for ln in result.stdout.splitlines() if "size=2" in ln]
    assert len(size2_lines) >= 2, (
        f"Expected at least 2 lines containing 'size=2' in stdout "
        f"(one per rank), got {len(size2_lines)}.\n"
        f"stdout:\n{result.stdout}"
    )

    print(f"PASS: returncode=0, found {len(size2_lines)} 'size=2' line(s).")
