"""Learn a token-wise signed correction before the final coda of three-pass v3."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import mlx.core as mx
import mlx.nn as nn

from looped_qwen38 import LoopedQwen38


class PassTrajectoryGate(nn.Module):
    """Use the agreement and relative size of successive core updates per token."""

    FORMAT = "loopedqwen.pass_trajectory.v1"
    MAX_COEFFICIENT = 0.5

    def __init__(self, scalar_only: bool = False):
        super().__init__()
        self.weight = mx.zeros((3,), dtype=mx.float32)
        self.scalar_only = scalar_only
        self.enabled = True

    def coefficient(self, core_outs):
        """Return the signed final-pass multiplier, broadcastable to each token."""
        if not self.enabled or len(core_outs) != 3:
            return mx.array(0., dtype=mx.float32)
        axis = dict(axis=-1, keepdims=True)
        score = self.weight[0]
        if not self.scalar_only:
            first, second, last = (h.astype(mx.float32) for h in core_outs)
            d1 = second - first
            d2 = last - second
            n1 = mx.sqrt(mx.maximum(mx.mean(d1 * d1, **axis), 1e-12))
            n2 = mx.sqrt(mx.maximum(mx.mean(d2 * d2, **axis), 1e-12))
            alignment = mx.clip(mx.mean(d1 * d2, **axis) / (n1 * n2), -1, 1)
            relative_scale = (n2 - n1) / (n2 + n1)
            score = score + self.weight[1] * alignment + self.weight[2] * relative_scale
        return self.MAX_COEFFICIENT * mx.tanh(score)

    def __call__(self, core_outs):
        final = core_outs[-1]
        if not self.enabled or len(core_outs) != 3:
            return final
        axis = dict(axis=-1, keepdims=True)
        last = final.astype(mx.float32)
        d2 = last - core_outs[-2].astype(mx.float32)
        step = self.coefficient(core_outs) * d2
        corrected = last + step

        # Express (new_rms - old_rms) through the actual perturbation. At init
        # this gives a literal zero with a live derivative in FP32 and BF16.
        new_energy = mx.mean(corrected * corrected, **axis)
        old_energy = mx.mean(last * last, **axis)
        new_rms = mx.sqrt(mx.maximum(new_energy, 1e-24))
        old_rms = mx.sqrt(mx.maximum(old_energy, 1e-24))
        energy_change = mx.mean(step * (corrected + last), **axis)
        correction = energy_change / (new_rms * (new_rms + old_rms))
        scaled = corrected - corrected * correction
        # When extrapolation exactly cancels a nonzero state, its direction is
        # undefined. Keep the author's state rather than erase the coda input.
        scaled = mx.where((new_energy > 1e-24) & (old_energy > 1e-24), scaled, last)
        return scaled.astype(final.dtype)

    def save(self, path):
        path = Path(path)
        values = self.weight.tolist()
        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            raise ValueError("Expected three finite trajectory weights")
        data = {"format": self.FORMAT, "weight": values, "scalar_only": self.scalar_only}
        out = NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False)
        temp_path = Path(out.name)
        try:
            with out:
                json.dump(data, out, allow_nan=False, indent=2)
                out.write("\n")
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != cls.FORMAT:
            raise ValueError("Unknown pass trajectory checkpoint format")
        values = data.get("weight")
        if (type(data.get("scalar_only")) is not bool or not isinstance(values, list)
                or len(values) != 3 or any(type(v) not in (int, float)
                                          or not math.isfinite(v) or abs(v) > 3.40282346e38
                                          for v in values)):
            raise ValueError("Expected scalar_only and three finite FP32 weights")
        gate = cls(scalar_only=data["scalar_only"])
        gate.weight = mx.array(values, dtype=mx.float32)
        return gate


class PassTrajectoryQwen(LoopedQwen38):
    def trainable_parameters(self):
        # Frozen lists of arrays can leave {} placeholders in MLX's parameter
        # tree. Its gradient updater expects an array at every list position.
        return {"pass_trajectory": self.pass_trajectory.trainable_parameters()}

    def _apply_loop_cd(self, core_outs, *, thinking=None):
        if self.pass_trajectory.enabled and len(core_outs) == 3:
            return self.pass_trajectory(core_outs)
        return super()._apply_loop_cd(core_outs, thinking=thinking)

    def _deep_supervision_input(self, core_outs, p):
        if p == 2 and len(core_outs) == 3:
            return self.pass_trajectory(core_outs)
        return super()._deep_supervision_input(core_outs, p)


def attach_pass_trajectory(model: LoopedQwen38, gate: PassTrajectoryGate | None = None):
    """Install after strict author adapter loading. Only the new gate stays trainable."""
    if type(model) not in (LoopedQwen38, PassTrajectoryQwen):
        raise TypeError("Expected LoopedQwen38 or a trajectory model")
    if model.cfg.loop_cd_omega != 0:
        raise ValueError("Pass trajectory requires an author baseline with loop_cd_omega=0")
    if gate is not None and not isinstance(gate, PassTrajectoryGate):
        raise TypeError("Expected a PassTrajectoryGate")
    if type(model) is LoopedQwen38:
        model.freeze()
        object.__setattr__(model, "__class__", PassTrajectoryQwen)
        model.pass_trajectory = gate if gate is not None else PassTrajectoryGate()
    elif gate is not None:
        model.pass_trajectory = gate
    return model.pass_trajectory


def save_pass_trajectory(model: PassTrajectoryQwen, path):
    model.pass_trajectory.save(path)


def load_pass_trajectory(model: LoopedQwen38, path):
    return attach_pass_trajectory(model, PassTrajectoryGate.load(path))
