"""Reward interpretation for the seizure-control replication.

Chosen correction: -log(power) - positive stimulation cost. This preserves the
previous environment implementation. It is an explicit modeling choice, not a
verified author erratum to Eq. 9. Cost units/weight must be calibrated in reward
units. Negative costs and negative/non-finite measured powers are rejected.
"""
import math


def calculate_reward(smoothed_power, amplitude, ipi_seconds, cw, *, power_floor=1e-12):
    """Reward low power and penalize amplitude-squared times frequency.

    Zero power is floored only for the logarithm. No clipping of (power-cost)
    occurs: that would convert invalid log arguments into large rewards.
    With zero amplitude, ipi_seconds is unused (None is allowed).
    """
    if not math.isfinite(smoothed_power) or smoothed_power < 0:
        raise ValueError('smoothed_power must be finite and nonnegative')
    if not math.isfinite(amplitude) or amplitude < 0:
        raise ValueError('amplitude must be finite and nonnegative')
    if not math.isfinite(cw) or cw < 0:
        raise ValueError('cw must be finite and nonnegative')
    if not math.isfinite(power_floor) or power_floor <= 0:
        raise ValueError('power_floor must be finite and positive')
    if amplitude == 0:
        cost = 0.0
    else:
        if ipi_seconds is None or not math.isfinite(ipi_seconds) or ipi_seconds <= 0:
            raise ValueError('Stimulation interval must be finite and positive')
        cost = cw * amplitude**2 / ipi_seconds
    reward = -math.log(max(smoothed_power, power_floor)) - cost
    if not math.isfinite(reward):
        raise ValueError('Non-finite reward; check stimulation parameters')
    return reward
