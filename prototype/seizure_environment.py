"""Seconds-based, compiled execution of the project's NagarajEpileptor equations.

This deliberately leaves the legacy TVB/millisecond demonstration unchanged.
Model-equation corrections already present in epileptor.py are retained. This
is a documented reproduction attempt, not an exact replication of all figures.
"""
from dataclasses import dataclass
import math

import numpy as np
from numba import njit
from scipy.signal import lfilter, sosfilt, sosfilt_zi

from prototype.features import ButterFilter
from prototype.reward import calculate_reward


@njit(cache=True, inline='always')
def derivative_values(x1, y1, z, x2, y2, u, tau0):
    f1 = x1**3 - 3*x1**2 if x1 < 0 else (x2 - 0.6*(z-4)**2)*x1
    f2 = 0.0 if x2 < -0.25 else 6*(x2+0.25)
    h = 2.0 + 10.0 / (1.0 + math.exp(min(700.0, max(-700.0, (-x1-0.5)/0.1))))
    return ((y1-f1-z+3.1)/0.005, (1-5*x1*x1-y1)/0.005,
                     (h-z)/tau0,
                     (-y2+x2-x2**3+0.45+1.8*u-0.3*(z-3.5))/0.005,
                     (-y2+f2)/0.01, -0.01*(u-0.1*x1))


@njit(cache=True)
def derivative(state, tau0):
    """Same derivatives as NagarajEpileptor.dfun, seconds as time unit."""
    return np.array(derivative_values(state[0], state[1], state[2],
                                     state[3], state[4], state[5], tau0))


@njit(cache=True)
def integrate_window(state, tau0, dt, frequency, amplitude, phase, noise, noise_sd):
    """Substepped Euler drift with additive noise on the 1-ms output grid.

    Pulse width is 1 ms, so the z drive during a pulse is amplitude/0.001.
    This makes amplitude the z displacement used in the paper's pulse relation.
    A phase accumulator carries fractional pulse spacing across decision windows.
    """
    n = noise.shape[0]
    lfp, x1_trace, z_trace = np.empty(n), np.empty(n), np.empty(n)
    count = 0
    x1, y1, z, x2, y2, u = state
    substeps = round(0.001 / dt)
    for index in range(n):
        pulse = False
        if frequency > 0:
            phase += frequency * 0.001
            if phase >= 1 - 1e-10:
                pulse = True
                phase -= 1
                count += 1
        for _ in range(substeps):
            a, b, c, d, e, f = derivative_values(x1, y1, z, x2, y2, u, tau0)
            x1 += dt*a
            y1 += dt*b
            z += dt*c + (amplitude / substeps if pulse else 0.0)
            x2 += dt*d
            y2 += dt*e
            u += dt*f
        x2 += noise_sd * math.sqrt(0.001) * noise[index, 0]
        y2 += noise_sd * math.sqrt(0.001) * noise[index, 1]
        lfp[index] = -x1 + x2
        x1_trace[index], z_trace[index] = x1, z
        if not math.isfinite(x1 + y1 + z + x2 + y2 + u):
            raise RuntimeError('Non-finite Epileptor trajectory')
    return np.array([x1, y1, z, x2, y2, u]), lfp, x1_trace, z_trace, phase, count


def filter_block(filt, values):
    if filt.zi is None:
        filt.zi = sosfilt_zi(filt.sos) * values[0]
    result, filt.zi = sosfilt(filt.sos, values, zi=filt.zi)
    return result


@dataclass
class SeizureConfig:
    tau0: float = 800.0
    dt_s: float = 0.0001
    decision_s: float = 15.0
    pulse_amplitude: float = 1.09e-3
    noise_sd: float = 1e-3
    power_tau_s: float = 1 / (2 * math.pi * 0.02)
    # Weight is explicit and chosen for corrected reward units, not taken as an
    # established reproduction of the paper's cost-weight setting.
    cost_per_hz: float = 0.1

    def __post_init__(self):
        if not all(math.isfinite(value) for value in vars(self).values()):
            raise ValueError('Experiment parameters must be finite')
        if self.dt_s <= 0 or not math.isclose(round(0.001/self.dt_s)*self.dt_s, 0.001):
            raise ValueError('Integration step must divide the 1-ms recording interval')
        if self.tau0 <= 0 or self.decision_s <= 0 or self.power_tau_s <= 0:
            raise ValueError('Time constants and decision interval must be positive')
        if not math.isclose(round(self.decision_s)*1.0, self.decision_s):
            raise ValueError('Decision interval must contain whole seconds for recording')
        if self.pulse_amplitude <= 0 or self.noise_sd < 0 or self.cost_per_hz < 0:
            raise ValueError('Amplitude must be positive; noise and cost nonnegative')


class SeizureEnvironment:
    def __init__(self, config=None, seed=0):
        self.config = config or SeizureConfig()
        self.rng = np.random.default_rng(seed)
        self.state = np.array([-1.5, -10.0, 3.0, 0.0, 0.0, -0.15])
        fs = 1000.0
        self.low = ButterFilter('lowpass', 0.5, fs)
        self.band = ButterFilter('bandpass', [2, 15], fs)
        self.truth = ButterFilter('lowpass', 0.5, fs)
        self.power = 0.0
        self.last_low = 0.0
        self.threshold = 0.0
        self.phase = 0.0
        self.alpha = -math.expm1(-0.001 / self.config.power_tau_s)

    def estimate_state(self):
        return int(self.last_low < self.threshold)

    def set_tau0(self, tau0):
        """Change seizure dynamics without resetting state, filters or noise RNG."""
        if not math.isfinite(tau0) or tau0 <= 0:
            raise ValueError('tau0 must be positive and finite')
        self.config.tau0 = float(tau0)

    def step(self, frequency):
        if not math.isfinite(frequency) or not 0 <= frequency <= 5:
            raise ValueError('Frequency must be in [0,5] Hz')
        c = self.config
        noise = self.rng.standard_normal((round(c.decision_s*1000), 2))
        self.state, lfp, x1, z, self.phase, pulses = integrate_window(
            self.state, c.tau0, c.dt_s, frequency, c.pulse_amplitude,
            self.phase, noise, c.noise_sd)
        low = filter_block(self.low, lfp)
        band = filter_block(self.band, lfp)
        truth = filter_block(self.truth, x1)
        power, _ = lfilter([self.alpha], [1, -(1-self.alpha)], band**2,
                           zi=[(1-self.alpha)*self.power])
        self.power, self.last_low = float(power[-1]), float(low[-1])
        # Cost uses actual pulse count, so phase rounding cannot change its units.
        actual_frequency = pulses / c.decision_s
        cw = c.cost_per_hz / c.pulse_amplitude**2
        value = calculate_reward(self.power,
                                 c.pulse_amplitude if pulses else 0.0,
                                 1/actual_frequency if pulses else None, cw)
        # 10-Hz smoothed ground-truth trace is sufficient for the >=1-s event
        # rule. Full-resolution LFP is reduced to 10-ms min/max envelopes.
        return dict(reward=value, power=self.power, pulses=int(pulses),
                    state=self.estimate_state(), frequency=float(frequency),
                    truth=truth[99::100], low=low[99::100],
                    lfp_min=lfp.reshape(-1, 10).min(axis=1),
                    lfp_max=lfp.reshape(-1, 10).max(axis=1),
                    z=z[99::100])
