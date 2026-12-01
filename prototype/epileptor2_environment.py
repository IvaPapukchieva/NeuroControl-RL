"""Controller adapter for main's Epileptor-2; existing scientific classes are unchanged.

The compiled window mirrors their Euler drift, Hermite forcing and QIF observer.
Regression tests compare it with Simulator, including stimulated trajectories.
"""
import math
from dataclasses import replace

import numpy as np
from numba import njit
from scipy.signal import lfilter, sosfilt, sosfilt_zi

from prototype.config import CONFIGS
from prototype.simulator import Simulator
from prototype.features import ButterFilter
from prototype.potassium_estimator import PotassiumEstimator
from prototype.reward import calculate_reward

PARAMETERS = ('Na_0', 'K_0', 'V_th', 'tau_K', 'tau_Na', 'tau_m', 'tau_D',
              'K_bath', 'gamma', 'rho', 'delta_K', 'delta_Na', 'delta_D',
              'nu_max', 'k_nu', 'gK_ratio', 'Gsyn_ratio')


@njit(cache=True)
def advance(state, U, p, q, samples, slopes, start, n_ms, dt, frequency,
            amplitude, width_ms, phase, recharge_ratio=0.):
    """amplitude is u_stim/gL in mV; stimulus derivative is amplitude/tau_m.

    One pulse can cross block boundaries; remaining width travels with phase.
    phase contains fractional pulse cycles and remaining pulse duration in ms.
    """
    Na0, K0, vth, tk, tn, tm, td, bath, gamma, rho, dk, dn, dd, vmax, gain, gk, gs = p
    gl, cu, gu, u1, u2, vt, reset = q
    K, Na, V, D = state
    substeps = round(1 / dt)
    out = np.empty((n_ms, 5))  # U, spike count, K, firing rate, V
    for ms in range(n_ms):
        spikes = 0
        rate_sum = 0.
        for sub in range(substeps):
            step = start + ms * substeps + sub
            t = step * dt
            i = int(t)
            s = t - i
            eta = ((2*s**3-3*s*s+1)*samples[i] + (s**3-2*s*s+s)*slopes[i]
                   + (-2*s**3+3*s*s)*samples[i+1] + (s**3-s*s)*slopes[i+1])
            if frequency > 0:
                phase[0] += frequency * dt / 1000
                if phase[0] >= 1 - 1e-10:
                    phase[0] -= 1
                    phase[1] = width_ms*(1+recharge_ratio)
                    phase[2] += 1
            drive = 0.
            if phase[1] > dt/2:
                if phase[1] > width_ms*recharge_ratio + dt/2:
                    drive = amplitude
                elif recharge_ratio > 0:
                    drive = -amplitude/recharge_ratio
            phase[1] = max(0., phase[1] - dt)
            nu = vmax * max(math.tanh((V-vth)/gain), 0.)
            pump = rho / ((1+math.exp(3.5-K))*(1+math.exp((25-Na)/3)))
            dK = (bath-K)/tk - 2*gamma*pump/1000 + dk*nu/1000
            dNa = (Na0-Na)/tn - 3*pump/1000 + dn*nu/1000
            dV = (-V + gk*26.6*math.log(K/K0) + gs*nu*(D-.5))/tm
            dD = (1-D)/td - dd*D*nu/1000
            next_v = V + dt*dV + dt/tm*eta + dt*drive/tm
            normalized = V + tm*(next_v-V)/dt
            U += dt*(gu*(U-u1)*(U-u2)+gl*normalized)/cu
            if U > vt:
                U = reset
                spikes += 1
            K += dt*dK
            Na += dt*dNa
            V = next_v
            D += dt*dD
            if not math.isfinite(K+Na+V+D+U) or K <= 0 or Na <= 0:
                raise RuntimeError('Invalid Epileptor-2 trajectory')
            rate_sum += nu
        out[ms, 0] = U
        out[ms, 1] = spikes
        out[ms, 2] = K
        out[ms, 3] = rate_sum/substeps
        out[ms, 4] = V
    return np.array([K, Na, V, D]), U, out


class Epileptor2Environment:
    def __init__(self, *, seed=0, duration_s=3000, weights=None,
                 amplitude_mV=100., pulse_width_ms=10., decision_s=15.,
                 cost_per_hz=.1, dt_ms=.1, recharge_ratio=0., max_frequency_hz=5.):
        values = (duration_s, amplitude_mV, pulse_width_ms, decision_s, cost_per_hz, dt_ms,
                  recharge_ratio, max_frequency_hz)
        if not np.isfinite(values).all() or duration_s <= 0 or decision_s <= 0:
            raise ValueError('Parameters must be finite; durations positive')
        if cost_per_hz < 0 or not 0 < pulse_width_ms <= 200:
            raise ValueError('Invalid amplitude, cost or pulse width')
        if dt_ms <= 0 or not math.isclose(round(1/dt_ms)*dt_ms, 1):
            raise ValueError('dt_ms must divide one millisecond')
        if not math.isclose(round(pulse_width_ms/dt_ms)*dt_ms, pulse_width_ms):
            raise ValueError('Pulse width must align with integration steps')
        if recharge_ratio < 0 or not math.isclose(round(pulse_width_ms*recharge_ratio/dt_ms)*dt_ms,
                                                pulse_width_ms*recharge_ratio):
            raise ValueError('Recharge duration must be nonnegative and align with steps')
        if max_frequency_hz <= 0 or pulse_width_ms*(1+recharge_ratio) > 1000/max_frequency_hz:
            raise ValueError('Entire pulse must fit the maximum frequency period')
        self.max_frequency_hz = max_frequency_hz
        if not float(decision_s).is_integer() or not float(duration_s).is_integer():
            raise ValueError('Durations must contain whole seconds')
        sim = Simulator(replace(CONFIGS['chizhov_2018'], noise_seed=seed,
                                simulation_length=duration_s*1000, step_size=dt_ms))
        self.p = np.array([float(getattr(sim.model, name)[0]) for name in PARAMETERS])
        obs = sim.observer
        self.q = np.array([obs.gL, obs.CU, obs.gU, obs.U1, obs.U2, obs.VT, obs.Vreset])
        self.samples, self.slopes = sim.noise.samples, sim.noise.slopes
        self.state, self.U = sim.state.ravel().copy(), obs.U
        self.dt, self.steps, self.total_steps = dt_ms, 0, sim.total_steps
        self.amplitude, self.width, self.decision_s = amplitude_mV, pulse_width_ms, decision_s
        self.recharge_ratio = recharge_ratio
        self.cost_per_hz = cost_per_hz
        self.phase = np.zeros(3)
        self.estimator = PotassiumEstimator(weights=weights)
        self.band = ButterFilter('bandpass', [2., 15.], 1000.)
        self.power = 0.
        self.alpha = -math.expm1(-.001/(1/(2*math.pi*.02)))

    def observe(self):
        if self.estimator.weights is None or not np.isfinite(self.estimator.K_hat):
            raise RuntimeError('Fit estimator and run at least one observation window first')
        return self.estimator.get_state()

    def step(self, frequency=0., seconds=None):
        seconds = self.decision_s if seconds is None else seconds
        if not np.isfinite(frequency) or not 0 <= frequency <= self.max_frequency_hz:
            raise ValueError(f'frequency must be in [0,{self.max_frequency_hz}] Hz')
        if not np.isfinite(seconds) or seconds <= 0 or not float(seconds).is_integer():
            raise ValueError('Window must contain positive whole seconds')
        n = round(seconds*1000)
        steps = n*round(1/self.dt)
        if self.steps + steps > self.total_steps:
            raise RuntimeError('Simulation duration exceeded')
        before = self.phase[2]
        self.state, self.U, trace = advance(self.state, self.U, self.p, self.q,
            self.samples, self.slopes, self.steps, n, self.dt, frequency,
            self.amplitude, self.width, self.phase, self.recharge_ratio)
        self.steps += steps
        # Reuse the main estimator's exact window features and EMA equations,
        # with all substep spikes accumulated before downsampling to 1 ms.
        features, truth_k, k_hat, rates = [], [], [], []
        for block in trace.reshape(-1, 1000, 5):
            est = self.estimator
            est._buf = block[:, 0]
            est._spk = int(block[:, 1].sum())
            est.features = est._window_features()
            est._buf, est._spk = [], 0
            if est.weights is not None:
                est.K_hat = float(est.features @ est.weights)
            features.append(est.features.copy())
            truth_k.append(block[:, 2].mean())
            k_hat.append(est.K_hat)
            rates.append(est.rate_hz)
        if self.band.zi is None:
            self.band.zi = sosfilt_zi(self.band.sos)*trace[0, 0]
        filtered, self.band.zi = sosfilt(self.band.sos, trace[:, 0], zi=self.band.zi)
        power, _ = lfilter([self.alpha], [1, -(1-self.alpha)], filtered**2,
                           zi=[(1-self.alpha)*self.power])
        self.power = float(power[-1])
        pulses = int(self.phase[2]-before)
        actual_hz = pulses/seconds
        cost_weight = self.cost_per_hz / self.amplitude**2 if self.amplitude else 0.
        reward = calculate_reward(self.power, abs(self.amplitude) if pulses else 0.,
                                  1/actual_hz if pulses else None, cost_weight)
        return dict(reward=reward, power=self.power, pulses=pulses,
                    features=np.asarray(features), K=np.asarray(truth_k),
                    K_hat=np.asarray(k_hat), observer_rate=np.asarray(rates),
                    population_rate=trace[:, 3].reshape(-1, 1000).mean(axis=1))
