"""
All the bandpass filters to produce the reward signal
- Calculates  the LFP form the epileptor.py
- Applies the band pass filters
- State estimator
- Reward (epileptiform activity (calculated with filters)-the cost of the stimulation)

"""
import math

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi



class ButterFilter:
    def __init__(self, btype, cutoff, fs=1000.0, order=1):
        self.sos = butter(order, cutoff, btype=btype, fs=fs, output="sos")
        self.zi = None

    def push(self, x):
        if self.zi is None:
            self.zi = sosfilt_zi(self.sos) * x
        y, self.zi = sosfilt(self.sos, [x], zi=self.zi)
        return y[0]

    def reset(self):
        self.zi = None

def lfp(state):
    """
    The measurement of the state (local state potential)
    -x1+x2
    """
    
    s = np.ravel(state)
    if s.size == 4:
        return float(s[2])  # Epileptor-2 population voltage
    if s.size == 6:
        return float(-s[0] + s[3])
    raise ValueError('Expected a single-node four- or six-variable state')


class ExponentialPowerSmoother:
    """Stable correction to Eqs. 7-8: P <- P + alpha * (x_squared - P).

    alpha=1-exp(-dt/tau), so the previous-value coefficient is 1-alpha,
    NOT 1/alpha as printed. tau is in seconds, dt=1/fs seconds.
    """
    def __init__(self, fs=1000.0, time_constant_s=1 / (2 * math.pi * 0.02)):
        if not math.isfinite(fs) or fs <= 0:
            raise ValueError('fs must be finite and positive')
        if not math.isfinite(time_constant_s) or time_constant_s <= 0:
            raise ValueError('time_constant_s must be finite and positive')
        self.alpha = -math.expm1(-1 / (fs * time_constant_s))
        if self.alpha == 0:
            raise ValueError('Smoothing coefficient underflows; check time units')
        self.reset()

    def push(self, squared_signal):
        if not math.isfinite(squared_signal) or squared_signal < 0:
            raise ValueError('Squared signal must be finite and nonnegative')
        self.power += self.alpha * (squared_signal - self.power)
        return self.power

    def reset(self):
        self.power = 0.0


class FeatureExtractor:
    def __init__(self, fs=1000.0, power_time_constant_s=1 / (2 * math.pi * 0.02)):
        self.lowPass = ButterFilter("lowpass", 0.5, fs)
        self.highPass = ButterFilter("highpass", 0.5, fs)
        self.bandPass = ButterFilter("bandpass", [2.0, 15.0], fs)
        # Default retains the old 0.02-Hz time scale (~7.96 s), now using an
        # explicit stable EMA. Supply measured ISI seconds to follow Eq. 7's
        # proposed ISI time scale; no ISI has been calibrated in this project.
        self.smoother = ExponentialPowerSmoother(fs, power_time_constant_s)

        #for agent decisions
        self.last_low = 0.0
        self.last_high = 0.0
        self.last_power = 0.0

        self.threshold = 0.0
        self.ictal = False

    def push(self, signal: float):
        """
        called per every simulation step
        """
        values = np.asarray(signal)
        x = float(values.item()) if values.size == 1 else lfp(values)
        if not math.isfinite(x):
            raise ValueError('Signal must be finite')

        #state estimate signal parts (low and high freq)
        self.last_low = self.lowPass.push(x)
        self.ictal = self.last_low < self.threshold
        self.last_high = self.highPass.push(x)

        #reward signal part
        band = self.bandPass.push(x)
        self.last_power = self.smoother.push(band * band)

    def read_out(self):
        """
        Returns (state, activity)
        """
        return self.get_state(), self.last_power

    def get_state(self):
        return int(self.ictal)

    def reset(self):
        """
        Resets the filter memory (in case we need it at some point)
        """
        self.lowPass.reset()
        self.highPass.reset()
        self.bandPass.reset()
        self.smoother.reset()

        self.last_low = 0.0
        self.last_high = 0.0
        self.last_power = 0.0
        self.ictal = False



