"""Checks for the actual model, stimulation units and block signal processing."""
import math
import unittest

import numpy as np

from prototype.epileptor import NagarajEpileptor
from prototype.features import FeatureExtractor
from prototype.reward import calculate_reward
from prototype.seizure_environment import (
    SeizureConfig, SeizureEnvironment, derivative, integrate_window)


class SeizureEnvironmentTests(unittest.TestCase):
    def test_compiled_derivative_matches_existing_model(self):
        model = NagarajEpileptor()
        model.configure()
        for tau0 in [800., 400.]:
            model.tau0 = np.array([tau0])
            for x1 in [-2., -0.5, 0.1, 0.5]:
                for x2 in [-0.5, 0.1]:
                    state = np.array([x1, -2., 3., x2, 0.1, -0.1])
                    expected = model.dfun(state.reshape(6, 1, 1), np.zeros((0, 1, 1)))
                    np.testing.assert_allclose(derivative(state, tau0), expected.ravel(),
                                               rtol=1e-12, atol=1e-12)

    def test_pulses_have_correct_counts_and_cost(self):
        for frequency in [0, 1, 2, 3, 4, 5]:
            env = SeizureEnvironment(SeizureConfig(noise_sd=0))
            result = env.step(frequency)
            self.assertEqual(result['pulses'], frequency * 15)
            expected = calculate_reward(result['power'], 1 if frequency else 0,
                                        1/frequency if frequency else None, 0.1)
            self.assertAlmostEqual(result['reward'], expected, places=10)
            self.assertTrue(np.isfinite(env.state).all())

    def test_fractional_pulse_phase_is_carried_between_windows(self):
        env = SeizureEnvironment(SeizureConfig(noise_sd=0))
        first = env.step(1.1)
        second = env.step(1.1)
        self.assertEqual(first['pulses'], 16)
        self.assertEqual(second['pulses'], 17)

    def test_block_features_match_streaming_feature_extractor(self):
        initial = np.array([-1.5, -10., 3., 0., 0., -0.15])
        _, lfp, _, _, _, _ = integrate_window(
            initial, 800., 0.0001, 0., 0.00109, 0., np.zeros((15000, 2)), 0.)
        features = FeatureExtractor()
        for value in lfp:
            features.push(np.array([0, 0, 0, value, 0, 0]))
        env = SeizureEnvironment(SeizureConfig(noise_sd=0))
        result = env.step(0)
        self.assertAlmostEqual(result['power'], features.last_power, places=10)
        self.assertAlmostEqual(env.last_low, features.last_low, places=10)

    def test_noise_is_reproducible(self):
        first = SeizureEnvironment(seed=17)
        second = SeizureEnvironment(seed=17)
        np.testing.assert_array_equal(first.step(2)['truth'], second.step(2)['truth'])

    def test_step_halving_short_trajectory(self):
        initial = np.array([-1.5, -10., 3., 0., 0., -0.15])
        noise = np.zeros((1000, 2))
        coarse = integrate_window(initial, 800., 0.0001, 0., 0.00109, 0., noise, 0.)[0]
        fine = integrate_window(initial, 800., 0.00005, 0., 0.00109, 0., noise, 0.)[0]
        np.testing.assert_allclose(coarse, fine, atol=0.01, rtol=0.001)


if __name__ == '__main__':
    unittest.main()
