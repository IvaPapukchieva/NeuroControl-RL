"""Regression checks for the four-state migration and legacy noise routing."""
import unittest
from dataclasses import replace

import numpy as np
from tvb.simulator.noise import Additive

from prototype.config import CONFIGS
from prototype.features import FeatureExtractor, lfp
from prototype.noise import ChizhovNoise
from prototype.simulator import Simulator


class SimulatorTests(unittest.TestCase):
    def config(self, **kwargs):
        return replace(CONFIGS['chizhov_2018'], simulation_length=10.0, **kwargs)

    def test_seeded_four_state_trajectory_and_observer(self):
        a, b = Simulator(self.config()), Simulator(self.config())
        initial_u = a.observer_voltage
        for _ in range(a.total_steps):
            np.testing.assert_array_equal(a.next_state(), b.next_state())
        self.assertIsInstance(a.noise, ChizhovNoise)
        self.assertEqual(a.state.shape, (4, 1, 1))
        self.assertNotEqual(a.observer_voltage, initial_u)
        self.assertTrue(np.isfinite(a.observer_voltage))
        self.assertEqual(a.observe_lfp(a.state), a.state[2, 0, 0])
        with self.assertRaises(RuntimeError):
            a.next_state()

    def test_zero_noise_matches_euler_and_custom_tau(self):
        sim = Simulator(self.config(chizhov_noise_strength=0,
                                    model_params={'tau_m': 20.0}))
        self.assertEqual(sim.noise.tau_m, 20)
        expected = sim.state + sim.config.step_size * sim.model.dfun(sim.state, sim.coupling)
        np.testing.assert_allclose(sim.next_state(), expected)

    def test_legacy_uses_configured_additive_noise(self):
        sim = Simulator(replace(CONFIGS['no_noise'], simulation_length=1.0))
        self.assertIsInstance(sim.noise, Additive)
        self.assertFalse(sim.noise.nsig.any())
        expected = sim.state + sim.config.step_size * sim.model.dfun(sim.state, sim.coupling)
        np.testing.assert_allclose(sim.next_state(), expected)

    def test_feature_input_supports_both_models_and_scalar(self):
        for state in (np.array([3., 10., 4., 1.]),
                      np.array([-1., 0., 3., 2., 0., 0.])):
            a, b = FeatureExtractor(), FeatureExtractor()
            a.push(state)
            b.push(lfp(state))
            self.assertEqual(a.read_out(), b.read_out())

    def test_rejects_bad_time_grid_and_stimulus(self):
        with self.assertRaises(ValueError):
            self.config(step_size=0.3)
        sim = Simulator(self.config())
        with self.assertRaises(ValueError):
            sim.next_state(np.zeros((6, 1, 1)))


if __name__ == '__main__':
    unittest.main()
