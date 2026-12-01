"""Validate the acceleration adapter against the unchanged scientific classes."""
import copy
import unittest
from dataclasses import replace
import numpy as np

from prototype.config import CONFIGS
from prototype.simulator import Simulator
from prototype.epileptor2_environment import Epileptor2Environment, advance
from prototype.potassium_estimator import PotassiumEstimator
from prototype.agent import Agent
from run_epileptor2 import collect


class Epileptor2AgentTests(unittest.TestCase):
    def test_biphasic_waveform_matches_reference_and_has_zero_charge(self):
        env = Epileptor2Environment(seed=5, duration_s=1, amplitude_mV=1000.,
                                    pulse_width_ms=.1, recharge_ratio=10., dt_ms=.02)
        sim = Simulator(replace(CONFIGS['chizhov_2018'], noise_seed=5,
                                simulation_length=1000., step_size=.02))
        # Force a pulse just after this block starts, followed by full recharge.
        phase = np.array([.99999, 0., 0.])
        state, u, _ = advance(env.state, env.U, env.p, env.q, env.samples,
            env.slopes, 0, 10, .02, 1., 1000., .1, phase, 10.)
        cycles, remaining, charge = .99999, 0., 0.
        for _ in range(500):
            cycles += .02/1000
            if cycles >= 1-1e-10:
                cycles -= 1
                remaining = 1.1
            drive = 1000. if remaining > 1.+.01 else (-100. if remaining > .01 else 0.)
            charge += drive*.02
            remaining = max(0., remaining-.02)
            stimulus = np.zeros((4,1,1))
            stimulus[2] = drive/10.
            sim.next_state(stimulus)
        self.assertAlmostEqual(charge, 0., places=10)
        self.assertEqual(phase[2], 1)
        np.testing.assert_allclose(state, sim.state.ravel(), atol=1e-9, rtol=1e-9)
        self.assertAlmostEqual(u, sim.observer_voltage, places=8)

    def test_compiled_path_matches_reference_with_and_without_stimulation(self):
        for hz, amplitude in ((0., 100.), (5., 100.), (5., -100.)):
            env = Epileptor2Environment(seed=7, duration_s=1, amplitude_mV=amplitude)
            sim = Simulator(replace(CONFIGS['chizhov_2018'], noise_seed=7,
                                    simulation_length=1000.))
            phase = np.zeros(3)
            state, u, trace = advance(env.state, env.U, env.p, env.q, env.samples,
                env.slopes, 0, 1000, .1, hz, env.amplitude, env.width, phase)
            cycles, remaining, spikes = 0., 0., 0
            observed = []
            for step in range(10000):
                cycles += hz*.1/1000
                if cycles >= 1-1e-10:
                    cycles -= 1
                    remaining = env.width
                stimulus = np.zeros((4, 1, 1))
                stimulus[2] = env.amplitude/env.p[5] if remaining > .05 else 0.
                remaining = max(0., remaining-.1)
                sim.next_state(stimulus)
                spikes += int(sim.observer_spiked)
                if (step+1) % 10 == 0:
                    observed.append((sim.observer_voltage, spikes))
                    spikes = 0
            np.testing.assert_allclose(state, sim.state.ravel(), rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(u, sim.observer_voltage, rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(trace[:, :2], observed, rtol=1e-9, atol=1e-9)

    def test_chunking_keeps_pulse_phase_noise_and_observer(self):
        a = Epileptor2Environment(seed=3, duration_s=2)
        b = copy.deepcopy(a)
        first = a.step(1.3, seconds=2)
        b.step(1.3, seconds=1)
        b.step(1.3, seconds=1)
        np.testing.assert_array_equal(a.state, b.state)
        np.testing.assert_array_equal(a.phase, b.phase)
        self.assertEqual(a.U, b.U)
        self.assertEqual(first['pulses'], 2)

    def test_estimator_features_match_original_streaming(self):
        env = Epileptor2Environment(duration_s=1)
        _, _, trace = advance(env.state, env.U, env.p, env.q, env.samples,
            env.slopes, 0, 1000, .1, 0., env.amplitude, env.width, np.zeros(3))
        est = PotassiumEstimator()
        for row in trace:
            est.push(row[0], row[1])
        data = env.step(0, seconds=1)
        np.testing.assert_allclose(data['features'][0], est.features)

    def test_training_updates_and_evaluation_freezes(self):
        env = Epileptor2Environment(duration_s=31, weights=np.array([4.,0,0,0,0,0,0,0]))
        with self.assertRaises(RuntimeError):
            env.observe()
        env.step(0, seconds=1)
        agent = Agent(4, range(6), seed=2)
        collect(env, 15, agent, learning=True)
        self.assertEqual(agent.update_count, 1)
        q = agent.reward_matrix.copy()
        collect(env, 15, agent, learning=False)
        np.testing.assert_array_equal(q, agent.reward_matrix)
        self.assertEqual(agent.update_count, 1)


if __name__ == '__main__':
    unittest.main()
