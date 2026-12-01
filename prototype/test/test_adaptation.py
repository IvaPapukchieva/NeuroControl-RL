"""A dynamics change must preserve the learner and physical trajectory."""
import copy
import unittest

import numpy as np

from prototype.agent import Agent
from run_experiments import collect
from prototype.seizure_environment import SeizureEnvironment, SeizureConfig


class AdaptationTests(unittest.TestCase):
    def test_parameter_change_preserves_state_filters_rng_and_pulse_phase(self):
        env = SeizureEnvironment(SeizureConfig(noise_sd=0))
        env.step(1.1)
        state, low, power, phase = env.state.copy(), env.low.zi.copy(), env.power, env.phase
        rng = copy.deepcopy(env.rng.bit_generator.state)
        env.set_tau0(400)
        np.testing.assert_array_equal(env.state, state)
        np.testing.assert_array_equal(env.low.zi, low)
        self.assertEqual(env.power, power)
        self.assertEqual(env.phase, phase)
        self.assertEqual(env.rng.bit_generator.state, rng)

    def test_collect_switches_at_boundary_without_resetting_table_or_counts(self):
        env = SeizureEnvironment(SeizureConfig(noise_sd=0))
        agent = Agent(2, list(range(6)), seed=5)
        result = collect(env, 3, agent, True, switch_s=15)
        self.assertEqual([row['tau0'] for row in result['rows']], [800, 400, 400])
        self.assertEqual([row['time_s'] for row in result['rows']], [0, 15, 30])
        transition, = result['transitions']
        self.assertEqual(transition['q_before'], transition['q_after'])
        self.assertEqual(transition['updates_before'], 1)
        self.assertEqual(transition['updates_after'], 1)
        self.assertEqual(transition['repeat_count_before'], transition['repeat_count_after'])
        self.assertEqual(agent.update_count, 3)

    def test_reference_and_agent_share_schedule_and_noise_draws(self):
        first = SeizureEnvironment(seed=8)
        second = copy.deepcopy(first)
        a = collect(first, 3, switch_s=15)
        b = collect(second, 3, switch_s=15)
        np.testing.assert_array_equal(a['truth'], b['truth'])
        self.assertEqual([r['tau0'] for r in a['rows']], [r['tau0'] for r in b['rows']])

    def test_frozen_evaluation_continues_timeline_without_second_switch(self):
        env = SeizureEnvironment(SeizureConfig(noise_sd=0))
        agent = Agent(2, list(range(6)), seed=5)
        collect(env, 2, agent, True, switch_s=15)
        before = agent.reward_matrix.copy()
        result = collect(env, 1, agent, False, start_s=30, switch_s=15)
        self.assertEqual(result['transitions'], [])
        self.assertEqual(result['rows'][0]['time_s'], 30)
        np.testing.assert_array_equal(agent.reward_matrix, before)
        self.assertEqual(agent.update_count, 2)


if __name__ == '__main__':
    unittest.main()
