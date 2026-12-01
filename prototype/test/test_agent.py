"""Behavioral checks for the standalone agent; no TVB dependency."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from prototype.agent import Agent


class AgentTests(unittest.TestCase):
    def test_update_changes_only_executed_pair(self):
        agent = Agent(2, [0, 10, 30], learning_rate=0.25, initial_value=2)
        diagnostic = agent.update(1, 2, 6)
        expected = np.full((2, 3), 2.0)
        expected[1, 2] = 3
        np.testing.assert_array_equal(agent.reward_matrix, expected)
        self.assertEqual(diagnostic['prediction_error'], 4)
        self.assertEqual(agent.action_value(2), 30)

    def test_stable_softmax_and_live_temperature(self):
        agent = Agent(1, [0, 1], temperature=1)
        agent.reward_matrix[0] = [10000, 10001]
        first = agent.policy(0)
        agent.temperature = 0.01
        self.assertAlmostEqual(first.sum(), 1)
        self.assertGreater(agent.policy(0)[1], first[1])

    def test_freeze_preserves_all_learning_state(self):
        agent = Agent(1, [0], decay_beta=0.9)
        agent.act(0)
        agent.update(0, 0, 3)
        agent.learning = False
        before = (agent.reward_matrix.copy(), agent.visit_counts.copy(),
                  agent.repeat_count, agent.update_count, agent._previous_pair,
                  agent.last_update.copy())
        for _ in range(10):
            agent.act(0)
            self.assertIsNone(agent.update(0, 0, -100))
        np.testing.assert_array_equal(before[0], agent.reward_matrix)
        np.testing.assert_array_equal(before[1], agent.visit_counts)
        self.assertEqual(before[2:], (agent.repeat_count, agent.update_count,
                                    agent._previous_pair, agent.last_update))

    def test_paper_repeat_counter_retains_count_on_change(self):
        agent = Agent(2, [0], learning_rate=0.8, final_learning_rate=0.2, decay_beta=0.5)
        agent.act(0)
        self.assertAlmostEqual(agent.current_learning_rate, 0.8)
        agent.act(0)
        self.assertAlmostEqual(agent.current_learning_rate, 0.5)
        agent.act(1)
        self.assertEqual(agent.repeat_count, 1)
        agent.act(1)
        self.assertAlmostEqual(agent.current_learning_rate, 0.35)

    def test_checkpoint_continues_identically(self):
        agent = Agent(2, [0, 7], seed=42, decay_beta=0.9,
                      baseline_reward=1, initialization_noise=0.03)
        for i in range(20):
            action = agent.act(i % 2)
            agent.update(i % 2, action, i / 10)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'agent.json'
            agent.save(path)
            restored = Agent.load(path)
        for i in range(50):
            action = agent.act(i % 2)
            self.assertEqual(action, restored.act(i % 2))
            self.assertEqual(agent.update(i % 2, action, 0.3),
                             restored.update(i % 2, action, 0.3))
        np.testing.assert_array_equal(agent.reward_matrix, restored.reward_matrix)

    def test_learns_different_actions_for_different_states(self):
        agent = Agent(2, [0, 10, 30], seed=8, learning_rate=0.2,
                      initial_value=2, temperature=0.1)
        rewards = np.array([[1, 0, -1], [-1, 0, 1]])
        for i in range(2000):
            state = i % 2
            action = agent.act(state)
            agent.update(state, action, rewards[state, action])
        self.assertEqual(agent.act(0, greedy=True), 0)
        self.assertEqual(agent.act(1, greedy=True), 2)

    def test_invalid_inputs_do_not_silently_index_last_row(self):
        agent = Agent(2, [0, 1])
        for bad in [-1, 2, 0.5]:
            with self.assertRaises(ValueError):
                agent.act(bad)
        with self.assertRaises(ValueError):
            agent.update(0, 0, float('nan'))
        for kwargs in [dict(temperature=float('inf')), dict(decay_beta=1),
                       dict(initialization_noise=-1), dict(learning_rate=0)]:
            with self.assertRaises(ValueError):
                Agent(2, [0, 1], **kwargs)


if __name__ == '__main__':
    unittest.main()
