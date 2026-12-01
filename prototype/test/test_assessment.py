"""Evaluation branches must remain held out and statistical units independent."""
import copy
import unittest

import numpy as np

from prototype.agent import Agent
from run_experiments import fresh_evaluations
from prototype.seizure_environment import SeizureEnvironment



class AssessmentTests(unittest.TestCase):
    def test_fresh_tests_reproduce_without_mutating_training_endpoints(self):
        env = SeizureEnvironment(seed=12)
        env.step(0)
        reference = copy.deepcopy(env)
        agent = Agent(2, list(range(6)), seed=12)
        state = env.state.copy()
        model_rng = copy.deepcopy(env.rng.bit_generator.state)
        agent_rng = copy.deepcopy(agent.random_number.bit_generator.state)
        q = agent.reward_matrix.copy()
        first = fresh_evaluations(env,reference,agent,0.,12,count=2,duration_s=30)
        second = fresh_evaluations(env,reference,agent,0.,12,count=2,duration_s=30)
        self.assertEqual(first,second)
        self.assertNotEqual(first[0]['noise_seed'],first[1]['noise_seed'])
        self.assertNotEqual(first[0]['noise_seed'],first[0]['action_seed'])
        np.testing.assert_array_equal(env.state,state)
        np.testing.assert_array_equal(reference.state,state)
        np.testing.assert_array_equal(agent.reward_matrix,q)
        self.assertEqual(env.rng.bit_generator.state,model_rng)
        self.assertEqual(agent.random_number.bit_generator.state,agent_rng)
        self.assertEqual(agent.update_count,0)
        self.assertTrue(agent.learning)
