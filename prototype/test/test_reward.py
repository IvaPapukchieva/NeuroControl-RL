import math
import unittest

import numpy as np

from prototype.features import ExponentialPowerSmoother, FeatureExtractor
from prototype.reward import calculate_reward


class RewardTests(unittest.TestCase):
    def test_constant_power_converges_without_amplification(self):
        smoother = ExponentialPowerSmoother(fs=100, time_constant_s=1)
        values = [smoother.push(2) for _ in range(1000)]
        self.assertTrue(all(0 <= value <= 2 for value in values))
        self.assertAlmostEqual(values[-1], 2 * (1 - math.exp(-10)), places=12)

    def test_power_decays_after_input_stops(self):
        smoother = ExponentialPowerSmoother(fs=100, time_constant_s=1)
        for _ in range(1000):
            smoother.push(2)
        before = smoother.power
        for _ in range(100):
            smoother.push(0)
        self.assertAlmostEqual(smoother.power, before / math.e, places=12)

    def test_same_time_constant_at_different_sample_rates(self):
        outputs = []
        for fs in [100, 1000]:
            smoother = ExponentialPowerSmoother(fs=fs, time_constant_s=2)
            for _ in range(fs * 2):
                smoother.push(1)
            outputs.append(smoother.power)
        self.assertAlmostEqual(outputs[0], outputs[1], places=12)

    def test_cost_always_lowers_reward_and_power_always_lowers_reward(self):
        baseline = calculate_reward(0.1, 0, None, 1)
        self.assertLess(calculate_reward(0.1, 1, 1, 1), baseline)
        self.assertLess(calculate_reward(0.2, 0, None, 1), baseline)
        self.assertLess(calculate_reward(0.1, 1, 0.5, 1),
                        calculate_reward(0.1, 1, 1, 1))

    def test_zero_power_is_finite_but_invalid_measurements_are_rejected(self):
        self.assertTrue(math.isfinite(calculate_reward(0, 0, None, 1)))
        for power in [-1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                calculate_reward(power, 0, None, 1)
        with self.assertRaises(ValueError):
            calculate_reward(1, 1, 0, 1)
        with self.assertRaises(ValueError):
            calculate_reward(1, 1, 1, -1)

    def test_feature_reset_matches_fresh_extractor(self):
        reused = FeatureExtractor()
        state = np.array([-1, 0, 0, 0.5, 0, 0])
        for _ in range(100):
            reused.push(state)
        reused.reset()
        fresh = FeatureExtractor()
        for i in range(30):
            state[0] = math.sin(i / 10)
            reused.push(state)
            fresh.push(state)
            np.testing.assert_allclose(
                [reused.last_low, reused.last_high, reused.last_power],
                [fresh.last_low, fresh.last_high, fresh.last_power])


if __name__ == '__main__':
    unittest.main()
