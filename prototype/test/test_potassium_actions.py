import unittest
import numpy as np
from run_potassium_actions import PotassiumStates
from prototype.epileptor2_environment import Epileptor2Environment


class PotassiumActionTests(unittest.TestCase):
    def test_potassium_is_required_and_four_states_retained(self):
        detector=PotassiumStates(5.,30.)
        detector.push([3.5]*6,[80.]*6)
        self.assertEqual(detector.state,0)
        detector.push([4.],[80.])
        self.assertEqual(detector.state,1)
        detector.push([4.5],[80.])
        self.assertEqual(detector.state,2)
        np.testing.assert_array_equal(detector.push([6.]*5,[40.]*5),[0,0,0,0,1])
        self.assertEqual(detector.state,3)
        detector.push([6.],[20.])
        self.assertEqual(detector.state,2)

    def test_high_frequency_requires_nonoverlapping_charge_balanced_pulses(self):
        with self.assertRaises(ValueError):
            Epileptor2Environment(pulse_width_ms=10,recharge_ratio=10,max_frequency_hz=50)
        env=Epileptor2Environment(duration_s=1,pulse_width_ms=.2,recharge_ratio=10,
                                  dt_ms=.02,max_frequency_hz=50)
        data=env.step(50,seconds=1)
        self.assertEqual(data['pulses'],50)
        self.assertTrue(np.isfinite(env.state).all())
        with self.assertRaises(ValueError):
            env.step(51,seconds=1)


if __name__=='__main__':
    unittest.main()
