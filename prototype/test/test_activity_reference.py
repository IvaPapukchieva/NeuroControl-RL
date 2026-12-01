"""Offline reference labels must preserve their onset rule across chunks."""
import unittest
import numpy as np
from prototype.activity_reference import ActivityReference, detector_scores


class ActivityReferenceTests(unittest.TestCase):
    def test_onset_requires_past_sustained_activity_without_backfilling(self):
        reference = ActivityReference()
        np.testing.assert_array_equal(reference.push([6,6,6,6]), [0,0,0,0])
        np.testing.assert_array_equal(reference.push([6,6,0]), [1,1,0])

    def test_chunk_boundaries_do_not_change_labels(self):
        signal = [0,8,8,8,8,8,8,0,0,9,9,9,9,9]
        expected = ActivityReference().push(signal)
        reference = ActivityReference()
        observed = np.r_[reference.push(signal[:4]), reference.push(signal[4:10]),
                         reference.push(signal[10:])]
        np.testing.assert_array_equal(observed, expected)

    def test_always_ictal_is_not_a_good_balanced_detector(self):
        scores = detector_scores([1,1,1,1], [0,0,0,1])
        self.assertEqual(scores['sensitivity'], 1.)
        self.assertEqual(scores['specificity'], 0.)
        self.assertEqual(scores['balanced_accuracy'], .5)


if __name__ == '__main__':
    unittest.main()
