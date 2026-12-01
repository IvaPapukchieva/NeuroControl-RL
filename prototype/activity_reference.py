"""Offline activity-reference labels and scoring for potassium-controller studies.

These helpers never supply agent states or select stimulation. The controller
uses estimated potassium together with observer activity in PotassiumStates.
"""
import numpy as np


class ActivityReference:
    def __init__(self, threshold=5., seconds=5):
        self.threshold, self.seconds = threshold, seconds
        self.count = 0
        self.state = 0

    def push(self, values):
        labels = []
        for value in values:
            self.count = self.count+1 if value > self.threshold else 0
            self.state = int(self.count >= self.seconds)
            labels.append(self.state)
        return np.asarray(labels)


def detector_scores(predicted, reference):
    predicted, reference = np.asarray(predicted, bool), np.asarray(reference, bool)
    sensitivity = float(predicted[reference].mean()) if reference.any() else None
    specificity = float((~predicted[~reference]).mean()) if (~reference).any() else None
    balanced = (sensitivity+specificity)/2 if sensitivity is not None and specificity is not None else None
    return dict(sensitivity=sensitivity, specificity=specificity, balanced_accuracy=balanced,
                marked_ictal_pct=100*float(predicted.mean()))
