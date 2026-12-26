import numpy as np

from medmnist.evaluator import getAUC


def test_single_label_auc():
    labels = np.array([[0], [1], [0], [1]])
    scores = np.array([[0.2], [0.8], [0.3], [0.7]])
    for y in (labels, labels.ravel()):
        assert getAUC(y, scores, "multi-label, binary-class") == 1.0
