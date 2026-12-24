import numpy as np

from medmnist.evaluator import getACC


def test_single_sample_accuracy():
    label = np.array([[1]])
    assert getACC(label, np.array([[0.1, 0.9]]), "binary-class") == 1
    assert getACC(label, np.array([0.2]), "binary-class") == 0
    assert getACC(label, np.array([[0.2, 0.7, 0.1]]), "multi-class") == 1
    assert getACC(
        np.array([[1, 0]]), np.array([[0.8, 0.9]]), "multi-label, binary-class"
    ) == 0.5


def test_one_label_accuracy():
    labels = np.array([1, 0])
    scores = np.array([[0.7], [0.1]])
    assert getACC(labels, scores, "multi-label, binary-class") == 1
