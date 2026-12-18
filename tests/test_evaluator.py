import numpy as np
import pytest

from medmnist.evaluator import Evaluator


@pytest.mark.parametrize("flag, n_classes", [("pathmnist", 9), ("retinamnist", 5)])
def test_dummy_prediction_class_count(tmp_path, flag, n_classes):
    labels = np.array([[0], [1], [2]])
    np.savez(tmp_path / f"{flag}.npz", test_labels=labels)
    evaluator = Evaluator(flag, "test", root=tmp_path)
    scores = evaluator.get_dummy_prediction()
    assert scores.shape == (len(labels), n_classes)
    np.testing.assert_allclose(scores.sum(axis=1), 1)
