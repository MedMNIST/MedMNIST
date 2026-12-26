import numpy as np

from medmnist.evaluator import Evaluator


def test_prediction_indices(tmp_path):
    class LocalEvaluator(Evaluator):
        def __init__(self, *args, **kwargs):
            pass

        def evaluate(self, scores, folder, run):
            return scores

    path = tmp_path / "octmnist_test@1.csv"
    path.write_text("0,0.1\n0,0.9\n")
    with np.testing.assert_raises(ValueError):
        LocalEvaluator.parse_and_evaluate(path)
    path.write_text("1,0.9\n0,0.1\n")
    scores = LocalEvaluator.parse_and_evaluate(path)
    np.testing.assert_allclose(scores[:, 0], [0.1, 0.9])
