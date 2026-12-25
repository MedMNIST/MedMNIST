import warnings

import numpy as np
import pandas as pd

from medmnist.evaluator import save_results


def test_save_results_csv(tmp_path):
    path = tmp_path / "results.csv"
    scores = np.array([[0.8, 0.2], [0.1, 0.9]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        save_results(np.array([[0], [1]]), scores, path)
    assert any(w.category is DeprecationWarning for w in caught)
    result = pd.read_csv(path)
    assert list(result) == ["id", "true_0", "score_0", "score_1"]
    np.testing.assert_array_equal(result[["score_0", "score_1"]], scores)
    assert result["id"].tolist() == [0, 1]
    assert result["true_0"].tolist() == [0, 1]
