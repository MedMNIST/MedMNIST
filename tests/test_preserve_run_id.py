from pathlib import Path
from tempfile import TemporaryDirectory

from medmnist.evaluator import Evaluator


def test_preserve_run_id():
    class RecordingEvaluator(Evaluator):
        def __init__(self, flag, split, size=None):
            pass

        def evaluate(self, y_score, save_folder=None, run=None):
            return run

    with TemporaryDirectory() as folder:
        for run in ("1700000000.123", "model.v2", "3"):
            path = Path(folder) / f"octmnist_test_results@{run}.csv"
            path.write_text("0,0.2,0.8\n")
            assert RecordingEvaluator.parse_and_evaluate(path) == run
            assert RecordingEvaluator.parse_and_evaluate(path, run="override") == "override"
