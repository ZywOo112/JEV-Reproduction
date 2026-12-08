import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

PATH = Path(__file__).resolve().parents[1] / "scripts/eval/evaluate_openjev.py"
spec = importlib.util.spec_from_file_location("evaluate_openjev", PATH)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class OpenJevEvalTests(unittest.TestCase):
    def test_temperature_has_known_optimum_and_preserves_argmax(self):
        rows = [{"logits": [5.0, 0.0], "gold": label} for label in (0, 0, 0, 1)]
        temperature, fit_status = evaluation.fit_temperature(rows)
        self.assertEqual(fit_status, "interior")
        self.assertAlmostEqual(temperature, 5 / math.log(3), places=10)
        raw, _ = evaluation.distribution(rows[0]["logits"], 1)
        calibrated, _ = evaluation.distribution(rows[0]["logits"], 1 / temperature)
        self.assertGreater(raw[0], calibrated[0])
        self.assertAlmostEqual(calibrated[0], .75)

    def test_temperature_reports_boundary_for_perfect_separation(self):
        self.assertEqual(evaluation.fit_temperature([{"logits": [1.0, 0.0], "gold": 0}]),
                         (.05, "lower_temperature_bound"))

    def test_extreme_nll_and_score_metrics(self):
        _, log_probs = evaluation.distribution([1000., -1000.], 1)
        self.assertEqual(log_probs[1], -2000)
        rows = [{"id": "x", "kind": "score", "source": "fixture", "options": ["0", "1", "2"],
                 "gold": 2, "logits": [0., 0., 0.]}]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "predictions.jsonl"
            metrics = evaluation.score(rows, 1, path)
            result = metrics["raw"]["overall"]
            self.assertAlmostEqual(result["score_rps"], 5 / 18)
            self.assertAlmostEqual(result["brier"], 2 / 3)
            self.assertAlmostEqual(result["ece_top_label_15"], 1 / 3)
            self.assertAlmostEqual(result["nll"], math.log(3))
            self.assertEqual(result["accuracy"], 0)
            self.assertEqual(metrics["raw"], metrics["calibrated"])
            self.assertEqual(json.loads(path.read_text())["predicted"], 0)
            raw_path = Path(temp) / "raw-predictions.jsonl"
            self.assertEqual(evaluation.score(rows, None, raw_path), {"raw": metrics["raw"]})
            self.assertNotIn("calibrated_probabilities", json.loads(raw_path.read_text()))

    def test_inputs_reject_cross_split_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "calibration.jsonl"
            path.write_text('{"id":"fixture","split":"test","hard_label":0,"options":["A","B"]}\n')
            with self.assertRaises(ValueError):
                list(evaluation.inputs(path, "calibration", 2))


if __name__ == "__main__":
    unittest.main()
