"""Numerical checks with hand-computed answers and malformed prediction cases."""

import csv
import json
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from nndl.evaluation import evaluate_predictions, run_evaluation


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.training = [
            {"path": "train_a.jpg", "superclass_index": "0", "subclass_index": "10"},
            {"path": "train_b.jpg", "superclass_index": "1", "subclass_index": "20"},
        ]
        self.targets = [
            {"path": "a.jpg", "target_superclass_index": "0", "target_subclass_index": "10"},
            {"path": "b.jpg", "target_superclass_index": "0", "target_subclass_index": "87"},
            {"path": "c.jpg", "target_superclass_index": "3", "target_subclass_index": "87"},
        ]
        self.payload = {
            "superclass_labels": ["0", "1", "3"],
            "subclass_labels": ["10", "20", "87"],
            "predictions": [
                {
                    "path": "a.jpg",
                    "superclass_probabilities": [0.8, 0.1, 0.1],
                    "subclass_probabilities": [0.6, 0.2, 0.2],
                },
                {
                    "path": "b.jpg",
                    "superclass_probabilities": [0.7, 0.2, 0.1],
                    "subclass_probabilities": [0.1, 0.1, 0.8],
                },
                {
                    "path": "c.jpg",
                    "superclass_probabilities": [0.1, 0.8, 0.1],
                    "subclass_probabilities": [0.1, 0.8, 0.1],
                },
            ],
        }

    def evaluate(self, payload=None, targets=None):
        return evaluate_predictions(
            self.targets if targets is None else targets,
            self.training,
            self.payload if payload is None else payload,
            "3",
            "87",
        )

    def test_hand_computed_accuracy_and_cross_entropy(self):
        report = self.evaluate()
        self.assertAlmostEqual(report["superclass"]["overall"]["accuracy"], 2 / 3)
        self.assertAlmostEqual(
            report["superclass"]["overall"]["cross_entropy"], -sum(map(math.log, [0.8, 0.7, 0.1])) / 3
        )
        self.assertAlmostEqual(
            report["subclass"]["overall"]["cross_entropy"], -sum(map(math.log, [0.6, 0.8, 0.1])) / 3
        )
        self.assertEqual(report["superclass"]["seen"]["accuracy"], 1)
        self.assertEqual(report["superclass"]["novel"]["accuracy"], 0)
        self.assertEqual(report["subclass"]["novel"]["accuracy"], 0.5)
        self.assertEqual(report["by_case"]["novel_subclass"]["subclass"]["accuracy"], 1)
        self.assertEqual(report["hierarchy"]["violations"], 0)

    def test_row_and_label_order_are_explicit(self):
        expected = self.evaluate()
        payload = deepcopy(self.payload)
        payload["predictions"].reverse()
        for level in ["superclass", "subclass"]:
            payload[f"{level}_labels"].reverse()
            for row in payload["predictions"]:
                row[f"{level}_probabilities"].reverse()
        result = self.evaluate(payload)
        for level in ["superclass", "subclass"]:
            self.assertEqual(result[level], expected[level])

    def test_empty_groups_are_null_and_zero_probabilities_are_clipped(self):
        payload = deepcopy(self.payload)
        payload["predictions"] = payload["predictions"][:1]
        payload["predictions"][0]["superclass_probabilities"] = [0, 0.9, 0.1]
        report = self.evaluate(payload, self.targets[:1])
        self.assertEqual(report["superclass"]["novel"]["count"], 0)
        self.assertIsNone(report["superclass"]["novel"]["accuracy"])
        self.assertEqual(report["superclass"]["overall"]["clipped_targets"], 1)
        self.assertAlmostEqual(report["superclass"]["overall"]["cross_entropy"], -math.log(1e-12))
        json.dumps(report, allow_nan=False)

    def test_invalid_probability_vectors_are_rejected(self):
        for values in [[0.2, 0.2, 0.2], [-0.1, 0.1, 1], [math.nan, 0, 1], [True, 0, 0], [0.5, 0.5]]:
            payload = deepcopy(self.payload)
            payload["predictions"][0]["superclass_probabilities"] = values
            with self.assertRaises(ValueError):
                self.evaluate(payload)

    def test_wrong_coverage_labels_and_training_overlap_are_rejected(self):
        missing = deepcopy(self.payload)
        missing["predictions"].pop()
        duplicate = deepcopy(self.payload)
        duplicate["predictions"].append(duplicate["predictions"][0])
        extra_class = deepcopy(self.payload)
        extra_class["subclass_labels"].append("50")
        for payload in [missing, duplicate, extra_class]:
            with self.assertRaises(ValueError):
                self.evaluate(payload)
        targets = deepcopy(self.targets)
        targets[0]["path"] = "train_a.jpg"
        with self.assertRaisesRegex(ValueError, "overlap training"):
            self.evaluate(targets=targets)

    def test_hierarchy_violations_and_invalid_targets(self):
        payload = deepcopy(self.payload)
        payload["predictions"][2]["superclass_probabilities"] = [0.1, 0.1, 0.8]
        self.assertEqual(self.evaluate(payload)["hierarchy"]["violations"], 1)
        targets = deepcopy(self.targets)
        targets[2]["target_subclass_index"] = "20"
        with self.assertRaisesRegex(ValueError, "must also have a novel"):
            self.evaluate(targets=targets)

    def test_configured_file_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for name, rows in [("train.csv", self.training), ("targets.csv", self.targets)]:
                with (base / name).open("w", newline="") as target:
                    writer = csv.DictWriter(target, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            (base / "predictions.json").write_text(json.dumps(self.payload))
            config = base / "evaluation.toml"
            config.write_text("""[paths]
training = "train.csv"
targets = "targets.csv"
predictions = "predictions.json"
report = "results/metrics.json"
[evaluation]
novel_superclass_index = "3"
novel_subclass_index = "87"
epsilon = 1e-12
""")
            report = run_evaluation(config)
            self.assertEqual(report, json.loads((base / "results/metrics.json").read_text()))
            self.assertEqual(set(report["input_sha256"]), {"targets", "training", "predictions"})


if __name__ == "__main__":
    unittest.main()
