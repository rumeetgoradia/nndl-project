"""Check operating-point selection and the distinction between labels/probabilities."""

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from nndl.evaluation import evaluate_predictions, run_evaluation
from nndl.rejection_config import load_rejection_config

ML_AVAILABLE = all(importlib.util.find_spec(name) for name in ["torch", "numpy"])


class RejectionConfigTests(unittest.TestCase):
    def test_paths_templates_and_collisions(self):
        template = Path(__file__).resolve().parents[1] / "configs/rejection.toml"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rejection.toml"
            path.write_text(template.read_text())
            config = load_rejection_config(path)
            self.assertEqual(config.paths["features_config"], Path(directory).resolve() / "features.toml")
            self.assertEqual(len(set(config.output_names().values())), 20)
            path.write_text(template.read_text().replace("{source}_{policy}_metrics.json", "metrics.json"))
            with self.assertRaisesRegex(ValueError, "distinct"):
                load_rejection_config(path)
            path.write_text(template.read_text().replace("known_acceptance = 0.95", "known_acceptance = 1.2"))
            with self.assertRaisesRegex(ValueError, "between 0 and 1"):
                load_rejection_config(path)

    def test_explicit_accuracy_leaves_probability_cross_entropy_unchanged(self):
        train = [{"path": "train.jpg", "superclass_index": "0", "subclass_index": "10"}]
        targets = [{"path": "test.jpg", "target_superclass_index": "0", "target_subclass_index": "10"}]
        payload = {
            "superclass_labels": ["0", "3"],
            "subclass_labels": ["10", "87"],
            "predictions": [
                {
                    "path": "test.jpg",
                    "superclass_probabilities": [0.9, 0.1],
                    "subclass_probabilities": [0.1, 0.9],
                    "predicted_superclass_index": "0",
                    "predicted_subclass_index": "10",
                }
            ],
        }
        default = evaluate_predictions(targets, train, payload, "3", "87")
        explicit = evaluate_predictions(targets, train, payload, "3", "87", use_explicit_decisions=True)
        self.assertEqual(default["subclass"]["overall"]["accuracy"], 0)
        self.assertEqual(explicit["subclass"]["overall"]["accuracy"], 1)
        self.assertEqual(
            default["subclass"]["overall"]["cross_entropy"], explicit["subclass"]["overall"]["cross_entropy"]
        )
        self.assertAlmostEqual(explicit["subclass"]["overall"]["cross_entropy"], -math.log(0.1))
        self.assertEqual(explicit["accuracy_source"], "explicit_decisions")
        with tempfile.TemporaryDirectory() as directory:
            import csv

            base = Path(directory)
            for name, rows in [("train.csv", train), ("targets.csv", targets)]:
                with (base / name).open("w", newline="") as target:
                    writer = csv.DictWriter(target, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            (base / "predictions.json").write_text(json.dumps(payload))
            config = base / "evaluation.toml"
            config.write_text("""[paths]
training = "train.csv"
targets = "targets.csv"
predictions = "predictions.json"
report = "metrics.json"
[evaluation]
novel_superclass_index = "3"
novel_subclass_index = "87"
epsilon = 1e-12
use_explicit_decisions = true
""")
            file_report = run_evaluation(config)
            self.assertEqual(file_report["subclass"], explicit["subclass"])
        payload["predictions"][0]["predicted_subclass_index"] = "99"
        with self.assertRaisesRegex(ValueError, "allowed string class ID"):
            evaluate_predictions(targets, train, payload, "3", "87", use_explicit_decisions=True)


@unittest.skipUnless(ML_AVAILABLE, "Install the ml extra for rejection tests")
class RejectionTests(unittest.TestCase):
    def test_balanced_cutoff_uses_correct_classification_and_conservative_ties(self):
        from nndl.rejection import select_cutoffs

        coverage, balanced, sweep = select_cutoffs(
            [0.1, 0.2, 0.8, 0.9], [False, False, True, True], [True, False, False, False], 0.95
        )
        self.assertEqual(coverage["threshold"], 0.2)
        self.assertEqual(coverage["validation"]["known_acceptance"], 1)
        self.assertEqual(balanced["threshold"], 0.2)
        self.assertEqual(balanced["validation"]["known_accuracy"], 0.5)
        self.assertEqual(balanced["validation"]["novel_accuracy"], 1)
        self.assertEqual(
            balanced["validation"]["balanced_accuracy"], max(row["balanced_accuracy"] for row in sweep)
        )

    def test_tied_scores_extreme_rule_and_invalid_inputs(self):
        from nndl.rejection import reject_mask, select_cutoffs

        coverage, _, _ = select_cutoffs(
            [0.2, 0.2, 0.2, 0.3], [False, False, False, True], [True, True, True, False], 0.95
        )
        self.assertEqual(coverage["validation"]["known_acceptance"], 1)
        _, balanced, sweep = select_cutoffs(
            [0.8, 0.9, 0.1, 0.2], [False, False, True, True], [False] * 4, 0.95
        )
        self.assertEqual(balanced["kind"], "reject_all")
        self.assertTrue(reject_mask([0.1, 0.2], balanced).all())
        json.dumps(sweep, allow_nan=False)
        for scores, labels in [([0.1, 0.2], [False, False]), ([float("nan"), 0.2], [False, True])]:
            with self.assertRaises(ValueError):
                select_cutoffs(scores, labels, [True, False], 0.95)

    def test_equal_prior_calibration_does_not_inherit_validation_prevalence(self):
        import torch

        from nndl.novelty import fit_score_calibrator, novelty_probability

        scores = torch.zeros(4)
        labels = torch.tensor([False, True, True, True])
        original = fit_score_calibrator(scores, labels, 100, 0.05, 0.0001)
        balanced = fit_score_calibrator(scores, labels, 100, 0.05, 0.0001, target_novel_prior=0.5)
        self.assertAlmostEqual(novelty_probability(scores, original)[0].item(), 0.75, places=2)
        self.assertAlmostEqual(novelty_probability(scores, balanced)[0].item(), 0.5, places=2)
        self.assertEqual(balanced["calibration_novel_fraction"], 0.75)
        self.assertEqual(balanced["target_novel_prior"], 0.5)

    def test_explicit_cutoff_keeps_original_known_label_order(self):
        import torch

        from nndl.rejection import policy_payload

        source = {"orders": {"superclass": ["1", "0"], "subclass": ["20", "10"]}}
        probabilities = {
            "superclass": torch.tensor([[0.9, 0.1], [0.1, 0.9]]),
            "subclass": torch.tensor([[0.8, 0.2], [0.2, 0.8]]),
        }
        rule = {
            "calibration": {"intercept": 2.0, "slope": 0.0, "score_mean": 0.0, "score_scale": 1.0},
            "cutoff": {"kind": "threshold", "threshold": 0.1},
        }
        payload = policy_payload(
            [{"path": "a"}, {"path": "b"}],
            source,
            probabilities,
            torch.tensor([0.0, 0.2]),
            rule,
            {"superclass": "3", "subclass": "87"},
            explicit=True,
        )
        self.assertEqual(payload["predictions"][0]["predicted_subclass_index"], "20")
        self.assertEqual(payload["predictions"][0]["predicted_superclass_index"], "1")
        self.assertEqual(payload["predictions"][1]["predicted_subclass_index"], "87")
        self.assertAlmostEqual(sum(payload["predictions"][0]["subclass_probabilities"]), 1, places=6)


if __name__ == "__main__":
    unittest.main()
