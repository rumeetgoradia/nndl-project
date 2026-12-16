"""Small geometric examples verify averaging, hierarchy routing, and calibration."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

from nndl.prototype_config import load_prototype_config

ML_AVAILABLE = all(importlib.util.find_spec(name) for name in ["torch", "numpy"])


class PrototypeConfigTests(unittest.TestCase):
    def test_relative_paths_and_invalid_temperature(self):
        template = Path(__file__).resolve().parents[1] / "configs/prototypes.toml"
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "prototypes.toml"
            config.write_text(
                template.read_text().replace(
                    'features_config = "features.toml"', 'features_config = "other.toml"'
                )
            )
            parsed = load_prototype_config(config)
            self.assertEqual(parsed.paths["features_config"], Path(directory).resolve() / "other.toml")
            config.write_text(template.read_text().replace("[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]", "[0.0]"))
            with self.assertRaisesRegex(ValueError, "positive finite"):
                load_prototype_config(config)


@unittest.skipUnless(ML_AVAILABLE, "Install the ml extra for prototype tests")
class PrototypeTests(unittest.TestCase):
    def setUp(self):
        import torch

        from nndl.prototypes import build_prototypes

        self.features = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        self.rows = [
            {"superclass_index": "0", "subclass_index": "10"},
            {"superclass_index": "0", "subclass_index": "10"},
            {"superclass_index": "0", "subclass_index": "20"},
            {"superclass_index": "1", "subclass_index": "30"},
        ]
        self.model, self.orders, self.counts = build_prototypes(self.features, self.rows)

    def test_means_use_training_images_and_keep_label_orders(self):
        import torch

        self.assertEqual(self.orders["subclass"], ["10", "20", "30"])
        self.assertEqual(self.counts, {"superclass": [3, 1], "subclass": [2, 1, 1]})
        self.assertTrue(torch.allclose(self.model["subclass"], torch.eye(3)))
        expected = torch.tensor([2.0, 1.0, 0.0])
        expected /= expected.norm()
        self.assertTrue(torch.allclose(self.model["superclass"][0], expected))
        self.assertEqual(self.model["parents"].tolist(), [0, 0, 1])

    def test_routing_excludes_a_closer_subclass_from_the_wrong_superclass(self):
        import torch

        from nndl.prototypes import prototype_scores

        query = torch.tensor([[0.1, 0.8, 0.55]])
        scores = prototype_scores(query, self.model, 1)
        self.assertEqual(scores["superclass"].argmax(1).item(), 1)
        self.assertEqual(scores["subclass"].argmax(1).item(), 2)
        self.assertTrue(torch.isneginf(scores["subclass"][0, :2]).all())

    def test_temperature_selection_uses_known_subclass_targets_only(self):
        import torch

        from nndl.prototypes import select_temperatures

        scores = {
            level: torch.tensor([[0.9, 0.1], [0.1, 0.9], [0.9, 0.1]]) for level in ["superclass", "subclass"]
        }
        rows = [
            {"target_superclass_index": "0", "target_subclass_index": "10"},
            {"target_superclass_index": "1", "target_subclass_index": "20"},
            {"target_superclass_index": "0", "target_subclass_index": "87"},
        ]
        selected, trials = select_temperatures(
            scores,
            rows,
            {"superclass": ["0", "1"], "subclass": ["10", "20"]},
            [0.01, 1.0],
            {"superclass": "3", "subclass": "87"},
            1e-12,
        )
        self.assertEqual(selected, {"superclass": 0.01, "subclass": 0.01})
        self.assertLess(
            trials["subclass"][0]["known_cross_entropy"], trials["subclass"][1]["known_cross_entropy"]
        )

    def test_probabilities_and_reloaded_checkpoint_respect_hierarchy(self):
        import torch

        from nndl.prototypes import prototype_payload, prototype_scores

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prototypes.pt"
            torch.save(self.model, path)
            restored = torch.load(path, map_location="cpu", weights_only=True)
            scores = prototype_scores(self.features, restored, 2)
        rows = [{"path": str(i)} for i in range(4)]
        calibration = {"intercept": 0.0, "slope": 1.0, "score_mean": 0.5, "score_scale": 0.3}
        payload = prototype_payload(
            rows,
            self.orders,
            scores,
            {"superclass": 0.1, "subclass": 0.1},
            {"superclass": "3", "subclass": "87"},
            calibration,
        )
        for row in payload["predictions"]:
            for level in ["superclass", "subclass"]:
                self.assertAlmostEqual(sum(row[f"{level}_probabilities"]), 1, places=6)
            superclass = max(range(3), key=row["superclass_probabilities"].__getitem__)
            subclass = max(range(4), key=row["subclass_probabilities"].__getitem__)
            if subclass != 3:
                self.assertEqual(self.model["parents"][subclass].item(), superclass)

    def test_zero_vectors_and_inconsistent_hierarchies_are_rejected(self):
        import torch

        from nndl.prototypes import build_prototypes

        with self.assertRaisesRegex(ValueError, "nonzero"):
            build_prototypes(torch.zeros_like(self.features), self.rows)
        rows = [dict(row) for row in self.rows]
        rows[1]["superclass_index"] = "1"
        with self.assertRaisesRegex(ValueError, "multiple superclasses"):
            build_prototypes(self.features, rows)

    def test_score_calibration_keeps_the_original_confidence_method(self):
        import torch

        from nndl.novelty import fit_confidence_calibrator, fit_score_calibrator, novelty_probability

        probabilities = torch.tensor([[0.99, 0.01], [0.95, 0.05], [0.51, 0.49], [0.55, 0.45]])
        labels = torch.tensor([False, False, True, True])
        original = fit_confidence_calibrator(probabilities, labels, 50, 0.05, 0.0001)
        scores = 1 - probabilities.max(1).values
        general = fit_score_calibrator(scores, labels, 50, 0.05, 0.0001, method=original["method"])
        self.assertEqual(original, general)
        self.assertLess(
            novelty_probability(torch.tensor([0.01]), general).item(),
            novelty_probability(torch.tensor([0.5]), general).item(),
        )


if __name__ == "__main__":
    unittest.main()
