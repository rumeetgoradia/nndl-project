"""Known-only gates, evaluation-only unknown superclasses, and coupled decisions."""

import csv
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from nndl.superclass_config import load_superclass_config
from nndl.training import validate_partitions

ML_AVAILABLE = all(importlib.util.find_spec(name) for name in ["torch", "numpy"])


def write_csv(path, rows):
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class SuperclassDataTests(unittest.TestCase):
    def test_unknown_superclasses_are_evaluation_only_with_both_targets_novel(self):
        rows = []
        for path, superclass, subclass in [
            ("train_a", "0", "10"),
            ("train_b", "1", "20"),
            ("unknown", "2", "30"),
        ]:
            rows.append(
                {
                    "path": path,
                    "sha256": hashlib.sha256(path.encode()).hexdigest(),
                    "superclass_index": superclass,
                    "subclass_index": subclass,
                    "target_superclass_index": "3" if superclass == "2" else superclass,
                    "target_subclass_index": "87" if superclass == "2" else subclass,
                }
            )
        groups = {"train": rows[:2], "evaluation": rows[2:]}
        paths = [row["path"] for row in rows]
        novel = {"superclass": "3", "subclass": "87"}
        validate_partitions(groups, rows, paths, novel, allow_novel_superclasses=True)
        with self.assertRaisesRegex(ValueError, "subclass novelty only"):
            validate_partitions(groups, rows, paths, novel)
        with self.assertRaisesRegex(ValueError, "evaluation-only"):
            validate_partitions(
                {"train": rows[:2], "calibration": rows[2:]},
                rows,
                paths,
                novel,
                allow_novel_superclasses=True,
            )
        invalid = [dict(row) for row in rows]
        invalid[2]["target_subclass_index"] = "30"
        with self.assertRaisesRegex(ValueError, "novel at both"):
            validate_partitions(
                {"train": invalid[:2], "evaluation": invalid[2:]},
                rows,
                paths,
                novel,
                allow_novel_superclasses=True,
            )

    def test_config_paths_and_gate_settings(self):
        template = Path(__file__).resolve().parents[1] / "configs/superclass_experiments.toml"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.toml"
            path.write_text(template.read_text())
            config = load_superclass_config(path)
            self.assertEqual(config.folds["bird"], Path(directory).resolve() / "superclass_bird.toml")
            self.assertEqual(config.methods, ["heads", "prototypes"])
            path.write_text(template.read_text().replace("known_acceptance = 0.95", "known_acceptance = 1.5"))
            with self.assertRaisesRegex(ValueError, "between 0 and 1"):
                load_superclass_config(path)


@unittest.skipUnless(ML_AVAILABLE, "Install the ml extra for superclass tests")
class SuperclassModelTests(unittest.TestCase):
    def test_known_quantile_gate_and_ties(self):
        import torch

        from nndl.superclass import fit_known_gate

        gate = fit_known_gate(torch.tensor([0.0, 0.1, 0.2, 0.3]), 0.75, 1.0, 1e-6)
        self.assertAlmostEqual(gate["threshold"], 0.2)
        self.assertEqual(gate["validation_known_acceptance"], 0.75)
        self.assertEqual(gate["unknown_superclass_examples_used"], 0)
        tied = fit_known_gate(torch.zeros(4), 0.95, 1.0, 1e-6)
        self.assertEqual(tied["validation_known_acceptance"], 1)
        self.assertEqual(tied["width"], 1e-6)

    def test_superclass_rejection_forces_both_decisions_novel(self):
        import torch

        from nndl.superclass import superclass_payload

        orders = {"superclass": ["0", "1"], "subclass": ["10", "20"]}
        probabilities = {
            "superclass": torch.tensor([[0.9, 0.1], [0.1, 0.9], [0.9, 0.1]]),
            "subclass": torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
        }
        fine = {"intercept": 0.0, "slope": 2.0, "score_mean": 0.5, "score_scale": 0.1}
        payload = superclass_payload(
            [{"path": str(i)} for i in range(3)],
            orders,
            probabilities,
            torch.tensor([0.0, 1.0, 0.0]),
            torch.tensor([0.0, 0.0, 1.0]),
            {"threshold": 0.5, "width": 0.1},
            fine,
            {"superclass": "3", "subclass": "87"},
        )
        first, second, third = payload["predictions"]
        self.assertEqual(
            (first["predicted_superclass_index"], first["predicted_subclass_index"]), ("0", "10")
        )
        self.assertEqual(
            (second["predicted_superclass_index"], second["predicted_subclass_index"]), ("3", "87")
        )
        self.assertEqual(
            (third["predicted_superclass_index"], third["predicted_subclass_index"]), ("0", "87")
        )
        for row in payload["predictions"]:
            self.assertAlmostEqual(sum(row["superclass_probabilities"]), 1, places=6)
            self.assertAlmostEqual(sum(row["subclass_probabilities"]), 1, places=6)
            self.assertGreaterEqual(row["subclass_probabilities"][-1], row["superclass_probabilities"][-1])

    def test_full_fold_with_both_methods(self):
        import numpy as np
        import torch

        from nndl.superclass import run_superclass_experiments

        templates = Path(__file__).resolve().parents[1] / "configs"
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            audit = []
            for superclass in range(3):
                for child in range(4):
                    for image in range(5):
                        path = f"{superclass}_{child}_{image}.jpg"
                        audit.append(
                            {
                                "path": path,
                                "sha256": hashlib.sha256(path.encode()).hexdigest(),
                                "width": "64",
                                "height": "64",
                                "superclass_index": str(superclass),
                                "subclass_index": str(4 * superclass + child),
                            }
                        )
            write_csv(base / "audit.csv", audit)
            matrix = np.zeros((len(audit), 15), dtype=np.float32)
            for i, row in enumerate(audit):
                matrix[i, int(row["superclass_index"])] = 1
                matrix[i, 3 + int(row["subclass_index"])] = 1
            matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
            paths = [row["path"] for row in audit]
            cache = base / "cache"
            cache.mkdir()
            np.savez_compressed(cache / "features.npz", features=matrix, paths=np.asarray(paths))
            identity = {
                "normalize": True,
                "image_count": len(paths),
                "manifest_sha256": hashlib.sha256((base / "audit.csv").read_bytes()).hexdigest(),
                "selected_paths_sha256": hashlib.sha256(json.dumps(paths).encode()).hexdigest(),
            }
            (cache / "metadata.json").write_text(
                json.dumps(
                    {
                        "identity": identity,
                        "shape": list(matrix.shape),
                        "features_sha256": hashlib.sha256((cache / "features.npz").read_bytes()).hexdigest(),
                    }
                )
            )
            feature_text = (templates / "features.toml").read_text()
            for old, new in [
                ('"../artifacts/audit/manifest.csv"', '"audit.csv"'),
                ('"../artifacts/features/clip_vit_b32"', '"cache"'),
                ('"../data/raw/train_images"', '"images"'),
                ('"../checkpoints/huggingface"', '"models"'),
            ]:
                feature_text = feature_text.replace(old, new)
            (base / "features.toml").write_text(feature_text)
            (base / "heads.toml").write_text(
                (templates / "train_heads.toml").read_text().replace("epochs = 100", "epochs = 3")
            )
            (base / "prototypes.toml").write_text((templates / "prototypes.toml").read_text())
            split_text = (templates / "superclass_reptile.toml").read_text()
            for old, new in [
                ('"../artifacts/audit/manifest.csv"', '"audit.csv"'),
                ('"../data/splits/superclass_reptile_seed42"', '"split"'),
                ("calibration_unknown_per_superclass = 5", "calibration_unknown_per_superclass = 1"),
                ("evaluation_unknown_per_superclass = 5", "evaluation_unknown_per_superclass = 1"),
            ]:
                split_text = split_text.replace(old, new)
            (base / "fold.toml").write_text(split_text)
            experiment = (templates / "superclass_experiments.toml").read_text()
            experiment = experiment.replace(
                'heads_config = "train_heads.toml"', 'heads_config = "heads.toml"'
            ).replace('"../artifacts/runs/superclass_seed42"', '"run"')
            experiment = experiment.replace(
                'bird = "superclass_bird.toml"\ndog = "superclass_dog.toml"\nreptile = "superclass_reptile.toml"',
                'heldout = "fold.toml"',
            )
            experiment = experiment.replace('device = "auto"', 'device = "cpu"').replace(
                "steps = 500", "steps = 10"
            )
            config = base / "experiment.toml"
            config.write_text(experiment)
            result = run_superclass_experiments(config)
            for method in ["heads", "prototypes"]:
                self.assertEqual(result["heldout"][method]["superclass"]["novel"]["count"], 20)
                self.assertEqual(result["heldout"][method]["hierarchy"]["violations"], 0)
                checkpoint = torch.load(
                    base / "run" / "heldout" / method / "model.pt", map_location="cpu", weights_only=True
                )
                self.assertEqual(len(checkpoint["label_order"]["superclass"]), 2)
                self.assertNotIn("2", checkpoint["label_order"]["superclass"])
            self.assertEqual(result, json.loads((base / "run/summary.json").read_text()))
            with self.assertRaisesRegex(ValueError, "already exists"):
                run_superclass_experiments(config)


if __name__ == "__main__":
    unittest.main()
