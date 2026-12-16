"""Known solutions and tiny fixtures verify training, calibration, and isolation."""

import csv
import hashlib
import importlib.util
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from nndl.training import train_from_config, validate_partitions
from nndl.training_config import load_training_config

ML_AVAILABLE = all(importlib.util.find_spec(name) for name in ["torch", "numpy", "transformers"])


def make_groups():
    groups = {key: [] for key in ["train", "calibration", "evaluation"]}
    for partition in groups:
        for superclass, subclass in [("0", "10"), ("1", "20")]:
            path = f"{partition}_{subclass}.jpg"
            groups[partition].append(
                {
                    "path": path,
                    "sha256": hashlib.sha256(path.encode()).hexdigest(),
                    "superclass_index": superclass,
                    "subclass_index": subclass,
                    "target_superclass_index": superclass,
                    "target_subclass_index": subclass,
                }
            )
        if partition != "train":
            subclass = "30" if partition == "calibration" else "40"
            path = f"{partition}_unknown.jpg"
            groups[partition].append(
                {
                    "path": path,
                    "sha256": hashlib.sha256(path.encode()).hexdigest(),
                    "superclass_index": "0",
                    "subclass_index": subclass,
                    "target_superclass_index": "0",
                    "target_subclass_index": "87",
                }
            )
    audit = [dict(row, width="64", height="64") for rows in groups.values() for row in rows]
    return groups, audit


def write_csv(path, rows):
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class PartitionTests(unittest.TestCase):
    def test_valid_partitions_and_integrity_errors(self):
        groups, audit = make_groups()
        paths = [row["path"] for row in audit]
        novel = {"superclass": "3", "subclass": "87"}
        validate_partitions(groups, audit, paths, novel)
        altered = deepcopy(groups)
        altered["evaluation"][0]["sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "differs from audited"):
            validate_partitions(altered, audit, paths, novel)
        altered = deepcopy(groups)
        altered["evaluation"].append(altered["train"][0])
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_partitions(altered, audit, paths, novel)
        altered = deepcopy(groups)
        altered["calibration"][-1]["subclass_index"] = "10"
        with self.assertRaises(ValueError):
            validate_partitions(altered, audit, paths, novel)

    def test_configuration_rejects_invalid_settings_and_output_names(self):
        template = Path(__file__).resolve().parents[1] / "configs/train_heads.toml"
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.toml"
            config.write_text(template.read_text().replace("epochs = 100", "epochs = 0"))
            with self.assertRaisesRegex(ValueError, "positive integer"):
                load_training_config(config)
            config.write_text(
                template.read_text().replace('history = "history.json"', 'history = "metrics.json"')
            )
            with self.assertRaisesRegex(ValueError, "distinct"):
                load_training_config(config)


@unittest.skipUnless(ML_AVAILABLE, "Install the ml extra for training tests")
class TrainingIntegrationTests(unittest.TestCase):
    def test_training_views_are_repeatable_and_stay_with_their_source(self) -> None:
        import torch

        from nndl.training import choose_training_views

        originals = torch.arange(32, dtype=torch.float32).reshape(-1, 1)
        variants = originals.unsqueeze(1) + torch.tensor([100, 200, 300]).reshape(1, 3, 1)
        first = choose_training_views(originals, variants, 0.5, torch.Generator().manual_seed(43))
        second = choose_training_views(originals, variants, 0.5, torch.Generator().manual_seed(43))
        allowed = torch.cat([originals.unsqueeze(1), variants], dim=1)
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(first.shape, originals.shape)
        self.assertTrue((allowed == first.unsqueeze(1)).any(dim=1).all())
        self.assertTrue((first == originals).any())
        self.assertTrue((first != originals).any())

    def test_monotone_calibration_improves_separable_examples(self):
        import torch

        from nndl.novelty import calibrated_probabilities, fit_confidence_calibrator

        probabilities = torch.tensor([[0.99, 0.01], [0.95, 0.05], [0.51, 0.49], [0.55, 0.45]])
        is_novel = torch.tensor([False, False, True, True])
        calibration = fit_confidence_calibrator(probabilities, is_novel, 200, 0.05, 0.0001)
        output = calibrated_probabilities(probabilities, calibration)
        self.assertLess(calibration["binary_cross_entropy"], 0.1)
        self.assertTrue(torch.allclose(output.sum(1), torch.ones(4)))
        self.assertTrue(torch.all(output[:2, -1] < output[2:, -1]))
        self.assertGreaterEqual(calibration["slope"], 0)
        with self.assertRaisesRegex(ValueError, "both known and novel"):
            fit_confidence_calibrator(probabilities, torch.zeros(4, dtype=torch.bool), 10, 0.05, 0)

    def test_complete_run_saves_reloadable_checkpoint_and_probability_reports(self):
        import numpy as np
        import torch

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            groups, audit = make_groups()
            for name, rows in groups.items():
                write_csv(base / f"{name}.csv", rows)
            write_csv(base / "audit.csv", audit)
            cache = base / "cache"
            cache.mkdir()
            paths = [row["path"] for row in audit]
            matrix = np.asarray(
                [
                    [1, 0]
                    if row["subclass_index"] == "10"
                    else [0, 1]
                    if row["subclass_index"] == "20"
                    else [0.70710677, 0.70710677]
                    for row in audit
                ],
                dtype=np.float32,
            )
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
            (base / "features.toml").write_text("""[paths]
manifest = "audit.csv"
image_root = "images"
output_directory = "cache"
model_cache = "models"
[model]
name = "openai/clip-vit-base-patch32"
revision = "0000000000000000000000000000000000000000"
[inference]
device = "auto"
batch_size = 2
normalize = true
local_files_only = true
[outputs]
features = "features.npz"
metadata = "metadata.json"
""")
            template = Path(__file__).resolve().parents[1] / "configs/train_heads.toml"
            text = template.read_text()
            replacements = {
                '"../data/splits/subclass_seed42/train.csv"': '"train.csv"',
                '"../data/splits/subclass_seed42/calibration.csv"': '"calibration.csv"',
                '"../data/splits/subclass_seed42/evaluation.csv"': '"evaluation.csv"',
                '"../artifacts/runs/clip_frozen_seed42"': '"run"',
                'device = "auto"': 'device = "cpu"',
                "epochs = 100": "epochs = 20",
                "learning_rate = 0.01": "learning_rate = 0.1",
                "steps = 500": "steps = 50",
            }
            for old, new in replacements.items():
                text = text.replace(old, new)
            config = base / "train.toml"
            config.write_text(text)
            report = train_from_config(config)
            self.assertEqual(report["subclass"]["overall"]["count"], 3)
            history = json.loads((base / "run/history.json").read_text())
            self.assertLess(history[-1]["training_loss"], history[0]["training_loss"])
            checkpoint = torch.load(base / "run/heads.pt", map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["label_order"]["subclass"], ["10", "20"])
            self.assertEqual(checkpoint["feature_dimension"], 2)
            self.assertEqual(checkpoint["state_dict"]["subclass.weight"].shape, (2, 2))
            self.assertEqual(report, json.loads((base / "run/metrics.json").read_text()))
            with self.assertRaisesRegex(ValueError, "already exists"):
                train_from_config(config)


if __name__ == "__main__":
    unittest.main()
