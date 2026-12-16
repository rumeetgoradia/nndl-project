"""Exercise all-class refit, transferred calibration, and label-free export offline."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from nndl.final_model import all_class_orders, load_config, predict, sha, train, validate_predictions

ML = all(importlib.util.find_spec(name) for name in ["torch", "numpy", "transformers"])


class FinalValidationTests(unittest.TestCase):
    def test_requires_complete_mapping_and_valid_hierarchy(self):
        rows = [dict(path="a", sha256="a", superclass_index="0", subclass_index="10")]
        mappings = {
            "superclass": {"0": "bird", "3": "novel"},
            "subclass": {"10": "a", "20": "b", "87": "novel"},
        }
        novel = {"superclass": "3", "subclass": "87"}
        with self.assertRaisesRegex(ValueError, "every mapped"):
            all_class_orders(rows, mappings, novel)
        del mappings["subclass"]["20"]
        orders, parents = all_class_orders(rows, mappings, novel)
        self.assertEqual(orders["subclass"], ["10"])
        payload = dict(
            superclass_labels=["0", "3"],
            subclass_labels=["10", "87"],
            predictions=[
                dict(
                    path="a",
                    superclass_probabilities=[0.2, 0.8],
                    subclass_probabilities=[0.2, 0.8],
                    predicted_superclass_index="3",
                    predicted_subclass_index="10",
                )
            ],
        )
        with self.assertRaisesRegex(ValueError, "Hierarchy"):
            validate_predictions(payload, parents, novel)
        payload["predictions"][0]["predicted_subclass_index"] = "87"
        validate_predictions(payload, parents, novel)
        payload["predictions"][0]["subclass_probabilities"] = [0.2, 0.9]
        with self.assertRaisesRegex(ValueError, "probability"):
            validate_predictions(payload, parents, novel)

    def test_configuration_rejects_invalid_budget_and_paths(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.toml"
            text = (root / "configs/final_train.toml").read_text()
            config.write_text(text.replace("epochs = 97", "epochs = 0"))
            with self.assertRaisesRegex(ValueError, "epochs"):
                load_config(config, "train")
            config.write_text(text.replace('checkpoint = "heads.pt"', 'checkpoint = "../heads.pt"'))
            with self.assertRaisesRegex(ValueError, "Filenames"):
                load_config(config, "train")

    @unittest.skipUnless(ML, "Install the ml extra")
    def test_coarse_probability_anchor_prevents_degenerate_novel_mass(self):
        import torch

        from nndl.superclass import superclass_payload

        probabilities = {
            "superclass": torch.tensor([[1.0, 0.0], [0.9, 0.1]]),
            "subclass": torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        }
        gate = dict(threshold=0.01, probability_method="score_ratio")
        fine = dict(intercept=-2.0, slope=1.0, score_mean=0.0, score_scale=1.0)
        payload = superclass_payload(
            [{"path": "a"}, {"path": "b"}],
            {"superclass": ["0", "1"], "subclass": ["10", "20"]},
            probabilities,
            torch.tensor([0.0, 0.01]),
            torch.zeros(2),
            gate,
            fine,
            {"superclass": "3", "subclass": "87"},
        )
        self.assertEqual(payload["predictions"][0]["superclass_probabilities"][-1], 0)
        self.assertLess(payload["predictions"][0]["subclass_probabilities"][-1], 0.5)
        self.assertAlmostEqual(payload["predictions"][1]["superclass_probabilities"][-1], 0.5)


@unittest.skipUnless(ML, "Install the ml extra")
class FinalIntegrationTests(unittest.TestCase):
    def test_all_classes_refit_and_test_export_without_reusing_training_images(self):
        import numpy as np
        import torch
        from PIL import Image
        from test_training import make_groups, write_csv

        from nndl.training import train_from_config

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            images = base / "images"
            images.mkdir()
            groups, _ = make_groups()
            for i, row in enumerate(r for rows in groups.values() for r in rows):
                Image.new("RGB", (8, 8), (20 * i, 10 * i, 100)).save(images / row["path"])
                row["sha256"] = sha(images / row["path"])
            audit = [dict(r, width="8", height="8") for rows in groups.values() for r in rows]
            write_csv(base / "manifest.csv", audit)
            write_csv(base / "annotations.csv", audit)
            for key, rows in groups.items():
                write_csv(base / (key + ".csv"), rows)
            write_csv(
                base / "super.csv",
                [dict(index=i, **{"class": n}) for i, n in [("0", "bird"), ("1", "dog"), ("3", "novel")]],
            )
            write_csv(
                base / "sub.csv",
                [
                    dict(index=i, **{"class": n})
                    for i, n in [("10", "a"), ("20", "b"), ("30", "c"), ("40", "d"), ("87", "novel")]
                ],
            )

            def cache(path, rows):
                path.mkdir()
                matrix = np.asarray(
                    [
                        [1, 0]
                        if r.get("subclass_index") == "10"
                        else [0, 1]
                        if r.get("subclass_index") == "20"
                        else [2**-0.5, 2**-0.5]
                        for r in rows
                    ],
                    dtype=np.float32,
                )
                paths = [r["path"] for r in rows]
                np.savez_compressed(path / "features.npz", features=matrix, paths=np.asarray(paths))
                return dict(
                    normalize=True,
                    image_count=len(rows),
                    model="openai/clip-vit-base-patch32",
                    revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
                    selected_paths_sha256=__import__("hashlib")
                    .sha256(json.dumps(paths).encode())
                    .hexdigest(),
                ), matrix

            identity, matrix = cache(base / "cache", audit)
            identity["manifest_sha256"] = sha(base / "manifest.csv")
            (base / "cache/metadata.json").write_text(
                json.dumps(
                    dict(
                        identity=identity,
                        shape=list(matrix.shape),
                        features_sha256=sha(base / "cache/features.npz"),
                    )
                )
            )
            feature_text = (
                (root / "configs/features.toml")
                .read_text()
                .replace("../artifacts/audit/manifest.csv", "manifest.csv")
                .replace("../data/raw/train_images", "images")
                .replace("../artifacts/features/clip_vit_b32", "cache")
            )
            (base / "features.toml").write_text(feature_text)
            source_text = (
                (root / "configs/train_heads.toml")
                .read_text()
                .replace("../artifacts/runs/clip_frozen_seed42", "proxy")
                .replace('device = "auto"', 'device = "cpu"')
                .replace("epochs = 100", "epochs = 2")
                .replace("steps = 500", "steps = 5")
            )
            for key in groups:
                source_text = source_text.replace(
                    "../data/splits/subclass_seed42/" + key + ".csv", key + ".csv"
                )
            (base / "proxy.toml").write_text(source_text)
            train_from_config(base / "proxy.toml")
            (base / "data.toml").write_text("""[paths]
train_images = "images"
train_annotations = "annotations.csv"
superclass_mapping = "super.csv"
subclass_mapping = "sub.csv"
[outputs]
directory = "."
train_manifest = "manifest.csv"
""")
            final_text = (
                (root / "configs/final_train.toml")
                .read_text()
                .replace("../artifacts/runs/final_clip_all_classes", "final")
                .replace('split42 = "train_heads.toml"', 'one = "proxy.toml"')
                .replace('split43 = "train_heads_split43.toml"\n', "")
                .replace("epochs = 97", "epochs = 2")
                .replace("steps = 500", "steps = 5")
                .replace('device = "auto"', 'device = "cpu"')
            )
            (base / "final.toml").write_text(final_text)
            metadata = train(base / "final.toml")
            self.assertEqual(metadata["training_images"], len(audit))
            self.assertEqual(metadata["label_order"]["subclass"], ["10", "20", "30", "40"])
            checkpoint = torch.load(base / "final/heads.pt", map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["state_dict"]["subclass.weight"].shape, (4, 2))
            self.assertEqual(checkpoint["calibration"]["sources"][0]["prediction_occurrences"], 3)
            with self.assertRaisesRegex(ValueError, "already exists"):
                train(base / "final.toml")

            test_images = base / "test_images"
            test_images.mkdir()
            test_rows = []
            for i in range(2):
                image_path = test_images / f"test{i}.png"
                Image.new("RGB", (8, 8), (10 + i, 210, 20)).save(image_path)
                test_rows.append(dict(path=image_path.name, sha256=sha(image_path), width="8", height="8"))
            write_csv(base / "test_manifest.csv", test_rows)
            test_identity, test_matrix = cache(base / "test_cache", test_rows)
            test_identity["manifest_sha256"] = sha(base / "test_manifest.csv")
            (base / "test_cache/metadata.json").write_text(
                json.dumps(
                    dict(
                        identity=test_identity,
                        shape=list(test_matrix.shape),
                        features_sha256=sha(base / "test_cache/features.npz"),
                    )
                )
            )
            (base / "test_features.toml").write_text(
                feature_text.replace("manifest.csv", "test_manifest.csv")
                .replace('image_root = "images"', 'image_root = "test_images"')
                .replace('output_directory = "cache"', 'output_directory = "test_cache"')
            )
            write_csv(
                base / "example.csv", [dict(image=r["path"]) for r in test_rows] + [dict(image="missing.png")]
            )
            prediction_text = (
                (root / "configs/final_predict.toml")
                .read_text()
                .replace("../artifacts/runs/final_clip_all_classes", "final")
                .replace("features_test.toml", "test_features.toml")
                .replace("../data/raw/example_test_predictions.csv", "example.csv")
                .replace("../artifacts/predictions/final_clip_all_classes", "predictions")
                .replace('device = "auto"', 'device = "cpu"')
            )
            (base / "predict.toml").write_text(prediction_text)
            inference = predict(base / "predict.toml")
            self.assertIsNone(inference["accuracy"])
            self.assertEqual(inference["images"], 2)
            coverage = json.loads((base / "predictions/coverage.json").read_text())
            self.assertEqual(coverage["example_images_missing_from_test"], ["missing.png"])
            payload = json.loads((base / "predictions/predictions.json").read_text())
            self.assertEqual(payload["subclass_labels"], ["10", "20", "30", "40", "87"])
            self.assertEqual(len(payload["predictions"]), 2)
            validate_predictions(payload, checkpoint["subclass_parents"], checkpoint["novel_ids"])
            with self.assertRaisesRegex(ValueError, "already exists"):
                predict(base / "predict.toml")
            (base / "predict.toml").write_text(
                prediction_text.replace(
                    'output_directory = "predictions"', 'output_directory = "corrupt_export"'
                )
            )
            (base / "final/heads.pt").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                predict(base / "predict.toml")


if __name__ == "__main__":
    unittest.main()
