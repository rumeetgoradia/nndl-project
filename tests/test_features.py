"""Offline feature-pipeline checks with tiny local models and temporary images."""

import csv
import hashlib
import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from nndl.augmentation import INDEX_FIELDS, sha256_file, view_path
from nndl.features import (
    FeatureConfig,
    augmentation_rows,
    encode_batches,
    extract_features,
    load_feature_cache,
    load_feature_config,
    verified_rows,
    verify_image_rows,
)
from nndl.runtime import select_device

ML_AVAILABLE = all(importlib.util.find_spec(name) for name in ["torch", "transformers", "numpy"])


class FeatureFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "images"
        self.root.mkdir()
        rows = []
        for name, color in [("a.png", "red"), ("b.png", "blue"), ("c.png", "green")]:
            path = self.root / name
            Image.new("RGB", (64, 64), color).save(path)
            rows.append(
                {
                    "path": name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "width": "64",
                    "height": "64",
                }
            )
        self.manifest = self.base / "audit.csv"
        with self.manifest.open("w", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(reversed(rows))
        self.config = FeatureConfig(
            self.manifest,
            self.root,
            self.base / "features",
            self.base / "models",
            "openai/clip-vit-base-patch32",
            "0" * 40,
            "cpu",
            2,
            True,
            True,
            "vectors.npz",
            "provenance.json",
        )


class FeatureConfigTests(FeatureFixture):
    def test_current_hashes_and_stable_row_order(self):
        self.assertEqual([row["path"] for row in verified_rows(self.config)], ["a.png", "b.png", "c.png"])
        self.assertEqual(len(verified_rows(self.config, limit=2)), 2)
        (self.root / "a.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed since the audit"):
            verified_rows(self.config)

    def test_augmentation_indexes_share_rows_and_reject_changed_files(self) -> None:
        image_root = self.base / "augmented"
        rows: dict[str, dict[str, str]] = {}
        for source in ("a.png", "b.png", "c.png"):
            relative = view_path(source, "flip")
            target = image_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            original = self.root / source
            target.write_bytes(original.read_bytes())
            rows[source] = {
                "source_path": source,
                "source_sha256": sha256_file(original),
                "variant": "flip",
                "path": relative,
                "sha256": sha256_file(target),
            }

        input_hashes: dict[str, str] = {}
        for name, sources in (("split42", ("a.png", "b.png")), ("split43", ("b.png", "c.png"))):
            index = image_root / f"{name}.csv"
            with index.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=INDEX_FIELDS)
                writer.writeheader()
                writer.writerows(rows[source] for source in sources)
            input_hashes[name] = sha256_file(index)
        audit_hash = sha256_file(self.manifest)
        (image_root / "metadata.json").write_text(
            json.dumps(
                {
                    "identity": {
                        "audit_manifest_sha256": audit_hash,
                        "training_manifest_sha256": input_hashes,
                    },
                    "index_sha256": input_hashes,
                }
            )
        )
        config = replace(self.config, image_root=image_root, augmentation_indexes=("split42", "split43"))
        indexed, provenance = augmentation_rows(config, audit_hash)
        verified = verify_image_rows(indexed, image_root, 0, "augmentation")
        self.assertEqual([row["path"] for row in verified], sorted(row["path"] for row in rows.values()))
        self.assertEqual(provenance["index_sha256"], input_hashes)

        (image_root / rows["a.png"]["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed since augmentation"):
            verify_image_rows(indexed, image_root, 0, "augmentation")
        (image_root / "split43.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "index checksum mismatch"):
            augmentation_rows(config, audit_hash)

    def test_invalid_configuration_and_path_escape(self):
        for config in [
            replace(self.config, revision="main"),
            replace(self.config, batch_size=0),
            replace(self.config, device="magic"),
            replace(self.config, output_directory=self.root),
            replace(self.config, metadata_name="vectors.npz"),
        ]:
            with self.assertRaises(ValueError):
                config.validate()
        text = self.manifest.read_text().replace("a.png", "../outside.png")
        self.manifest.write_text(text)
        with self.assertRaisesRegex(ValueError, "escapes"):
            verified_rows(self.config)

    def test_paths_resolve_relative_to_config(self):
        path = self.base / "features.toml"
        path.write_text("""[paths]
manifest = "audit.csv"
image_root = "images"
output_directory = "features"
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
features = "vectors.npz"
metadata = "provenance.json"
""")
        config = load_feature_config(path)
        self.assertEqual(config.image_root, self.root.resolve())
        self.assertEqual(config.device, "auto")

    def test_device_priority_and_unavailable_override(self):
        for cuda, mps, expected in [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]:
            fake = SimpleNamespace(
                cuda=SimpleNamespace(is_available=lambda: cuda),
                backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
                device=lambda name: name,
            )
            with patch.dict("sys.modules", {"torch": fake}):
                self.assertEqual(select_device(), expected)
                self.assertEqual(select_device("cpu"), "cpu")
                if not cuda:
                    with self.assertRaisesRegex(ValueError, "unavailable"):
                        select_device("cuda")


@unittest.skipUnless(ML_AVAILABLE, "Install the ml extra for encoder/cache integration tests")
class FeatureIntegrationTests(FeatureFixture):
    def tiny_model_and_processor(self):
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection

        torch.manual_seed(0)
        model = CLIPVisionModelWithProjection(
            CLIPVisionConfig(
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                image_size=32,
                patch_size=16,
                projection_dim=8,
            )
        )
        processor = CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32})
        return model, processor

    def test_real_forward_batches_normalization_and_freezing(self):
        import numpy as np

        model, processor = self.tiny_model_and_processor()
        matrix = encode_batches(
            verified_rows(self.config), self.root, model, processor, select_device("cpu"), 2, True
        )
        self.assertEqual(matrix.shape, (3, 8))
        self.assertEqual(matrix.dtype, np.float32)
        self.assertTrue(np.allclose(np.linalg.norm(matrix, axis=1), 1))
        self.assertFalse(model.training)
        self.assertTrue(
            all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters())
        )

    def test_atomic_cache_reuse_integrity_and_settings_mismatch(self):
        model, processor = self.tiny_model_and_processor()
        with (
            patch("transformers.CLIPImageProcessor.from_pretrained", return_value=processor),
            patch("transformers.CLIPVisionModelWithProjection.from_pretrained", return_value=model) as load,
        ):
            metadata = extract_features(self.config)
            self.assertEqual(metadata, extract_features(self.config))
            self.assertEqual(load.call_count, 1)
            matrix, paths, stored = load_feature_cache(
                self.config.output_directory, "vectors.npz", "provenance.json"
            )
            self.assertEqual(paths, ["a.png", "b.png", "c.png"])
            self.assertEqual(matrix.shape, (3, 8))
            self.assertEqual(stored, metadata)
            with self.assertRaisesRegex(ValueError, "different inputs/settings"):
                extract_features(replace(self.config, normalize=False))
        vector_path = self.config.output_directory / "vectors.npz"
        vector_path.write_bytes(vector_path.read_bytes() + b"corruption")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_feature_cache(self.config.output_directory, "vectors.npz", "provenance.json")

    def test_failed_extraction_leaves_no_completed_cache(self):
        model, processor = self.tiny_model_and_processor()
        with (
            patch("transformers.CLIPImageProcessor.from_pretrained", return_value=processor),
            patch("transformers.CLIPVisionModelWithProjection.from_pretrained", return_value=model),
            patch("nndl.features.encode_batches", side_effect=RuntimeError("interrupted")),
        ):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                extract_features(self.config)
        self.assertFalse(self.config.output_directory.exists())


if __name__ == "__main__":
    unittest.main()
