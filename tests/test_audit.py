"""Small fixtures cover data integrity failures without using the course dataset."""

import csv
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from PIL import Image

from nndl.audit import audit
from nndl.config import AuditConfig, load_config


def write_csv(path, fields, rows):
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.train = self.base / "pictures"
        self.test = self.base / "unlabeled"
        self.train.mkdir()
        self.test.mkdir()
        self.annotations = self.base / "labels.csv"
        self.super_map = self.base / "coarse.csv"
        self.sub_map = self.base / "fine.csv"
        write_csv(
            self.super_map, ["index", "class"], [{"index": 4, "class": "dog"}, {"index": 9, "class": "bird"}]
        )
        write_csv(self.sub_map, ["index", "class"], [{"index": 12, "class": "beagle"}])
        self.rows = [{"image": "a.png", "superclass_index": 4, "subclass_index": 12}]
        self.write_annotations()
        Image.new("RGB", (8, 8), "red").save(self.train / "a.png")
        self.config = AuditConfig(
            train_images=self.train,
            train_annotations=self.annotations,
            superclass_mapping=self.super_map,
            subclass_mapping=self.sub_map,
            output_directory=self.base / "results",
            train_manifest="custom.csv",
        )

    def write_annotations(self):
        write_csv(self.annotations, ["image", "superclass_index", "subclass_index"], self.rows)

    def test_custom_filenames_and_mapping_ids(self):
        result = audit(self.config)
        self.assertEqual(result["superclass_counts"], {"dog": 1})
        self.assertEqual(result["subclass_to_superclass"], {"12": "4"})
        self.assertTrue((self.config.output_directory / "custom.csv").exists())

    def test_missing_and_corrupt_images_are_reported(self):
        self.rows.extend(
            [
                {"image": "missing.png", "superclass_index": 4, "subclass_index": 12},
                {"image": "bad.png", "superclass_index": 4, "subclass_index": 12},
            ]
        )
        self.write_annotations()
        (self.train / "bad.png").write_bytes(b"not an image")
        result = audit(self.config)
        self.assertEqual({error["path"] for error in result["errors"]}, {"missing.png", "bad.png"})

    def test_duplicates_and_submission_mismatch(self):
        (self.test / "b.png").write_bytes((self.train / "a.png").read_bytes())
        example = self.base / "example.csv"
        write_csv(example, ["image"], [{"image": "b.png"}, {"image": "extra.png"}])
        result = audit(replace(self.config, test_images=self.test, example_predictions=example))
        self.assertEqual(len(result["test"]["train_test_exact_duplicates"]), 1)
        self.assertEqual(result["test"]["example_names_missing_from_test"], ["extra.png"])

    def test_inconsistent_hierarchy_is_rejected(self):
        self.rows.append({"image": "b.png", "superclass_index": 9, "subclass_index": 12})
        self.write_annotations()
        with self.assertRaisesRegex(ValueError, "multiple superclasses"):
            audit(self.config)

    def test_unknown_label_is_rejected(self):
        self.rows[0]["subclass_index"] = 999
        self.write_annotations()
        with self.assertRaisesRegex(ValueError, "Unmapped class"):
            audit(self.config)

    def test_paths_and_outputs_are_validated(self):
        self.rows[0]["image"] = "../escape.png"
        self.write_annotations()
        with self.assertRaisesRegex(ValueError, "flat image filename"):
            audit(self.config)
        with self.assertRaisesRegex(ValueError, "outside image"):
            audit(replace(self.config, output_directory=self.train))
        with self.assertRaisesRegex(ValueError, "distinct"):
            audit(replace(self.config, summary="custom.csv"))

    def test_config_paths_are_relative_to_config_file(self):
        directory = self.base / "settings"
        directory.mkdir()
        path = directory / "data.toml"
        path.write_text("""[paths]
train_images = "../pictures"
train_annotations = "../labels.csv"
superclass_mapping = "../coarse.csv"
subclass_mapping = "../fine.csv"
[outputs]
directory = "../results"
""")
        config = load_config(path)
        self.assertEqual(config.train_images, self.train.resolve())
        self.assertEqual(audit(config)["image_count"], 1)
        path.write_text(path.read_text().replace("train_images", "train_imags"))
        with self.assertRaisesRegex(ValueError, "requires"):
            load_config(path)


if __name__ == "__main__":
    unittest.main()
