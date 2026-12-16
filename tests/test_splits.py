"""Check experimental isolation and reproducibility on a tiny synthetic manifest."""

import csv
import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from nndl.splits import SplitConfig, SplitSettings, generate_splits, load_split_config, save_splits


def fixture_rows(superclasses=2):
    rows = []
    for superclass in range(superclasses):
        for subclass in range(6):
            for image in range(10):
                name = f"{superclass}_{subclass}_{image}.jpg"
                rows.append(
                    {
                        "path": name,
                        "sha256": hashlib.sha256(name.encode()).hexdigest(),
                        "width": "64",
                        "height": "64",
                        "superclass_index": str(superclass),
                        "subclass_index": str(superclass * 6 + subclass),
                    }
                )
    return rows


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.rows = fixture_rows()
        self.settings = SplitSettings(42, 1, 1, 0.2, 0.2, "99")

    def test_partitions_are_complete_and_disjoint_by_image_and_hash(self):
        partitions, metadata = generate_splits(self.rows, self.settings)
        paths, hashes = set(), set()
        for subset in partitions.values():
            self.assertFalse(paths & {row["path"] for row in subset})
            self.assertFalse(hashes & {row["sha256"] for row in subset})
            paths.update(row["path"] for row in subset)
            hashes.update(row["sha256"] for row in subset)
        self.assertEqual(len(paths), len(self.rows))
        self.assertEqual(metadata["counts"]["train"], {"total": 48, "seen": 48})
        self.assertEqual(metadata["counts"]["calibration"], {"total": 36, "seen": 16, "novel_subclass": 20})

    def test_unknown_classes_do_not_leak_and_targets_preserve_original_ids(self):
        partitions, metadata = generate_splits(self.rows, self.settings)
        roles = metadata["class_roles"]
        self.assertFalse(set(roles["known"]) & set(roles["calibration_unknown"]))
        self.assertFalse(set(roles["known"]) & set(roles["evaluation_unknown"]))
        self.assertFalse(set(roles["calibration_unknown"]) & set(roles["evaluation_unknown"]))
        for name, subset in partitions.items():
            for row in subset:
                self.assertEqual(row["target_superclass_index"], row["superclass_index"])
                if row["novelty"] == "novel_subclass":
                    self.assertNotEqual(name, "train")
                    self.assertEqual(row["target_subclass_index"], "99")
                    self.assertIn(row["subclass_index"], roles[f"{name}_unknown"])
                else:
                    self.assertEqual(row["target_subclass_index"], row["subclass_index"])
                    self.assertIn(row["subclass_index"], roles["known"])

    def test_seed_and_input_order(self):
        first = generate_splits(self.rows, self.settings)
        self.assertEqual(first, generate_splits(list(reversed(self.rows)), self.settings))
        other = generate_splits(self.rows, replace(self.settings, seed=7))
        self.assertNotEqual(first[0], other[0])

    def test_duplicate_files_and_unaudited_images_are_rejected(self):
        duplicate = [dict(row) for row in self.rows]
        duplicate[1]["sha256"] = duplicate[0]["sha256"]
        with self.assertRaisesRegex(ValueError, "duplicate images"):
            generate_splits(duplicate, self.settings)
        corrupt = [dict(row) for row in self.rows]
        corrupt[0]["width"] = ""
        with self.assertRaisesRegex(ValueError, "not passed the audit"):
            generate_splits(corrupt, self.settings)

    def test_invalid_settings_and_small_classes_fail(self):
        for settings in [
            replace(self.settings, known_evaluation_fraction=0.9),
            replace(self.settings, seed=True),
            replace(self.settings, calibration_unknown_per_superclass=6),
            replace(self.settings, novel_subclass_index="0"),
        ]:
            with self.assertRaises(ValueError):
                generate_splits(self.rows, settings)
        sparse = [row for row in self.rows if row["path"].endswith("_0.jpg")]
        with self.assertRaisesRegex(ValueError, "too few images"):
            generate_splits(sparse, self.settings)

    def test_config_paths_and_output_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            config = base / "split.toml"
            config.write_text("""[paths]
manifest = "audit.csv"
output_directory = "results"
[split]
seed = 42
calibration_unknown_per_superclass = 1
evaluation_unknown_per_superclass = 1
known_calibration_fraction = 0.2
known_evaluation_fraction = 0.2
novel_subclass_index = "99"
[outputs]
train = "fit.csv"
calibration = "tune.csv"
evaluation = "score.csv"
metadata = "recipe.json"
""")
            parsed = load_split_config(config)
            self.assertEqual(parsed.manifest, (base / "audit.csv").resolve())
            self.assertEqual(parsed.output_names["train"], "fit.csv")
            config.write_text(
                config.read_text()
                .replace('train = "fit.csv"', 'train = "audit.csv"')
                .replace('output_directory = "results"', 'output_directory = "."')
            )
            with self.assertRaisesRegex(ValueError, "overwrite"):
                load_split_config(config)

    def test_outputs_are_repeatable_and_cannot_be_silently_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            manifest = base / "audit.csv"
            with manifest.open("w", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)
            config = SplitConfig(
                manifest,
                base / "results",
                self.settings,
                {
                    **{key: f"{key}.csv" for key in ("train", "calibration", "evaluation")},
                    "metadata": "metadata.json",
                },
            )
            first = save_splits(config)
            payloads = {path.name: path.read_bytes() for path in config.output_directory.iterdir()}
            self.assertEqual(first, save_splits(config))
            with self.assertRaisesRegex(ValueError, "Refusing to replace"):
                save_splits(replace(config, settings=replace(self.settings, seed=7)))
            self.assertEqual(
                payloads, {path.name: path.read_bytes() for path in config.output_directory.iterdir()}
            )

    def test_superclass_is_evaluation_only_with_both_targets_novel(self):
        rows = fixture_rows(superclasses=3)
        settings = replace(self.settings, held_out_superclass_index="2", novel_superclass_index="3")
        partitions, metadata = generate_splits(rows, settings)
        for partition in ["train", "calibration"]:
            self.assertNotIn("2", {row["superclass_index"] for row in partitions[partition]})
        unknown = [row for row in partitions["evaluation"] if row["superclass_index"] == "2"]
        self.assertEqual(len(unknown), 60)
        for row in unknown:
            self.assertEqual(row["novelty"], "novel_superclass")
            self.assertEqual((row["target_superclass_index"], row["target_subclass_index"]), ("3", "99"))
        self.assertEqual(sum(map(len, partitions.values())), len(rows))
        self.assertEqual(metadata["protocol"], "held_out_superclass")
        self.assertEqual((partitions, metadata), generate_splits(list(reversed(rows)), settings))

    def test_invalid_superclass_settings_are_rejected(self):
        for settings in [
            replace(self.settings, held_out_superclass_index="2"),
            replace(self.settings, held_out_superclass_index="9", novel_superclass_index="3"),
            replace(self.settings, held_out_superclass_index="2", novel_superclass_index="0"),
        ]:
            with self.assertRaises(ValueError):
                generate_splits(fixture_rows(3), settings)


if __name__ == "__main__":
    unittest.main()
