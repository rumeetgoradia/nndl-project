"""Check training eligibility and integrity of shared augmentation views."""

import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from PIL import Image

from nndl.augmentation import AugmentationConfig, generate_augmentations, sha256_file, view_path
from nndl.splits import SplitConfig, SplitSettings
from nndl.tables import read_csv


class AugmentationTests(unittest.TestCase):
    def test_views_are_reproducible_and_indexed_only_for_their_training_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_root = root / "raw"
            image_root.mkdir()
            audit = root / "audit.csv"
            hashes: dict[str, str] = {}
            for i in range(4):
                name = f"{i}.png"
                image = Image.new("RGB", (8, 8), (i, 0, 0))
                image.paste((0, 255, 0), (0, 0, 3, 8))
                image.save(image_root / name)
                hashes[name] = sha256_file(image_root / name)
            with audit.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["path", "sha256"])
                writer.writerows(hashes.items())

            def make_split(name: str, sources: tuple[str, ...]) -> SplitConfig:
                directory = root / name
                directory.mkdir()
                train = directory / "train.csv"
                with train.open("w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(["path", "sha256", "partition", "novelty"])
                    writer.writerows((source, hashes[source], "train", "seen") for source in sources)
                (directory / "metadata.json").write_text(
                    json.dumps(
                        {
                            "manifest_sha256": sha256_file(audit),
                            "output_sha256": {train.name: sha256_file(train)},
                        }
                    )
                )
                return SplitConfig(
                    audit,
                    directory,
                    SplitSettings(42, 1, 1, 0.1, 0.1, "87"),
                    {
                        "train": "train.csv",
                        "calibration": "calibration.csv",
                        "evaluation": "evaluation.csv",
                        "metadata": "metadata.json",
                    },
                )

            split42 = ("0.png", "1.png")
            split43 = ("1.png", "2.png")
            output = root / "augmented"
            config = AugmentationConfig(
                image_root,
                audit,
                output,
                {"split42": make_split("split42", split42), "split43": make_split("split43", split43)},
                42,
            )
            summary = generate_augmentations(config)
            self.assertEqual(summary["generated_views"], 9)
            for name, sources in (("split42", split42), ("split43", split43)):
                index = read_csv(output / f"{name}.csv", {"source_path", "variant"})
                self.assertEqual({row["source_path"] for row in index}, set(sources))
                self.assertEqual(len(index), 6)
            self.assertFalse((output / view_path("3.png", "flip")).exists())

            other_output = root / "reproduced"
            self.assertEqual(generate_augmentations(replace(config, output_directory=other_output)), summary)
            for path in output.rglob("*"):
                if path.is_file():
                    self.assertEqual(sha256_file(path), sha256_file(other_output / path.relative_to(output)))
            self.assertEqual(generate_augmentations(config), summary)

            # A partial or damaged output must not be reused.
            (output / view_path("1.png", "flip")).write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "image checksum mismatch"):
                generate_augmentations(config)
