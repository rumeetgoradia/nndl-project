"""Verify report tables preserve artifact values and reject invalid summaries."""

import hashlib
import json
import runpy
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

REPORT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "report/collect_results.py"))


class ReportTests(unittest.TestCase):
    def fixture(self):
        return {
            level: {
                "seen": dict(count=2, accuracy=0.5, cross_entropy=1.0),
                "novel": dict(count=2, accuracy=1.0, cross_entropy=0.2),
                "overall": dict(count=4, accuracy=0.75, cross_entropy=0.6),
            }
            for level in ["superclass", "subclass"]
        }

    def test_invalid_numbers_and_inconsistent_counts_fail(self):
        for change in [("accuracy", float("nan")), ("accuracy", 1.1), ("cross_entropy", -1)]:
            report = deepcopy(self.fixture())
            report["subclass"]["seen"][change[0]] = change[1]
            with self.assertRaisesRegex(ValueError, "Invalid metric"):
                REPORT["checked_metrics"](report, "subclass")
        report = self.fixture()
        report["subclass"]["overall"]["count"] = 5
        with self.assertRaisesRegex(ValueError, "sum"):
            REPORT["checked_metrics"](report, "subclass")

    def test_generation_escapes_labels_and_records_reproducible_source_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics = root / "metrics.json"
            metrics.write_text(json.dumps(self.fixture()))
            (root / "metadata.json").write_text(json.dumps(dict(best_epoch=1)))
            config = root / "report.toml"
            text = """[outputs]
directory = "tables"
subclass = "subclass.tex"
finetuning = "finetuning.tex"
superclass = "superclass.tex"
provenance = "provenance.json"
"""
            for section in ["subclass", "finetuning", "superclass"]:
                text += f'\n[[{section}]]\nname = "Heads & Prototype_50%"\nsplit = "42"\nmetrics = "metrics.json"\n'
                if section == "finetuning":
                    text += 'metadata = "metadata.json"\n'
            config.write_text(text)
            REPORT["collect"](config)
            table = (root / "tables/subclass.tex").read_text()
            self.assertIn(r"Heads \& Prototype\_50\%", table)
            self.assertIn("50.00 & 100.00 & 75.00 & 0.6000", table)
            provenance = json.loads((root / "tables/provenance.json").read_text())
            self.assertEqual(
                provenance["sources"][0]["sha256"], hashlib.sha256(metrics.read_bytes()).hexdigest()
            )
            first = {p.name: p.read_bytes() for p in (root / "tables").iterdir()}
            REPORT["collect"](config)
            self.assertEqual(first, {p.name: p.read_bytes() for p in (root / "tables").iterdir()})
            config.write_text(
                text.replace(
                    'provenance = "provenance.json"',
                    'provenance = "provenance.json"\naugmentation = "augmentation.tex"',
                )
                + '\n[[augmentation]]\nname = "Frozen, augmented"\nsplit = "42"\nmetrics = "metrics.json"\nmetadata = "metadata.json"\n'
            )
            REPORT["collect"](config)
            self.assertIn(
                "42 & Frozen, augmented & 1 & 50.00 & 100.00 & 75.00 & 0.6000",
                (root / "tables/augmentation.tex").read_text(),
            )


if __name__ == "__main__":
    unittest.main()
