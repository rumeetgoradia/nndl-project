"""Create class-disjoint calibration/evaluation unknowns from an audited manifest."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass, fields
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import sys
import tomllib

from nndl.audit import read_csv


PARTITIONS = ("train", "calibration", "evaluation")
TARGET_FIELDS = ("partition", "novelty", "target_superclass_index", "target_subclass_index")


@dataclass(frozen=True)
class SplitSettings:
    seed: int
    calibration_unknown_per_superclass: int
    evaluation_unknown_per_superclass: int
    known_calibration_fraction: float
    known_evaluation_fraction: float
    novel_subclass_index: str

    def validate(self):
        for key in ("seed", "calibration_unknown_per_superclass", "evaluation_unknown_per_superclass"):
            value = getattr(self, key)
            if type(value) is not int or (key != "seed" and value < 1):
                raise ValueError(f"{key} must be an integer" + (" >= 1" if key != "seed" else ""))
        fractions = [self.known_calibration_fraction, self.known_evaluation_fraction]
        if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1 for value in fractions):
            raise ValueError("Known-class calibration/evaluation fractions must be finite and between 0 and 1.")
        if sum(fractions) >= 1:
            raise ValueError("Known-class fractions must leave images for training.")
        if not isinstance(self.novel_subclass_index, str) or not self.novel_subclass_index.strip():
            raise ValueError("novel_subclass_index must be a nonempty string.")


@dataclass(frozen=True)
class SplitConfig:
    manifest: Path
    output_directory: Path
    settings: SplitSettings
    output_names: dict[str, str]


def load_split_config(path: Path) -> SplitConfig:
    path = path.resolve()
    with path.open("rb") as source:
        document = tomllib.load(source)
    if set(document) != {"paths", "split", "outputs"}:
        raise ValueError("Expected exactly [paths], [split], and [outputs] sections.")
    paths, values, names = document["paths"], document["split"], document["outputs"]
    if set(paths) != {"manifest", "output_directory"}:
        raise ValueError("[paths] requires manifest and output_directory.")
    if set(values) != {field.name for field in fields(SplitSettings)}:
        raise ValueError("[split] keys must match SplitSettings; see configs/splits.toml.")
    if set(names) != {*PARTITIONS, "metadata"}:
        raise ValueError("[outputs] requires train, calibration, evaluation, and metadata filenames.")
    if any(not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."} for name in names.values()):
        raise ValueError("Output names must be simple filenames without directories.")
    if len(set(names.values())) != len(names):
        raise ValueError("Output filenames must be distinct.")
    if any(not isinstance(value, str) or not value.strip() for value in paths.values()):
        raise ValueError("Configured paths must be nonempty strings.")
    resolved = {key: (path.parent / Path(value).expanduser()).resolve() for key, value in paths.items()}
    if resolved["manifest"] in {resolved["output_directory"] / name for name in names.values()}:
        raise ValueError("Split outputs must not overwrite the audit manifest.")
    settings = SplitSettings(**values)
    settings.validate()
    return SplitConfig(**resolved, settings=settings, output_names=names)


def generate_splits(rows: list[dict], settings: SplitSettings) -> tuple[dict, dict]:
    """Pure split construction; original labels are retained beside evaluation targets."""
    settings.validate()
    if not rows:
        raise ValueError("The audit manifest is empty.")
    if any(set(TARGET_FIELDS) & row.keys() for row in rows):
        raise ValueError("Input already contains split/target columns; use the original audit manifest.")
    seen_paths, seen_hashes = set(), set()
    by_class = defaultdict(list)
    parents = defaultdict(set)
    for row in rows:
        if row["path"] in seen_paths:
            raise ValueError(f"Duplicate image path: {row['path']}")
        digest = row["sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or not row["width"] or not row["height"]:
            raise ValueError(f"Image has not passed the audit: {row['path']}")
        if digest in seen_hashes:
            raise ValueError("Exact duplicate images found; resolve or group duplicates before splitting.")
        if row["subclass_index"] == settings.novel_subclass_index:
            raise ValueError("The novel label is present in training annotations.")
        seen_paths.add(row["path"])
        seen_hashes.add(digest)
        key = (row["superclass_index"], row["subclass_index"])
        by_class[key].append(row)
        parents[row["subclass_index"]].add(row["superclass_index"])
    if any(len(values) != 1 for values in parents.values()):
        raise ValueError("A subclass maps to multiple superclasses.")

    rng = random.Random(settings.seed)
    result = {partition: [] for partition in PARTITIONS}
    class_roles = {"known": [], "calibration_unknown": [], "evaluation_unknown": []}
    for superclass in sorted({key[0] for key in by_class}):
        classes = sorted(key for key in by_class if key[0] == superclass)
        rng.shuffle(classes)
        n_cal = settings.calibration_unknown_per_superclass
        n_eval = settings.evaluation_unknown_per_superclass
        if len(classes) <= n_cal + n_eval:
            raise ValueError(f"Superclass {superclass} has too few subclasses to retain known classes.")
        calibration_unknown = set(classes[:n_cal])
        evaluation_unknown = set(classes[n_cal:n_cal + n_eval])
        for key in sorted(classes):
            images = sorted(by_class[key], key=lambda row: row["path"])
            if key in calibration_unknown or key in evaluation_unknown:
                partition = "calibration" if key in calibration_unknown else "evaluation"
                class_roles[f"{partition}_unknown"].append(key[1])
                allocations = {partition: images}
                novelty = "novel_subclass"
            else:
                class_roles["known"].append(key[1])
                rng.shuffle(images)
                n_cal_images = max(1, math.floor(len(images) * settings.known_calibration_fraction))
                n_eval_images = max(1, math.floor(len(images) * settings.known_evaluation_fraction))
                if n_cal_images + n_eval_images >= len(images):
                    raise ValueError(f"Subclass {key[1]} has too few images for all three partitions.")
                allocations = {
                    "calibration": images[:n_cal_images],
                    "evaluation": images[n_cal_images:n_cal_images + n_eval_images],
                    "train": images[n_cal_images + n_eval_images:],
                }
                novelty = "seen"
            for partition, subset in allocations.items():
                result[partition].extend({
                    **row, "partition": partition, "novelty": novelty,
                    "target_superclass_index": row["superclass_index"],
                    "target_subclass_index": settings.novel_subclass_index if novelty == "novel_subclass" else row["subclass_index"],
                } for row in subset)

    for partition in PARTITIONS:
        result[partition].sort(key=lambda row: row["path"])
    metadata = {
        "protocol": "held_out_subclasses",
        "settings": asdict(settings),
        "class_roles": {key: sorted(value) for key, value in class_roles.items()},
        "counts": {key: {"total": len(value), **dict(Counter(row["novelty"] for row in value))} for key, value in result.items()},
        "limitations": [
            "This protocol evaluates novel subclasses within known superclasses, not novel superclasses.",
            "Novel proportions are determined by held-out classes and do not estimate the hidden test prior.",
            "Hashes check exact file duplicates, not semantic or near duplicates.",
        ],
    }
    return result, metadata


def save_splits(config: SplitConfig) -> dict:
    required = {"path", "sha256", "width", "height", "superclass_index", "subclass_index"}
    source = config.manifest.read_bytes()
    rows = read_csv(config.manifest, required)
    partitions, metadata = generate_splits(rows, config.settings)
    metadata.update(manifest_sha256=hashlib.sha256(source).hexdigest(),
                    python_version=sys.version.split()[0], output_names=config.output_names)
    payloads = {}
    for partition, subset in partitions.items():
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=[*rows[0], *TARGET_FIELDS])
        writer.writeheader()
        writer.writerows(subset)
        payloads[config.output_names[partition]] = stream.getvalue().encode("utf-8")
    metadata["output_sha256"] = {name: hashlib.sha256(content).hexdigest() for name, content in payloads.items()}
    payloads[config.output_names["metadata"]] = (json.dumps(metadata, indent=2) + "\n").encode("utf-8")
    for name, content in payloads.items():
        destination = config.output_directory / name
        if destination.exists() and destination.read_bytes() != content:
            raise ValueError(f"Refusing to replace different split output: {destination}. Choose a new output directory.")
    config.output_directory.mkdir(parents=True, exist_ok=True)
    for name, content in payloads.items():
        destination = config.output_directory / name
        if not destination.exists():
            destination.write_bytes(content)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        config = load_split_config(args.config)
        metadata = save_splits(config)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    for partition, counts in metadata["counts"].items():
        print(f"{partition}: {counts}")
    print(f"Split manifests saved to {config.output_directory}")


if __name__ == "__main__":
    main()
