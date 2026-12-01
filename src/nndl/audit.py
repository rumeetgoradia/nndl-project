"""Audit the course's flat image folders and CSV annotations without modifying data."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image

from nndl.config import AuditConfig, load_config

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}


def read_csv(path: Path, required: set[str]) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"{path} requires CSV columns {sorted(required)}")
        rows = list(reader)
        if any(any(row[key] is None or not row[key].strip() for key in required) for row in rows):
            raise ValueError(f"{path} contains missing required values")
        return rows


def read_mapping(path: Path) -> dict:
    rows = read_csv(path, {"index", "class"})
    result = {row["index"]: row["class"] for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate label indices in {path}")
    if not result or len(set(result.values())) != len(result):
        raise ValueError(f"Empty or duplicate class labels in {path}")
    return result


def inspect_image(path: Path, relative: str) -> tuple[dict, str | None]:
    row = {"path": relative, "bytes": "", "sha256": "", "width": "", "height": "", "mode": ""}
    try:
        row["bytes"] = path.stat().st_size
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        row["sha256"] = digest.hexdigest()
        with Image.open(path) as image:
            image.load()
            row.update(width=image.width, height=image.height, mode=image.mode)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        return row, str(error)
    return row, None


def audit(config: AuditConfig) -> dict:
    """Write manifests and return counts, decoding errors, and file-match diagnostics."""
    config.validate()
    root = config.train_images.resolve()
    output = config.output_directory.resolve()
    test_root = config.test_images
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    if output == root or root in output.parents:
        raise ValueError("Output directory must be outside the dataset root.")
    annotations = read_csv(config.train_annotations, {"image", "superclass_index", "subclass_index"})
    if not annotations:
        raise ValueError("No training annotations found.")
    super_map = read_mapping(config.superclass_mapping)
    sub_map = read_mapping(config.subclass_mapping)
    annotation_names = [row["image"] for row in annotations]
    if len(set(annotation_names)) != len(annotation_names):
        raise ValueError("Duplicate image names in training annotations.")
    annotation_name_set = set(annotation_names)
    parents = defaultdict(set)
    for row in annotations:
        name = row["image"]
        if Path(name).name != name or name in {".", "..", ""}:
            raise ValueError(f"Expected a flat image filename, got {name!r}")
        if row["superclass_index"] not in super_map or row["subclass_index"] not in sub_map:
            raise ValueError(f"Unmapped class index for {name}")
        parents[row["subclass_index"]].add(row["superclass_index"])
    if any(len(values) != 1 for values in parents.values()):
        raise ValueError("A subclass maps to multiple superclasses.")
    rows = []
    errors = []
    hashes = defaultdict(list)
    superclass_counts = Counter()
    subclass_counts = Counter()
    dimensions = Counter()
    for annotation in sorted(annotations, key=lambda value: value["image"]):
        row, error = inspect_image(root / annotation["image"], annotation["image"])
        superclass = super_map[annotation["superclass_index"]]
        subclass = sub_map[annotation["subclass_index"]]
        row.update(superclass_index=annotation["superclass_index"], superclass=superclass,
                   subclass_index=annotation["subclass_index"], subclass=subclass)
        if row["sha256"]:
            hashes[row["sha256"]].append(row["path"])
        if error:
            errors.append({"path": row["path"], "error": error})
        else:
            dimensions[f"{row['width']}x{row['height']}"] += 1
        rows.append(row)
        superclass_counts[superclass] += 1
        subclass_counts[(superclass, subclass)] += 1
    summary = {
        "root": str(root),
        "image_count": len(rows),
        "superclass_counts": dict(sorted(superclass_counts.items())),
        "subclass_counts": [
            {"superclass": superclass, "subclass": subclass, "count": count}
            for (superclass, subclass), count in sorted(subclass_counts.items())
        ],
        "dimensions": dict(sorted(dimensions.items())),
        "errors": errors,
        "exact_duplicate_groups": [values for values in hashes.values() if len(values) > 1],
        "unannotated_images": sorted(
            p.relative_to(root).as_posix() for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in EXTENSIONS and p.relative_to(root).as_posix() not in annotation_name_set
        ),
        "subclass_to_superclass": {key: next(iter(values)) for key, values in sorted(parents.items())},
        "superclass_mapping": super_map,
        "subclass_mapping": sub_map,
    }
    test_rows = []
    if test_root is not None:
        test_root = test_root.resolve()
        if not test_root.is_dir():
            raise ValueError(f"Test directory does not exist: {test_root}")
        if output == test_root or test_root in output.parents:
            raise ValueError("Output directory must be outside the test root.")
        test_errors = []
        test_hashes = defaultdict(list)
        test_dimensions = Counter()
        for path in sorted(test_root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            row, error = inspect_image(path, path.relative_to(test_root).as_posix())
            test_rows.append(row)
            if row["sha256"]:
                test_hashes[row["sha256"]].append(row["path"])
            if error:
                test_errors.append({"path": row["path"], "error": error})
            else:
                test_dimensions[f"{row['width']}x{row['height']}"] += 1
        example = config.example_predictions
        example_names = [row["image"] for row in read_csv(example, {"image"})] if example is not None else None
        test_names = {row["path"] for row in test_rows}
        summary["test"] = {
            "image_count": len(test_rows), "errors": test_errors, "dimensions": dict(test_dimensions),
            "exact_duplicate_groups": [values for values in test_hashes.values() if len(values) > 1],
            "train_test_exact_duplicates": [
                {"train": hashes[digest], "test": test_hashes[digest]}
                for digest in sorted(hashes.keys() & test_hashes.keys())
            ],
            "example_prediction_rows": len(example_names) if example_names is not None else None,
            "example_duplicate_names": sorted(name for name, count in Counter(example_names).items() if count > 1) if example_names is not None else None,
            "example_names_missing_from_test": sorted(set(example_names) - test_names) if example_names is not None else None,
            "test_names_missing_from_example": sorted(test_names - set(example_names)) if example_names is not None else None,
        }
    output.mkdir(parents=True, exist_ok=True)
    with (output / config.train_manifest).open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / config.summary).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if test_rows:
        with (output / config.test_manifest).open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=list(test_rows[0]))
            writer.writeheader()
            writer.writerows(test_rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="TOML data audit configuration")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        summary = audit(config)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(f"Images: {summary['image_count']}; superclasses: {len(summary['superclass_counts'])}; "
          f"subclasses: {len(summary['subclass_counts'])}")
    print(f"Unreadable images: {len(summary['errors'])}; "
          f"duplicate groups: {len(summary['exact_duplicate_groups'])}")
    print(f"Audit saved to {config.output_directory}")
    if summary["errors"] or summary.get("test", {}).get("errors"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
