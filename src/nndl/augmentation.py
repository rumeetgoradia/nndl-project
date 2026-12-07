"""Generate reproducible training image variants shared by both encoders."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
from random import Random
import re
import tempfile
import tomllib

from PIL import Image, ImageEnhance, ImageOps

from nndl.config import load_config as load_audit_config
from nndl.splits import SplitConfig, load_split_config
from nndl.tables import read_csv


VARIANTS: tuple[str, ...] = ("flip", "crop", "brightness_contrast")
INDEX_FIELDS: tuple[str, ...] = ("source_path", "source_sha256", "variant", "path", "sha256")


@dataclass(frozen=True)
class AugmentationConfig:
    image_root: Path
    audit_manifest: Path
    output_directory: Path
    splits: dict[str, SplitConfig]
    seed: int


def load_augmentation_config(path: Path) -> AugmentationConfig:
    path = path.resolve()
    with path.open("rb") as source:
        document = tomllib.load(source)
    if set(document) != {"paths", "training_splits", "augmentation"} or not all(
        isinstance(section, dict) for section in document.values()
    ):
        raise ValueError("Expected [paths], [training_splits], and [augmentation].")
    paths, splits, settings = (document[key] for key in ("paths", "training_splits", "augmentation"))
    if set(paths) != {"data_config", "output_directory"} or set(settings) != {"seed"}:
        raise ValueError("Expected data_config and output_directory paths and an augmentation seed.")
    if not splits or any(not re.fullmatch(r"[a-z][a-z0-9_-]*", name) for name in splits):
        raise ValueError("Training split names must be lowercase names suitable for filenames.")

    def resolve(value: str) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Configured paths must be nonempty strings.")
        return (path.parent / value).resolve()

    seed = settings["seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("The augmentation seed must be a nonnegative integer.")
    audit = load_audit_config(resolve(paths["data_config"]))
    return AugmentationConfig(
        audit.train_images, audit.output_directory / audit.train_manifest, resolve(paths["output_directory"]),
        {name: load_split_config(resolve(value)) for name, value in splits.items()}, seed,
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training_sources(config: AugmentationConfig) -> tuple[dict[str, str], dict[str, list[str]], dict[str, object]]:
    audit_hash = sha256_file(config.audit_manifest)
    audit_rows = read_csv(config.audit_manifest, {"path", "sha256"})
    audit = {row["path"]: row["sha256"] for row in audit_rows}
    if not audit or len(audit) != len(audit_rows):
        raise ValueError("The audit manifest must contain unique image paths.")

    source_hashes: dict[str, str] = {}
    training_paths: dict[str, list[str]] = {}
    input_hashes: dict[str, str] = {}
    for name, split in config.splits.items():
        train = split.output_directory / split.output_names["train"]
        metadata = json.loads((split.output_directory / split.output_names["metadata"]).read_text())
        train_hash = sha256_file(train)
        # Use the verified training CSV from each split.
        if metadata["manifest_sha256"] != audit_hash or metadata["output_sha256"][train.name] != train_hash:
            raise ValueError(f"Split {name} does not match the audited training manifest.")
        rows = read_csv(train, {"path", "sha256", "partition", "novelty"})
        if not rows or len({row["path"] for row in rows}) != len(rows):
            raise ValueError(f"Split {name} must contain unique training images.")
        for row in rows:
            source = row["path"]
            if row["partition"] != "train" or row["novelty"] != "seen" or audit.get(source) != row["sha256"]:
                raise ValueError(f"Split {name} contains an ineligible source: {source}")
            source_hashes[source] = row["sha256"]
        training_paths[name] = sorted(row["path"] for row in rows)
        input_hashes[name] = train_hash

    identity: dict[str, object] = {
        "recipe": "conservative_v1",
        "variants": list(VARIANTS),
        "seed": config.seed,
        "pillow_version": version("Pillow"),
        "generator_sha256": sha256_file(Path(__file__)),
        "audit_manifest_sha256": audit_hash,
        "training_manifest_sha256": input_hashes,
    }
    return source_hashes, training_paths, identity


def original_bytes(root: Path, source: str, expected_hash: str) -> bytes:
    path = Path(source)
    image = (root / path).resolve()
    if path.is_absolute() or ".." in path.parts or not image.is_relative_to(root.resolve()):
        raise ValueError(f"Source path escapes the raw image directory: {source}")
    data = image.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"Source image changed since the audit: {source}")
    return data


def make_views(image: Image.Image, source: str, seed: int) -> dict[str, Image.Image]:
    # Stable per-source settings across split order and encoders.
    rng = Random(f"{seed}:{source}")
    width, height = image.size
    left, top, right, bottom = (rng.randint(1, 3) for _ in range(4))
    box = (min(left, width // 4), min(top, height // 4),
           width - min(right, width // 4), height - min(bottom, height // 4))
    crop = image.crop(box).resize(image.size, Image.Resampling.BILINEAR)
    brightness = rng.choice((0.90, 1.10))
    contrast = rng.choice((0.92, 1.08))
    tone = ImageEnhance.Contrast(ImageEnhance.Brightness(image).enhance(brightness)).enhance(contrast)
    return {"flip": ImageOps.mirror(image), "crop": crop, "brightness_contrast": tone}


def view_path(source: str, variant: str) -> str:
    return (Path("views") / variant / f"{source}.png").as_posix()


def verify_existing_output(
    config: AugmentationConfig, source_hashes: dict[str, str],
    training_paths: dict[str, list[str]], identity: dict[str, object],
) -> dict[str, object]:
    output = config.output_directory
    metadata = json.loads((output / "metadata.json").read_text())
    if metadata["identity"] != identity:
        raise ValueError("Existing augmentations have different inputs/settings. Choose a new output directory.")

    checked: dict[str, str] = {}
    for name, sources in training_paths.items():
        index = output / f"{name}.csv"
        if sha256_file(index) != metadata["index_sha256"][name]:
            raise ValueError(f"Augmentation index checksum mismatch: {index}")
        rows = read_csv(index, set(INDEX_FIELDS))
        expected = {(source, variant) for source in sources for variant in VARIANTS}
        if {(row["source_path"], row["variant"]) for row in rows} != expected or len(rows) != len(expected):
            raise ValueError(f"Augmentation index does not match split {name}.")
        for row in rows:
            source = row["source_path"]
            relative = view_path(source, row["variant"])
            if row["path"] != relative or row["source_sha256"] != source_hashes[source]:
                raise ValueError(f"Invalid augmentation index row: {relative}")
            # Shared views need only one checksum check.
            if relative not in checked:
                checked[relative] = sha256_file(output / relative)
            if checked[relative] != row["sha256"]:
                raise ValueError(f"Augmentation image checksum mismatch: {relative}")
    for source, expected_hash in source_hashes.items():
        original_bytes(config.image_root, source, expected_hash)
    return metadata


def generate_augmentations(config: AugmentationConfig) -> dict[str, object]:
    output = config.output_directory
    inputs = [config.image_root, config.audit_manifest, *(split.output_directory for split in config.splits.values())]
    if any(output == path or output in path.parents or path in output.parents for path in inputs):
        raise ValueError("Augmentation outputs must be separate from input files and directories.")

    source_hashes, training_paths, identity = training_sources(config)
    if output.exists():
        print(f"Verifying existing augmentations: {output}", flush=True)
        return verify_existing_output(config, source_hashes, training_paths, identity)

    output.parent.mkdir(parents=True, exist_ok=True)
    views: dict[str, list[dict[str, str]]] = {}
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".augmentation-") as temporary:
        staging = Path(temporary)
        for source, expected_hash in sorted(source_hashes.items()):
            with Image.open(BytesIO(original_bytes(config.image_root, source, expected_hash))) as original:
                transformed = make_views(original.convert("RGB"), source, config.seed)
            rows = []
            for variant, image in transformed.items():
                relative = view_path(source, variant)
                destination = staging / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                image.save(destination, format="PNG")
                rows.append({"source_path": source, "source_sha256": expected_hash, "variant": variant,
                             "path": relative, "sha256": sha256_file(destination)})
            views[source] = rows

        index_hashes: dict[str, str] = {}
        for name, sources in training_paths.items():
            index = staging / f"{name}.csv"
            with index.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=INDEX_FIELDS)
                writer.writeheader()
                for source in sources:
                    writer.writerows(views[source])
            index_hashes[name] = sha256_file(index)
        metadata: dict[str, object] = {
            "identity": identity,
            "unique_sources": len(source_hashes),
            "generated_views": len(source_hashes) * len(VARIANTS),
            "sources_by_split": {name: len(sources) for name, sources in training_paths.items()},
            "index_sha256": index_hashes,
        }
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        # Publish the indexes and images together.
        if output.exists():
            raise ValueError("Output appeared during generation. Choose a new output directory.")
        staging.rename(output)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        config = load_augmentation_config(args.config)
        result = generate_augmentations(config)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(f"{result['generated_views']} views from {result['unique_sources']} training images")
    print(f"Sources by split: {result['sources_by_split']}")
    print(f"Augmentation data: {config.output_directory}")


if __name__ == "__main__":
    main()
