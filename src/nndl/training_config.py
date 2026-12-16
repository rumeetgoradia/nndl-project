"""Configuration for the frozen-feature, subclass-novelty baseline."""

import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AugmentationTrainingConfig:
    features_config: Path
    index: str
    probability: float


@dataclass(frozen=True)
class TrainingConfig:
    paths: dict[str, Path]
    training: dict[str, Any]
    calibration: dict[str, Any]
    labels: dict[str, str]
    outputs: dict[str, str]
    augmentation: AugmentationTrainingConfig | None = None
    target_novel_prior: float | None = None


def parse_augmentation(settings: dict, config_path: Path) -> AugmentationTrainingConfig:
    """Shared schema for frozen-head and final-block augmentation experiments."""
    if not isinstance(settings, dict) or set(settings) != {"features_config", "index", "probability"}:
        raise ValueError("[augmentation] requires features_config, index, and probability.")
    feature_path, index, probability = (settings[key] for key in ("features_config", "index", "probability"))
    if not isinstance(feature_path, str) or not feature_path.strip():
        raise ValueError("augmentation.features_config must be a nonempty path.")
    if not isinstance(index, str) or not re.fullmatch(r"[a-z][a-z0-9_-]*", index):
        raise ValueError("augmentation.index must be a simple index name.")
    if type(probability) not in (int, float) or not 0 < probability <= 1:
        raise ValueError("augmentation.probability must be greater than 0 and at most 1.")
    return AugmentationTrainingConfig(
        (config_path.resolve().parent / Path(feature_path).expanduser()).resolve(),
        index,
        float(probability),
    )


def load_training_config(path: Path) -> TrainingConfig:
    path = path.resolve()
    with path.open("rb") as source:
        document = tomllib.load(source)
    schema = {
        "paths": {"features_config", "train", "calibration", "evaluation", "output_directory"},
        "training": {
            "device",
            "seed",
            "epochs",
            "patience",
            "batch_size",
            "learning_rate",
            "weight_decay",
            "superclass_loss_weight",
            "subclass_loss_weight",
        },
        "calibration": {"steps", "learning_rate", "weight_decay"},
        "labels": {"novel_superclass_index", "novel_subclass_index"},
        "outputs": {
            "checkpoint",
            "history",
            "calibration",
            "predictions",
            "metrics",
            "closed_predictions",
            "closed_metrics",
            "metadata",
        },
    }
    if set(document) not in (set(schema), set(schema) | {"augmentation"}):
        raise ValueError("Configuration sections must match configs/train_heads.toml.")
    for key, required in schema.items():
        optional = {"target_novel_prior"} if key == "calibration" else set()
        section = document[key]
        if (
            not isinstance(section, dict)
            or not required <= section.keys()
            or section.keys() - required - optional
        ):
            raise ValueError(f"Invalid keys in [{key}].")
    for key, value in document["paths"].items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Path {key} must be a nonempty string.")
    paths = {
        key: (path.parent / Path(value).expanduser()).resolve() for key, value in document["paths"].items()
    }
    if any(
        paths["output_directory"] == value or paths["output_directory"] in value.parents
        for key, value in paths.items()
        if key != "output_directory"
    ):
        raise ValueError("Output directory must not contain input files.")
    outputs = document["outputs"]
    if any(
        not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}
        for name in outputs.values()
    ):
        raise ValueError("Output names must be simple filenames.")
    if len(set(outputs.values())) != len(outputs):
        raise ValueError("Output filenames must be distinct.")
    for section, key in [
        ("training", "epochs"),
        ("training", "patience"),
        ("training", "batch_size"),
        ("calibration", "steps"),
    ]:
        value = document[section][key]
        if type(value) is not int or value < 1:
            raise ValueError(f"{section}.{key} must be a positive integer.")
    seed = document["training"]["seed"]
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer between 0 and 2**63-1.")
    if document["training"]["device"] not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda, or mps.")
    for section, keys in [
        ("training", ["learning_rate", "weight_decay", "superclass_loss_weight", "subclass_loss_weight"]),
        ("calibration", ["learning_rate", "weight_decay"]),
    ]:
        for key in keys:
            value = document[section][key]
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
                or (key != "weight_decay" and value == 0)
            ):
                raise ValueError(
                    f"{section}.{key} must be finite and {'nonnegative' if key == 'weight_decay' else 'positive'}."
                )
    if any(not isinstance(value, str) or not value.strip() for value in document["labels"].values()):
        raise ValueError("Novel label IDs must be nonempty strings.")

    calibration = dict(document["calibration"])
    # Keep the optimizer settings separate from the optional calibration prior.
    prior = calibration.pop("target_novel_prior", None)
    if prior is not None and (type(prior) not in (int, float) or not 0 < prior < 1):
        raise ValueError("calibration.target_novel_prior must be between 0 and 1.")
    augmentation = None
    if "augmentation" in document:
        augmentation = parse_augmentation(document["augmentation"], path)
    return TrainingConfig(
        paths,
        document["training"],
        calibration,
        document["labels"],
        outputs,
        augmentation,
        prior,
    )
