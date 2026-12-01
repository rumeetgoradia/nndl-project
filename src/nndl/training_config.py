"""Configuration for the frozen-feature, subclass-novelty baseline."""

from dataclasses import dataclass
import math
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class TrainingConfig:
    paths: dict[str, Path]
    training: dict
    calibration: dict
    labels: dict[str, str]
    outputs: dict[str, str]


def load_training_config(path: Path) -> TrainingConfig:
    path = path.resolve()
    with path.open("rb") as source:
        document = tomllib.load(source)
    schema = {
        "paths": {"features_config", "train", "calibration", "evaluation", "output_directory"},
        "training": {"device", "seed", "epochs", "patience", "batch_size", "learning_rate", "weight_decay", "superclass_loss_weight", "subclass_loss_weight"},
        "calibration": {"steps", "learning_rate", "weight_decay"},
        "labels": {"novel_superclass_index", "novel_subclass_index"},
        "outputs": {"checkpoint", "history", "calibration", "predictions", "metrics", "closed_predictions", "closed_metrics", "metadata"},
    }
    if set(document) != set(schema) or any(not isinstance(document[key], dict) or set(document[key]) != keys for key, keys in schema.items()):
        raise ValueError("Configuration sections/keys must match configs/train_heads.toml.")
    for key, value in document["paths"].items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Path {key} must be a nonempty string.")
    paths = {key: (path.parent / Path(value).expanduser()).resolve() for key, value in document["paths"].items()}
    if any(paths["output_directory"] == value or paths["output_directory"] in value.parents for key, value in paths.items() if key != "output_directory"):
        raise ValueError("Output directory must not contain input files.")
    outputs = document["outputs"]
    if any(not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."} for name in outputs.values()):
        raise ValueError("Output names must be simple filenames.")
    if len(set(outputs.values())) != len(outputs):
        raise ValueError("Output filenames must be distinct.")
    for section, key in [("training", "epochs"), ("training", "patience"), ("training", "batch_size"), ("calibration", "steps")]:
        value = document[section][key]
        if type(value) is not int or value < 1:
            raise ValueError(f"{section}.{key} must be a positive integer.")
    seed = document["training"]["seed"]
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer between 0 and 2**63-1.")
    if document["training"]["device"] not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda, or mps.")
    for section, keys in [("training", ["learning_rate", "weight_decay", "superclass_loss_weight", "subclass_loss_weight"]),
                          ("calibration", ["learning_rate", "weight_decay"])]:
        for key in keys:
            value = document[section][key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (key != "weight_decay" and value == 0):
                raise ValueError(f"{section}.{key} must be finite and {'nonnegative' if key == 'weight_decay' else 'positive'}.")
    if any(not isinstance(value, str) or not value.strip() for value in document["labels"].values()):
        raise ValueError("Novel label IDs must be nonempty strings.")
    return TrainingConfig(paths, document["training"], document["calibration"], document["labels"], outputs)
