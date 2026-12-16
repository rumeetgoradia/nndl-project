"""Validated settings for the hierarchy-aware frozen-feature prototype baseline."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PrototypeConfig:
    paths: dict[str, Path]
    inference: dict
    temperature: dict
    calibration: dict
    labels: dict[str, str]
    outputs: dict[str, str]


def load_prototype_config(path: Path) -> PrototypeConfig:
    path = path.resolve()
    with path.open("rb") as source:
        config = tomllib.load(source)
    schema = {
        "paths": {"features_config", "train", "calibration", "evaluation", "output_directory"},
        "inference": {"device", "batch_size"},
        "temperature": {"candidates", "epsilon"},
        "calibration": {"steps", "learning_rate", "weight_decay"},
        "labels": {"novel_superclass_index", "novel_subclass_index"},
        "outputs": {
            "checkpoint",
            "temperature_search",
            "calibration",
            "predictions",
            "metrics",
            "closed_predictions",
            "closed_metrics",
            "metadata",
        },
    }
    if set(config) != set(schema) or any(
        not isinstance(config[key], dict) or set(config[key]) != keys for key, keys in schema.items()
    ):
        raise ValueError("Configuration sections/keys must match configs/prototypes.toml.")
    if any(not isinstance(value, str) or not value.strip() for value in config["paths"].values()):
        raise ValueError("Paths must be nonempty strings.")
    paths = {
        key: (path.parent / Path(value).expanduser()).resolve() for key, value in config["paths"].items()
    }
    if any(
        paths["output_directory"] == value or paths["output_directory"] in value.parents
        for key, value in paths.items()
        if key != "output_directory"
    ):
        raise ValueError("Output directory must not contain inputs.")
    names = config["outputs"].values()
    if any(
        not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}
        for name in names
    ):
        raise ValueError("Output names must be simple filenames.")
    if len(set(names)) != len(config["outputs"]):
        raise ValueError("Output filenames must be distinct.")
    if config["inference"]["device"] not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda, or mps.")
    for section, key in [("inference", "batch_size"), ("calibration", "steps")]:
        value = config[section][key]
        if type(value) is not int or value < 1:
            raise ValueError(f"{section}.{key} must be a positive integer.")
    candidates = config["temperature"]["candidates"]
    if (
        not isinstance(candidates, list)
        or not candidates
        or any(
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in candidates
        )
    ):
        raise ValueError("Temperature candidates must be positive finite numbers.")
    epsilon = config["temperature"]["epsilon"]
    if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("epsilon must be between 0 and 1.")
    for key in ["learning_rate", "weight_decay"]:
        value = config["calibration"][key]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
            or (key == "learning_rate" and value == 0)
        ):
            raise ValueError("Calibration learning rate must be positive and weight decay nonnegative.")
    if any(not isinstance(value, str) or not value.strip() for value in config["labels"].values()):
        raise ValueError("Novel label IDs must be nonempty strings.")
    return PrototypeConfig(
        paths,
        config["inference"],
        config["temperature"],
        config["calibration"],
        config["labels"],
        config["outputs"],
    )
