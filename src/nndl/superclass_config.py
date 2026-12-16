"""Known-only superclass rejection experiments with immutable per-fold outputs."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SuperclassConfig:
    paths: dict[str, Path]
    folds: dict[str, Path]
    methods: list[str]
    inference: dict
    calibration: dict
    gate: dict
    outputs: dict[str, str]


def load_superclass_config(path: Path) -> SuperclassConfig:
    path = path.resolve()
    with path.open("rb") as source:
        config = tomllib.load(source)
    schema = {
        "paths": {"features_config", "heads_config", "prototypes_config", "output_directory"},
        "experiment": {"methods"},
        "inference": {"device", "batch_size"},
        "calibration": {"steps", "learning_rate", "weight_decay", "target_novel_prior"},
        "superclass_rejection": {"known_acceptance", "width_multiplier", "minimum_width", "epsilon"},
        "outputs": {
            "checkpoint",
            "calibration",
            "predictions",
            "metrics",
            "baseline_predictions",
            "baseline_metrics",
            "history",
            "metadata",
            "summary",
        },
    }
    if set(config) != {*schema, "folds"} or any(
        not isinstance(config[key], dict) or set(config[key]) != keys for key, keys in schema.items()
    ):
        raise ValueError("Configuration must match configs/superclass_experiments.toml.")
    if not isinstance(config["folds"], dict) or not config["folds"]:
        raise ValueError("At least one named fold is required.")
    for name in config["folds"]:
        if Path(name).name != name or name in {".", ".."} or not name:
            raise ValueError("Fold names must be simple directory names.")
    for value in [*config["paths"].values(), *config["folds"].values()]:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Paths must be nonempty strings.")
    paths = {
        key: (path.parent / Path(value).expanduser()).resolve() for key, value in config["paths"].items()
    }
    folds = {
        key: (path.parent / Path(value).expanduser()).resolve() for key, value in config["folds"].items()
    }
    if any(
        paths["output_directory"] == value or paths["output_directory"] in value.parents
        for value in [*folds.values(), *(value for key, value in paths.items() if key != "output_directory")]
    ):
        raise ValueError("Output directory must not contain input files.")
    methods = config["experiment"]["methods"]
    if (
        not isinstance(methods, list)
        or not methods
        or any(value not in {"heads", "prototypes"} for value in methods)
        or len(set(methods)) != len(methods)
    ):
        raise ValueError("methods must be a nonempty unique list containing heads and/or prototypes.")
    if config["inference"]["device"] not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda, or mps.")
    for section, key in [("inference", "batch_size"), ("calibration", "steps")]:
        value = config[section][key]
        if type(value) is not int or value < 1:
            raise ValueError(f"{section}.{key} must be a positive integer.")
    for section, key in [
        ("superclass_rejection", "known_acceptance"),
        ("superclass_rejection", "epsilon"),
        ("calibration", "target_novel_prior"),
    ]:
        value = config[section][key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"{section}.{key} must be between 0 and 1.")
    for section, key in [
        ("superclass_rejection", "width_multiplier"),
        ("superclass_rejection", "minimum_width"),
        ("calibration", "learning_rate"),
        ("calibration", "weight_decay"),
    ]:
        value = config[section][key]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
            or (key != "weight_decay" and value == 0)
        ):
            raise ValueError(f"Invalid positive/nonnegative setting: {section}.{key}")
    names = list(config["outputs"].values())
    if any(
        not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}
        for name in names
    ) or len(set(names)) != len(names):
        raise ValueError("Output names must be distinct simple filenames.")
    return SuperclassConfig(
        paths,
        folds,
        methods,
        config["inference"],
        config["calibration"],
        config["superclass_rejection"],
        config["outputs"],
    )
