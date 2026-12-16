"""Configuration for prespecified rejection experiments on existing checkpoints."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

SOURCES = ("heads", "prototypes")
POLICIES = ("original_argmax", "balanced_argmax", "keep_known", "balanced_cutoff")


@dataclass(frozen=True)
class RejectionConfig:
    paths: dict[str, Path]
    inference: dict
    calibration: dict
    rejection: dict
    labels: dict[str, str]
    outputs: dict[str, str]

    def output_names(self):
        names = {key: value for key, value in self.outputs.items() if not key.endswith("_template")}
        for source in SOURCES:
            for policy in POLICIES:
                for kind in ["predictions", "metrics"]:
                    names[f"{source}_{policy}_{kind}"] = self.outputs[f"{kind}_template"].format(
                        source=source, policy=policy
                    )
        return names


def load_rejection_config(path: Path) -> RejectionConfig:
    path = path.resolve()
    with path.open("rb") as source:
        config = tomllib.load(source)
    schema = {
        "paths": {
            "features_config",
            "train",
            "calibration",
            "evaluation",
            "heads_checkpoint",
            "heads_metadata",
            "prototypes_checkpoint",
            "prototypes_metadata",
            "output_directory",
        },
        "inference": {"device", "batch_size"},
        "calibration": {"steps", "learning_rate", "weight_decay", "target_novel_prior"},
        "rejection": {"known_acceptance", "epsilon"},
        "labels": {"novel_superclass_index", "novel_subclass_index"},
        "outputs": {
            "summary",
            "policies",
            "validation_sweep",
            "metadata",
            "predictions_template",
            "metrics_template",
        },
    }
    if set(config) != set(schema) or any(
        not isinstance(config[key], dict) or set(config[key]) != keys for key, keys in schema.items()
    ):
        raise ValueError("Configuration sections/keys must match configs/rejection.toml.")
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
    if config["inference"]["device"] not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda, or mps.")
    for section, key in [("inference", "batch_size"), ("calibration", "steps")]:
        value = config[section][key]
        if type(value) is not int or value < 1:
            raise ValueError(f"{section}.{key} must be a positive integer.")
    for section, key in [
        ("rejection", "known_acceptance"),
        ("rejection", "epsilon"),
        ("calibration", "target_novel_prior"),
    ]:
        value = config[section][key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"{section}.{key} must be between 0 and 1.")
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
    if any(not isinstance(value, str) for value in config["outputs"].values()):
        raise ValueError("Output names and templates must be strings.")
    result = RejectionConfig(
        paths,
        config["inference"],
        config["calibration"],
        config["rejection"],
        config["labels"],
        config["outputs"],
    )
    try:
        names = list(result.output_names().values())
    except (KeyError, IndexError, ValueError, AttributeError) as error:
        raise ValueError("Output templates may use only {source} and {policy}.") from error
    if any(not name or Path(name).name != name or name in {".", ".."} for name in names):
        raise ValueError("Output names must be simple filenames.")
    if len(names) != len(set(names)):
        raise ValueError("Output filenames/templates must produce distinct names.")
    return result
