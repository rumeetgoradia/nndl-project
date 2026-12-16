"""Refit frozen heads on all labeled images and export auditable test predictions."""

import argparse
import csv
import json
import math
import tempfile
import tomllib
from importlib.metadata import version
from pathlib import Path

from nndl.config import load_config as load_data_config
from nndl.features import load_feature_cache, load_feature_config, verified_rows
from nndl.finetuning import sha
from nndl.novelty import fit_score_calibrator
from nndl.runtime import select_device
from nndl.superclass import fit_known_gate, hierarchy_parents, model_outputs, superclass_payload
from nndl.tables import read_csv, read_mapping
from nndl.training import LEVELS, REQUIRED, feature_tensor, validate_partitions
from nndl.training_config import load_training_config


def load_config(path, mode):
    path = path.resolve()
    with path.open("rb") as source:
        config = tomllib.load(source)
    schema = (
        {
            "paths": {"features_config", "data_config", "output_directory"},
            "training": {
                "device",
                "seed",
                "epochs",
                "batch_size",
                "learning_rate",
                "weight_decay",
                "superclass_loss_weight",
                "subclass_loss_weight",
            },
            "calibration": {"steps", "learning_rate", "weight_decay", "target_novel_prior"},
            "gate": {"known_acceptance", "probability_method"},
            "labels": {"novel_superclass_index", "novel_subclass_index"},
            "outputs": {"checkpoint", "history", "calibration", "metadata"},
        }
        if mode == "train"
        else {
            "paths": {"model_directory", "features_config", "example_predictions", "output_directory"},
            "inference": {"device", "batch_size"},
            "inputs": {"checkpoint", "metadata"},
            "outputs": {"predictions", "labels_csv", "coverage", "metadata"},
        }
    )
    expected = set(schema) | ({"sources"} if mode == "train" else set())
    if set(config) != expected or any(
        not isinstance(config[k], dict) or set(config[k]) != v for k, v in schema.items()
    ):
        raise ValueError(f"Configuration must match configs/final_{mode}.toml.")

    def resolve(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Paths must be nonempty strings.")
        return (path.parent / Path(value).expanduser()).resolve()

    config["paths"] = {k: resolve(v) for k, v in config["paths"].items()}
    if mode == "train":
        if not isinstance(config["sources"], dict) or not config["sources"]:
            raise ValueError("Provide at least one class-holdout proxy configuration.")
        config["sources"] = {k: resolve(v) for k, v in config["sources"].items()}
    for section in ["outputs"] + (["inputs"] if mode == "predict" else []):
        names = list(config[section].values())
        if any(
            not isinstance(n, str) or not n or Path(n).name != n or n in {".", ".."} for n in names
        ) or len(set(names)) != len(names):
            raise ValueError("Filenames must be simple and distinct within each section.")
    numeric_sections = ["training", "calibration", "gate"] if mode == "train" else ["inference"]
    for section in numeric_sections:
        for key, value in config[section].items():
            if key == "device":
                if value not in {"auto", "cpu", "mps", "cuda"}:
                    raise ValueError("Invalid device.")
            elif key == "probability_method":
                if value != "score_ratio":
                    raise ValueError("Final coarse probabilities use score_ratio.")
            elif key in {"epochs", "batch_size", "steps", "seed"}:
                if (
                    type(value) is not int
                    or value < (0 if key == "seed" else 1)
                    or (key == "seed" and value >= 2**63)
                ):
                    raise ValueError(f"Invalid {key}.")
            elif (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
                or (key != "weight_decay" and value == 0)
            ):
                raise ValueError(f"Invalid {section}.{key}.")
    if mode == "train":
        if (
            not 0 < config["calibration"]["target_novel_prior"] < 1
            or not 0 < config["gate"]["known_acceptance"] < 1
        ):
            raise ValueError("Prior and known acceptance must be strictly between zero and one.")
        if any(not isinstance(v, str) or not v.strip() for v in config["labels"].values()):
            raise ValueError("Novel IDs must be nonempty strings.")
    output = config["paths"]["output_directory"]
    inputs = (
        [v for k, v in config["paths"].items() if k != "output_directory"]
        + list(config.get("sources", {}).values())
        + [path]
    )
    protect_output(output, inputs)
    return config


def protect_output(output, inputs):
    if any(output == p or output in p.parents or p in output.parents for p in inputs):
        raise ValueError("Output must be separate from input files and directories.")


def verified_cache(config):
    rows = verified_rows(config)
    matrix, paths, metadata = load_feature_cache(
        config.output_directory, config.features_name, config.metadata_name
    )
    if metadata["identity"]["manifest_sha256"] != sha(config.manifest) or set(paths) != {
        r["path"] for r in rows
    }:
        raise ValueError("Feature cache must cover the entire current audit manifest exactly.")
    return rows, matrix, paths, metadata


def all_class_orders(rows, mappings, novel_ids):
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Training images must not contain duplicate hashes.")
    orders = {}
    for level in LEVELS:
        if mappings[level].get(novel_ids[level], "").lower() != "novel":
            raise ValueError("Novel IDs must match the mapping files.")
        orders[level] = [label for label in mappings[level] if label != novel_ids[level]]
        if {r[f"{level}_index"] for r in rows} != set(orders[level]):
            raise ValueError("All-class training must cover every mapped familiar label and no novel labels.")
    parents = {}
    for row in rows:
        child, parent = row["subclass_index"], row["superclass_index"]
        if child in parents and parents[child] != parent:
            raise ValueError("Subclass has conflicting parents.")
        parents[child] = parent
    return orders, parents


def make_heads(dimension, orders, device):
    import torch

    return torch.nn.ModuleDict(
        {level: torch.nn.Linear(dimension, len(orders[level])) for level in LEVELS}
    ).to(device)


def fit_all_heads(features, rows, orders, settings, device):
    """Fixed budget: every labeled image trains both heads; no pseudo-validation loss."""
    import torch
    from torch.nn import functional as F

    torch.manual_seed(settings["seed"])
    heads = make_heads(features.shape[1], orders, device)
    maps = {level: {label: i for i, label in enumerate(orders[level])} for level in LEVELS}
    targets = {
        level: torch.tensor([maps[level][r[f"{level}_index"]] for r in rows], device=device)
        for level in LEVELS
    }
    optimizer = torch.optim.AdamW(
        heads.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    generator = torch.Generator(device="cpu").manual_seed(settings["seed"])
    history = []
    for epoch in range(1, settings["epochs"] + 1):
        heads.train()
        total = 0.0
        for indices in torch.randperm(len(rows), generator=generator).split(settings["batch_size"]):
            indices = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = sum(
                settings[f"{level}_loss_weight"]
                * F.cross_entropy(heads[level](features[indices]), targets[level][indices])
                for level in LEVELS
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite all-class training loss.")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        history.append({"epoch": epoch, "training_loss": total / len(rows)})
        if epoch == 1 or epoch % 10 == 0 or epoch == settings["epochs"]:
            print(
                f"All-class epoch {epoch}/{settings['epochs']}: training loss={total / len(rows):.4f}",
                flush=True,
            )
    return heads.eval(), history


def fit_proxy_calibration(config, audit, matrix, feature_paths, feature_metadata, novel_ids, device):
    """Only saved proxies' calibration partitions determine the transferred rules."""
    import torch

    index = {p: i for i, p in enumerate(feature_paths)}
    coarse, fine, flags, sources = [], [], [], []
    for name, config_path in config["sources"].items():
        source = load_training_config(config_path)
        root = source.paths["output_directory"]
        metadata_path = root / source.outputs["metadata"]
        metadata = json.loads(metadata_path.read_text())
        checkpoint_path = root / source.outputs["checkpoint"]
        if metadata["protocol"] != "frozen_linear_heads_subclass_novelty" or metadata["config_sha256"] != sha(
            config_path
        ):
            raise ValueError("Proxy must be an unchanged frozen-head run.")
        if (
            metadata["feature_sha256"] != feature_metadata["features_sha256"]
            or metadata["feature_identity"] != feature_metadata["identity"]
        ):
            raise ValueError("Proxy and final model must share the same frozen feature cache.")
        if source.labels != config["labels"]:
            raise ValueError("Proxy novel IDs differ from the final configuration.")
        for key in ["train", "calibration", "features_config"]:
            if metadata["input_sha256"][key] != sha(source.paths[key]):
                raise ValueError(f"Proxy input changed: {key}")
        train = read_csv(source.paths["train"], REQUIRED)
        calibration = read_csv(source.paths["calibration"], REQUIRED)
        validate_partitions({"train": train, "calibration": calibration}, audit, feature_paths, novel_ids)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        orders = {level: sorted({r[f"target_{level}_index"] for r in train}) for level in LEVELS}
        if checkpoint["label_order"] != orders:
            raise ValueError("Proxy checkpoint labels disagree with its training split.")
        heads = make_heads(matrix.shape[1], orders, device)
        heads.load_state_dict(checkpoint["state_dict"])
        x = feature_tensor(calibration, matrix, index, device)
        _, coarse_scores, fine_scores = model_outputs(
            "heads", heads, x, hierarchy_parents(train, orders, device), config["training"]["batch_size"]
        )
        coarse.append(coarse_scores)
        fine.append(fine_scores)
        flags.append(
            torch.tensor(
                [r["target_subclass_index"] == novel_ids["subclass"] for r in calibration], device=device
            )
        )
        sources.append(
            {
                "name": name,
                "configuration_sha256": sha(config_path),
                "checkpoint_sha256": sha(checkpoint_path),
                "metadata_sha256": sha(metadata_path),
                "training_manifest_sha256": sha(source.paths["train"]),
                "calibration_manifest_sha256": sha(source.paths["calibration"]),
                "best_epoch": metadata["best_epoch"],
                "known_subclasses": len(orders["subclass"]),
                "prediction_occurrences": len(calibration),
                "novel_occurrences": int(flags[-1].sum().item()),
            }
        )
    gate = fit_known_gate(torch.cat(coarse), config["gate"]["known_acceptance"], 1.0, 1e-6)
    gate.pop("width")
    gate["probability_method"] = config["gate"]["probability_method"]
    gate["probability_note"] = (
        "Score/(score+cutoff): zero novel mass at perfect known confidence, 50% at a positive cutoff. Heuristic, not a calibrated posterior."
    )
    novelty = fit_score_calibrator(
        torch.cat(fine),
        torch.cat(flags),
        **config["calibration"],
        method="pooled_class_holdout_routed_max_softmax",
    )
    return {
        "superclass_gate": gate,
        "subclass": novelty,
        "sources": sources,
        "scope": "Transferred from class-holdout proxy classifiers, not validated on the final all-class classifier.",
        "pooling_note": "Prediction occurrences are pooled; the same image may occur in multiple proxy calibration partitions. These are not independent observations.",
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(config_path):
    import torch

    config = load_config(config_path, "train")
    paths, names = config["paths"], config["outputs"]
    output = paths["output_directory"]
    if output.exists():
        raise ValueError("Final model output already exists; choose a new directory.")
    features = load_feature_config(paths["features_config"])
    data = load_data_config(paths["data_config"])
    protect_output(
        output,
        [
            features.image_root,
            features.output_directory,
            features.model_cache,
            data.train_annotations,
            data.superclass_mapping,
            data.subclass_mapping,
        ],
    )
    if features.augmentation_indexes or features.manifest != data.output_directory / data.train_manifest:
        raise ValueError("Final training requires the complete original-image audit.")
    audit, matrix, feature_paths, feature_metadata = verified_cache(features)
    mappings = {
        "superclass": read_mapping(data.superclass_mapping),
        "subclass": read_mapping(data.subclass_mapping),
    }
    novel = {level: config["labels"][f"novel_{level}_index"] for level in LEVELS}
    orders, parents = all_class_orders(audit, mappings, novel)
    device = select_device(config["training"]["device"])
    print(
        f"Final model: {len(audit)} images; {len(orders['subclass'])} subclasses; device {device}", flush=True
    )
    calibration = fit_proxy_calibration(config, audit, matrix, feature_paths, feature_metadata, novel, device)
    x = feature_tensor(audit, matrix, {p: i for i, p in enumerate(feature_paths)}, device)
    heads, history = fit_all_heads(x, audit, orders, config["training"], device)
    metadata = {
        "protocol": "all_class_frozen_heads_with_proxy_calibration",
        "device": str(device),
        "training": config["training"],
        "calibration_settings": config["calibration"],
        "gate_settings": config["gate"],
        "label_order": orders,
        "training_images": len(audit),
        "feature_identity": feature_metadata["identity"],
        "feature_sha256": feature_metadata["features_sha256"],
        "training_manifest_sha256": sha(features.manifest),
        "config_sha256": sha(config_path),
        "input_sha256": {k: sha(v) for k, v in paths.items() if k != "output_directory"},
        "mapping_sha256": {level: sha(getattr(data, level + "_mapping")) for level in LEVELS},
        "code_sha256": {
            name: sha(Path(__file__).with_name(name))
            for name in ["final_model.py", "superclass.py", "training.py", "novelty.py", "runtime.py"]
        },
        "versions": {p: version(p) for p in ["torch", "numpy"]},
        "reference_mean_selected_epoch": sum(s["best_epoch"] for s in calibration["sources"])
        / len(calibration["sources"]),
        "limitations": [
            "No independent final-model validation or test labels; training loss is not validation performance.",
            "Fine novelty mapping transfers from fewer known classes to all training classes; its probability calibration is unverified.",
            "Superclass novelty uses a transferred known-only gate and heuristic score ratio, not a calibrated unknown posterior.",
            "The configured novel prior is an assumption; hard hierarchical decisions can differ from probability argmax.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".final-training-") as directory:
        staging = Path(directory)
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in heads.state_dict().items()},
                "label_order": orders,
                "novel_ids": novel,
                "subclass_parents": parents,
                "class_names": mappings,
                "feature_dimension": matrix.shape[1],
                "encoder_identity": feature_metadata["identity"],
                "calibration": calibration,
                "training_image_hashes": sorted(r["sha256"] for r in audit),
            },
            staging / names["checkpoint"],
        )
        metadata["checkpoint_sha256"] = sha(staging / names["checkpoint"])
        for key, value in [("history", history), ("calibration", calibration), ("metadata", metadata)]:
            write_json(staging / names[key], value)
        if output.exists():
            raise ValueError("Output appeared during training; refusing to replace it.")
        staging.rename(output)
    print(f"Final model saved: {output}", flush=True)
    return metadata


def validate_predictions(payload, parents, novel):
    seen = set()
    for row in payload["predictions"]:
        if row["path"] in seen:
            raise ValueError("Duplicate prediction path.")
        seen.add(row["path"])
        for level in LEVELS:
            values = row[level + "_probabilities"]
            if (
                len(values) != len(payload[level + "_labels"])
                or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values)
                or abs(sum(values) - 1) > 1e-5
            ):
                raise ValueError("Invalid exported probability vector.")
            if row["predicted_" + level + "_index"] not in payload[level + "_labels"]:
                raise ValueError("Predicted label missing from probability label order.")
        coarse, fine = row["predicted_superclass_index"], row["predicted_subclass_index"]
        if (coarse == novel["superclass"] and fine != novel["subclass"]) or (
            fine != novel["subclass"] and parents[fine] != coarse
        ):
            raise ValueError("Hierarchy violation in exported predictions.")


def predict(config_path):
    import torch

    config = load_config(config_path, "predict")
    paths, names = config["paths"], config["outputs"]
    output = paths["output_directory"]
    if output.exists():
        raise ValueError("Prediction output already exists; choose a new directory.")
    source = paths["model_directory"]
    metadata_path = source / config["inputs"]["metadata"]
    metadata = json.loads(metadata_path.read_text())
    checkpoint_path = source / config["inputs"]["checkpoint"]
    if sha(checkpoint_path) != metadata["checkpoint_sha256"]:
        raise ValueError("Final checkpoint checksum mismatch.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    features = load_feature_config(paths["features_config"])
    protect_output(output, [features.image_root, features.output_directory, features.model_cache])
    if features.augmentation_indexes:
        raise ValueError("Test inference uses original images only.")
    rows, matrix, feature_paths, feature_metadata = verified_cache(features)
    for key in ["model", "revision", "normalize", "checkpoint_sha256"]:
        if feature_metadata["identity"].get(key) != checkpoint["encoder_identity"].get(key):
            raise ValueError("Test features belong to a different encoder.")
    if matrix.shape[1] != checkpoint["feature_dimension"] or set(checkpoint["training_image_hashes"]) & {
        r["sha256"] for r in rows
    }:
        raise ValueError("Wrong test feature dimension or test/training image hash overlap.")
    device = select_device(config["inference"]["device"])
    orders, novel = checkpoint["label_order"], checkpoint["novel_ids"]
    heads = make_heads(matrix.shape[1], orders, device)
    heads.load_state_dict(checkpoint["state_dict"])
    parents = torch.tensor(
        [orders["superclass"].index(checkpoint["subclass_parents"][label]) for label in orders["subclass"]],
        device=device,
    )
    x = feature_tensor(rows, matrix, {p: i for i, p in enumerate(feature_paths)}, device)
    probabilities, coarse, fine = model_outputs("heads", heads, x, parents, config["inference"]["batch_size"])
    calibration = checkpoint["calibration"]
    payload = superclass_payload(
        rows,
        orders,
        probabilities,
        coarse,
        fine,
        calibration["superclass_gate"],
        calibration["subclass"],
        novel,
    )
    validate_predictions(payload, checkpoint["subclass_parents"], novel)
    example = read_csv(paths["example_predictions"], {"image"})
    expected = [r["image"] for r in example]
    if len(set(expected)) != len(expected):
        raise ValueError("Example prediction filenames must be unique.")
    available = {r["path"] for r in rows}
    coverage = {
        "test_images": len(rows),
        "example_rows": len(example),
        "example_images_missing_from_test": sorted(set(expected) - available),
        "test_images_missing_from_example": sorted(available - set(expected)),
        "ordering": "Audited relative path order; filenames, not row position, identify predictions.",
        "note": "The test archive determines coverage. The older example CSV is diagnostic only.",
    }
    summary = {
        level: {
            "hard_novel_predictions": sum(
                r["predicted_" + level + "_index"] == novel[level] for r in payload["predictions"]
            ),
            "hard_vs_probability_argmax_disagreements": sum(
                r["predicted_" + level + "_index"]
                != (orders[level] + [novel[level]])[
                    max(range(len(r[level + "_probabilities"])), key=r[level + "_probabilities"].__getitem__)
                ]
                for r in payload["predictions"]
            ),
        }
        for level in LEVELS
    }
    inference_metadata = {
        "protocol": "unlabeled_test_inference",
        "device": str(device),
        "images": len(rows),
        "checkpoint_sha256": sha(checkpoint_path),
        "model_metadata_sha256": sha(metadata_path),
        "config_sha256": sha(config_path),
        "feature_identity": feature_metadata["identity"],
        "feature_sha256": feature_metadata["features_sha256"],
        "example_predictions_sha256": sha(paths["example_predictions"]),
        "prediction_summary": summary,
        "accuracy": None,
        "cross_entropy": None,
        "note": "Test labels are unavailable locally. Counts describe predictions only.",
        "decision_policy": "Known-only superclass gate, routed subclass novelty argmax; explicit labels can differ from full probability argmax.",
        "code_sha256": {
            n: sha(Path(__file__).with_name(n)) for n in ["final_model.py", "superclass.py", "novelty.py"]
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".final-predictions-") as directory:
        staging = Path(directory)
        write_json(staging / names["predictions"], payload)
        write_json(staging / names["coverage"], coverage)
        with (staging / names["labels_csv"]).open("w", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(["image", "superclass_index", "subclass_index"])
            writer.writerows(
                (r["path"], r["predicted_superclass_index"], r["predicted_subclass_index"])
                for r in payload["predictions"]
            )
        inference_metadata["output_sha256"] = {
            key: sha(staging / names[key]) for key in ["predictions", "labels_csv", "coverage"]
        }
        write_json(staging / names["metadata"], inference_metadata)
        if output.exists():
            raise ValueError("Output appeared during inference; refusing to replace it.")
        staging.rename(output)
    print(
        f"Prepared {len(rows)} predictions in {output}; {len(coverage['example_images_missing_from_test'])} example filenames have no image.",
        flush=True,
    )
    return inference_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "predict"])
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        (train if args.mode == "train" else predict)(args.config)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
