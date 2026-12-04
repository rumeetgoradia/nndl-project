"""Train two linear heads on frozen features, then calibrate subclass novelty."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

from nndl.evaluation import evaluate_predictions
from nndl.features import load_feature_cache, load_feature_config
from nndl.novelty import calibrated_probabilities, fit_confidence_calibrator
from nndl.runtime import select_device
from nndl.tables import read_csv
from nndl.training_config import load_training_config


LEVELS = ("superclass", "subclass")
REQUIRED = {"path", "sha256", "superclass_index", "subclass_index", "target_superclass_index", "target_subclass_index"}


def validate_partitions(groups, audit_rows, feature_paths, novel_ids, allow_novel_superclasses=False):
    """Check original labels, hashes, split isolation, and the intended protocol."""
    audit = {row["path"]: row for row in audit_rows}
    available = set(feature_paths)
    all_paths, all_hashes = set(), set()
    unknown_sets = {}
    training_classes = {level: {row[f"{level}_index"] for row in groups["train"]} for level in LEVELS}
    for name, rows in groups.items():
        if not rows:
            raise ValueError(f"Empty partition: {name}")
        paths, hashes, unknown = set(), set(), set()
        for row in rows:
            path = row["path"]
            if path not in audit or path not in available:
                raise ValueError(f"Missing audited feature for {path}")
            for key in ["sha256", "superclass_index", "subclass_index"]:
                if row[key] != audit[path][key]:
                    raise ValueError(f"Split differs from audited data: {path}, {key}")
            if path in paths or row["sha256"] in hashes:
                raise ValueError(f"Duplicate image in partition {name}")
            paths.add(path)
            hashes.add(row["sha256"])
            if row["superclass_index"] not in training_classes["superclass"]:
                if not allow_novel_superclasses:
                    raise ValueError("This runner supports subclass novelty only; all superclasses must be known.")
                if name != "evaluation" or row["target_superclass_index"] != novel_ids["superclass"] or row["target_subclass_index"] != novel_ids["subclass"]:
                    raise ValueError("Novel superclasses must be evaluation-only and novel at both target levels.")
            elif row["target_superclass_index"] != row["superclass_index"]:
                raise ValueError("Known superclass target differs from the original class.")
            target = row["target_subclass_index"]
            if target == novel_ids["subclass"]:
                if name == "train" or row["subclass_index"] in training_classes["subclass"]:
                    raise ValueError("Novel subclasses must be absent from training.")
                unknown.add(row["subclass_index"])
            elif target != row["subclass_index"] or target not in training_classes["subclass"]:
                raise ValueError("Known target label differs from the original/training class.")
        if paths & all_paths or hashes & all_hashes:
            raise ValueError("Images or hashes overlap between partitions.")
        all_paths.update(paths)
        all_hashes.update(hashes)
        unknown_sets[name] = unknown
    if unknown_sets.get("calibration", set()) & unknown_sets.get("evaluation", set()):
        raise ValueError("Calibration and evaluation unknown subclasses overlap.")
    if any(novel_ids[level] in training_classes[level] for level in LEVELS):
        raise ValueError("Novel label IDs cannot occur in training.")


def feature_tensor(rows, matrix, index, device):
    import torch
    return torch.from_numpy(matrix[[index[row["path"]] for row in rows]]).to(device)


def predict_probabilities(heads, features, batch_size):
    import torch
    heads.eval()
    outputs = {level: [] for level in LEVELS}
    with torch.no_grad():
        for offset in range(0, len(features), batch_size):
            batch = features[offset:offset + batch_size]
            for level in LEVELS:
                outputs[level].append(heads[level](batch).softmax(dim=1))
    return {level: torch.cat(values) for level, values in outputs.items()}


def fit_heads(train_x, train_rows, calibration_x, calibration_rows, orders, settings, novel_ids, device):
    import torch
    from torch.nn import functional as F

    torch.manual_seed(settings["seed"])
    heads = torch.nn.ModuleDict({level: torch.nn.Linear(train_x.shape[1], len(orders[level])) for level in LEVELS}).to(device)
    label_maps = {level: {label: i for i, label in enumerate(order)} for level, order in orders.items()}
    train_y = {level: torch.tensor([label_maps[level][row[f"target_{level}_index"]] for row in train_rows], device=device) for level in LEVELS}
    masks, calibration_y = {}, {}
    for level in LEVELS:
        masks[level] = torch.tensor([row[f"target_{level}_index"] != novel_ids[level] for row in calibration_rows], device=device)
        labels = [label_maps[level][row[f"target_{level}_index"]] for row in calibration_rows if row[f"target_{level}_index"] != novel_ids[level]]
        if not labels:
            raise ValueError(f"No known {level} calibration examples.")
        calibration_y[level] = torch.tensor(labels, device=device)
    optimizer = torch.optim.AdamW(heads.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    generator = torch.Generator(device="cpu").manual_seed(settings["seed"])
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    for epoch in range(1, settings["epochs"] + 1):
        heads.train()
        permutation = torch.randperm(len(train_x), generator=generator)
        total = 0.0
        for offset in range(0, len(train_x), settings["batch_size"]):
            indices = permutation[offset:offset + settings["batch_size"]].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = sum(settings[f"{level}_loss_weight"] * F.cross_entropy(heads[level](train_x[indices]), train_y[level][indices]) for level in LEVELS)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss.")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        heads.eval()
        with torch.no_grad():
            calibration_loss = sum(settings[f"{level}_loss_weight"] * F.cross_entropy(heads[level](calibration_x[masks[level]]), calibration_y[level]).item() for level in LEVELS)
        history.append({"epoch": epoch, "training_loss": total / len(train_x), "known_calibration_loss": calibration_loss})
        if calibration_loss < best_loss:
            best_loss, best_epoch, stale = calibration_loss, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in heads.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch}: training loss={total / len(train_x):.4f}; calibration loss={calibration_loss:.4f}", flush=True)
        if stale >= settings["patience"]:
            break
    heads.load_state_dict(best_state)
    print(f"Selected epoch {best_epoch} using known-class calibration loss {best_loss:.4f}", flush=True)
    return heads, history, best_epoch


def prediction_payload(rows, orders, probabilities, novel_ids, calibration=None):
    import torch
    scores = {}
    for level in LEVELS:
        values = probabilities[level]
        if level == "subclass" and calibration is not None:
            values = calibrated_probabilities(values, calibration)
        else:
            values = torch.cat([values, torch.zeros((len(values), 1), device=values.device)], dim=1)
        scores[level] = values.detach().cpu().tolist()
    return {**{f"{level}_labels": orders[level] + [novel_ids[level]] for level in LEVELS},
            "predictions": [{"path": row["path"], **{f"{level}_probabilities": scores[level][i] for level in LEVELS}} for i, row in enumerate(rows)]}


def train_from_config(config_path: Path):
    import torch

    config = load_training_config(config_path)
    paths = config.paths
    if paths["output_directory"].exists():
        raise ValueError("Run output directory already exists; choose a new directory to preserve the previous run.")
    features_config = load_feature_config(paths["features_config"])
    matrix, feature_paths, feature_metadata = load_feature_cache(features_config.output_directory, features_config.features_name, features_config.metadata_name)
    if hashlib.sha256(features_config.manifest.read_bytes()).hexdigest() != feature_metadata["identity"]["manifest_sha256"]:
        raise ValueError("The feature cache belongs to a different audit manifest.")
    audit_rows = read_csv(features_config.manifest, {"path", "sha256", "superclass_index", "subclass_index"})
    train_rows = read_csv(paths["train"], REQUIRED)
    calibration_rows = read_csv(paths["calibration"], REQUIRED)
    novel_ids = {level: config.labels[f"novel_{level}_index"] for level in LEVELS}
    validate_partitions({"train": train_rows, "calibration": calibration_rows}, audit_rows, feature_paths, novel_ids)
    orders = {level: sorted({row[f"target_{level}_index"] for row in train_rows}) for level in LEVELS}
    device = select_device(config.training["device"])
    print(f"Selected device: {device}; heads: {len(orders['superclass'])} superclasses, {len(orders['subclass'])} subclasses", flush=True)
    index = {path: i for i, path in enumerate(feature_paths)}
    train_x = feature_tensor(train_rows, matrix, index, device)
    calibration_x = feature_tensor(calibration_rows, matrix, index, device)
    heads, history, best_epoch = fit_heads(train_x, train_rows, calibration_x, calibration_rows, orders, config.training, novel_ids, device)
    calibration_probabilities = predict_probabilities(heads, calibration_x, config.training["batch_size"])
    is_novel = torch.tensor([row["target_subclass_index"] == novel_ids["subclass"] for row in calibration_rows], device=device)
    novelty = fit_confidence_calibrator(calibration_probabilities["subclass"], is_novel, **config.calibration)
    print(f"Subclass confidence calibration complete: BCE={novelty['binary_cross_entropy']:.4f}", flush=True)

    # Evaluation targets are first read after checkpoint and novelty calibration are fixed.
    evaluation_rows = read_csv(paths["evaluation"], REQUIRED)
    validate_partitions({"train": train_rows, "calibration": calibration_rows, "evaluation": evaluation_rows}, audit_rows, feature_paths, novel_ids)
    evaluation_x = feature_tensor(evaluation_rows, matrix, index, device)
    probabilities = predict_probabilities(heads, evaluation_x, config.training["batch_size"])
    closed_payload = prediction_payload(evaluation_rows, orders, probabilities, novel_ids)
    payload = prediction_payload(evaluation_rows, orders, probabilities, novel_ids, novelty)
    reports = {}
    for key, predictions in [("closed_metrics", closed_payload), ("metrics", payload)]:
        reports[key] = evaluate_predictions(evaluation_rows, train_rows, predictions, **config.labels)
    metadata = {
        "protocol": "frozen_linear_heads_subclass_novelty", "device": str(device), "best_epoch": best_epoch,
        "training": config.training, "calibration_settings": config.calibration, "labels": config.labels,
        "label_order": orders, "feature_identity": feature_metadata["identity"],
        "feature_sha256": feature_metadata["features_sha256"],
        "input_sha256": {key: hashlib.sha256(value.read_bytes()).hexdigest() for key, value in paths.items() if key != "output_directory"},
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "code_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ["training.py", "training_config.py", "novelty.py", "runtime.py", "evaluation.py"]},
        "versions": {package: version(package) for package in ["torch", "numpy"]},
        "partition_counts": {"train": len(train_rows), "calibration": len(calibration_rows), "evaluation": len(evaluation_rows)},
        "limitations": ["Single seed; no uncertainty estimate.", "Novel superclass probability is zero in this subclass-only experiment.",
                        "Novel probabilities reflect calibration prevalence; hidden-test prevalence may differ.",
                        "Seeded runs need not be bitwise identical across hardware or software versions."],
    }
    outputs = {"history": history, "calibration": novelty, "predictions": payload, "closed_predictions": closed_payload, "metadata": metadata, **reports}
    paths["output_directory"].parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths["output_directory"].parent, prefix=".head-training-") as temporary:
        staging = Path(temporary)
        for name, value in outputs.items():
            (staging / config.outputs[name]).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        torch.save({"state_dict": {key: value.cpu() for key, value in heads.state_dict().items()},
                    "label_order": orders, "feature_dimension": matrix.shape[1], "novelty_calibration": novelty,
                    "best_epoch": best_epoch}, staging / config.outputs["checkpoint"])
        if paths["output_directory"].exists():
            raise ValueError("Output appeared during training; refusing to replace it.")
        staging.rename(paths["output_directory"])
    print(f"Run saved to {paths['output_directory']}", flush=True)
    for level in LEVELS:
        print(f"{level}: {reports['metrics'][level]}", flush=True)
    return reports["metrics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        train_from_config(args.config)
    except ImportError as error:
        parser.error(f"Install ML dependencies with uv sync --extra ml --locked: {error}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
