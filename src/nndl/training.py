"""Train two linear heads on frozen features, then calibrate subclass novelty."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nndl.augmentation import INDEX_FIELDS, VARIANTS, sha256_file
from nndl.evaluation import evaluate_predictions
from nndl.features import load_feature_cache, load_feature_config
from nndl.novelty import calibrated_probabilities, fit_confidence_calibrator
from nndl.runtime import select_device
from nndl.tables import read_csv
from nndl.training_config import AugmentationTrainingConfig, load_training_config

if TYPE_CHECKING:
    from torch import Generator, Tensor
    from torch import device as Device
    from torch.nn import ModuleDict


LEVELS = ("superclass", "subclass")
REQUIRED = {
    "path",
    "sha256",
    "superclass_index",
    "subclass_index",
    "target_superclass_index",
    "target_subclass_index",
}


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
                    raise ValueError(
                        "This runner supports subclass novelty only; all superclasses must be known."
                    )
                if (
                    name != "evaluation"
                    or row["target_superclass_index"] != novel_ids["superclass"]
                    or row["target_subclass_index"] != novel_ids["subclass"]
                ):
                    raise ValueError(
                        "Novel superclasses must be evaluation-only and novel at both target levels."
                    )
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
            batch = features[offset : offset + batch_size]
            for level in LEVELS:
                outputs[level].append(heads[level](batch).softmax(dim=1))
    return {level: torch.cat(values) for level, values in outputs.items()}


def load_training_views(
    augmentation: AugmentationTrainingConfig,
    training_manifest: Path,
    train_rows: list[dict[str, str]],
    feature_identity: dict[str, Any],
    feature_dimension: int,
    device: Device,
) -> tuple[Tensor, dict[str, Any]]:
    import torch

    config = load_feature_config(augmentation.features_config)
    matrix, paths, metadata = load_feature_cache(
        config.output_directory, config.features_name, config.metadata_name
    )
    identity = metadata["identity"]
    encoder_keys = ("model", "revision", "checkpoint_sha256", "normalize", "manifest_sha256")
    if matrix.shape[1] != feature_dimension or any(
        identity.get(key) != feature_identity.get(key) for key in encoder_keys
    ):
        raise ValueError("Original and augmented caches must use the same encoder and audit.")
    if augmentation.index not in config.augmentation_indexes or "augmentation" not in identity:
        raise ValueError("The configured feature cache does not include this augmentation index.")
    provenance = identity["augmentation"]
    if provenance["training_manifest_sha256"].get(augmentation.index) != sha256_file(training_manifest):
        raise ValueError("Augmentation index belongs to a different training split.")
    index_file = config.image_root / f"{augmentation.index}.csv"
    index_hash = sha256_file(index_file)
    if provenance["index_sha256"].get(augmentation.index) != index_hash:
        raise ValueError("Augmentation index changed after feature extraction.")

    rows = read_csv(index_file, set(INDEX_FIELDS))
    source_hashes = {row["path"]: row["sha256"] for row in train_rows}
    view_rows = {(row["source_path"], row["variant"]): row["path"] for row in rows}
    expected = {(source, variant) for source in source_hashes for variant in VARIANTS}
    # Require exactly the views assigned to this split's training images.
    if (
        view_rows.keys() != expected
        or len(rows) != len(expected)
        or any(source_hashes.get(row["source_path"]) != row["source_sha256"] for row in rows)
    ):
        raise ValueError("Augmentation views do not match the training images.")
    by_path = {path: i for i, path in enumerate(paths)}
    indices = [[by_path[view_rows[(row["path"], variant)]] for variant in VARIANTS] for row in train_rows]
    return torch.from_numpy(matrix[indices]).to(device), {
        "feature_sha256": metadata["features_sha256"],
        "features_config_sha256": sha256_file(augmentation.features_config),
        "index": augmentation.index,
        "index_sha256": index_hash,
        "probability": augmentation.probability,
        "variants": list(VARIANTS),
    }


def choose_training_views(
    originals: Tensor, variants: Tensor, probability: float, generator: Generator
) -> Tensor:
    import torch

    count = len(originals)
    variant = torch.randint(variants.shape[1], (count,), generator=generator).to(originals.device)
    use_variant = (torch.rand(count, generator=generator) < probability).to(originals.device)
    rows = torch.arange(count, device=originals.device)
    return torch.where(use_variant.unsqueeze(1), variants[rows, variant], originals)


def fit_heads(
    train_x: Tensor,
    train_rows: list[dict[str, str]],
    calibration_x: Tensor,
    calibration_rows: list[dict[str, str]],
    orders: dict[str, list[str]],
    settings: dict[str, Any],
    novel_ids: dict[str, str],
    device: Device,
    *,
    augmented_x: Tensor | None = None,
    augmentation_probability: float = 0.5,
) -> tuple[ModuleDict, list[dict[str, float]], int]:
    import torch
    from torch.nn import functional as F

    torch.manual_seed(settings["seed"])
    heads = torch.nn.ModuleDict(
        {level: torch.nn.Linear(train_x.shape[1], len(orders[level])) for level in LEVELS}
    ).to(device)
    label_maps = {level: {label: i for i, label in enumerate(order)} for level, order in orders.items()}
    train_y = {
        level: torch.tensor(
            [label_maps[level][row[f"target_{level}_index"]] for row in train_rows], device=device
        )
        for level in LEVELS
    }
    masks, calibration_y = {}, {}
    for level in LEVELS:
        masks[level] = torch.tensor(
            [row[f"target_{level}_index"] != novel_ids[level] for row in calibration_rows], device=device
        )
        labels = [
            label_maps[level][row[f"target_{level}_index"]]
            for row in calibration_rows
            if row[f"target_{level}_index"] != novel_ids[level]
        ]
        if not labels:
            raise ValueError(f"No known {level} calibration examples.")
        calibration_y[level] = torch.tensor(labels, device=device)
    optimizer = torch.optim.AdamW(
        heads.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    generator = torch.Generator(device="cpu").manual_seed(settings["seed"])
    # Augmentation draws leave the baseline shuffle sequence intact.
    view_generator = torch.Generator(device="cpu").manual_seed(settings["seed"] + 1)
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history: list[dict[str, float]] = []
    for epoch in range(1, settings["epochs"] + 1):
        heads.train()
        permutation = torch.randperm(len(train_x), generator=generator)
        epoch_x = (
            train_x
            if augmented_x is None
            else choose_training_views(
                train_x,
                augmented_x,
                augmentation_probability,
                view_generator,
            )
        )
        total = 0.0
        for offset in range(0, len(train_x), settings["batch_size"]):
            indices = permutation[offset : offset + settings["batch_size"]].to(device)
            optimizer.zero_grad(set_to_none=True)
            batch = epoch_x[indices]
            loss = (
                F.cross_entropy(heads["superclass"](batch), train_y["superclass"][indices])
                * settings["superclass_loss_weight"]
                + F.cross_entropy(heads["subclass"](batch), train_y["subclass"][indices])
                * settings["subclass_loss_weight"]
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss.")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        heads.eval()
        with torch.no_grad():
            calibration_loss = sum(
                settings[f"{level}_loss_weight"]
                * F.cross_entropy(heads[level](calibration_x[masks[level]]), calibration_y[level]).item()
                for level in LEVELS
            )
        history.append(
            {
                "epoch": epoch,
                "training_loss": total / len(train_x),
                "known_calibration_loss": calibration_loss,
            }
        )
        if calibration_loss < best_loss:
            best_loss, best_epoch, stale = calibration_loss, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in heads.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch}: training loss={total / len(train_x):.4f}; calibration loss={calibration_loss:.4f}",
                flush=True,
            )
        if stale >= settings["patience"]:
            break
    if best_state is None:
        raise ValueError("Training did not produce a usable checkpoint.")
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
    return {
        **{f"{level}_labels": orders[level] + [novel_ids[level]] for level in LEVELS},
        "predictions": [
            {"path": row["path"], **{f"{level}_probabilities": scores[level][i] for level in LEVELS}}
            for i, row in enumerate(rows)
        ],
    }


def train_from_config(config_path: Path) -> dict[str, Any]:
    import torch

    config = load_training_config(config_path)
    paths = config.paths
    if paths["output_directory"].exists():
        raise ValueError(
            "Run output directory already exists; choose a new directory to preserve the previous run."
        )
    features_config = load_feature_config(paths["features_config"])
    matrix, feature_paths, feature_metadata = load_feature_cache(
        features_config.output_directory, features_config.features_name, features_config.metadata_name
    )
    if (
        hashlib.sha256(features_config.manifest.read_bytes()).hexdigest()
        != feature_metadata["identity"]["manifest_sha256"]
    ):
        raise ValueError("The feature cache belongs to a different audit manifest.")
    audit_rows = read_csv(features_config.manifest, {"path", "sha256", "superclass_index", "subclass_index"})
    train_rows = read_csv(paths["train"], REQUIRED)
    calibration_rows = read_csv(paths["calibration"], REQUIRED)
    novel_ids = {level: config.labels[f"novel_{level}_index"] for level in LEVELS}
    validate_partitions(
        {"train": train_rows, "calibration": calibration_rows}, audit_rows, feature_paths, novel_ids
    )
    orders = {level: sorted({row[f"target_{level}_index"] for row in train_rows}) for level in LEVELS}
    device = select_device(config.training["device"])
    print(
        f"Selected device: {device}; heads: {len(orders['superclass'])} superclasses, {len(orders['subclass'])} subclasses",
        flush=True,
    )
    index = {path: i for i, path in enumerate(feature_paths)}
    train_x = feature_tensor(train_rows, matrix, index, device)
    calibration_x = feature_tensor(calibration_rows, matrix, index, device)
    augmented_x, augmentation_metadata = None, None
    probability = 0.5
    if config.augmentation is not None:
        augmented_x, augmentation_metadata = load_training_views(
            config.augmentation,
            paths["train"],
            train_rows,
            feature_metadata["identity"],
            matrix.shape[1],
            device,
        )
        probability = config.augmentation.probability
        augmentation_metadata["sampling_seed"] = config.training["seed"] + 1
        print(
            f"Training augmentation: {probability:.0%} chance of one saved variant per image per epoch",
            flush=True,
        )
    heads, history, best_epoch = fit_heads(
        train_x,
        train_rows,
        calibration_x,
        calibration_rows,
        orders,
        config.training,
        novel_ids,
        device,
        augmented_x=augmented_x,
        augmentation_probability=probability,
    )
    calibration_probabilities = predict_probabilities(heads, calibration_x, config.training["batch_size"])
    is_novel = torch.tensor(
        [row["target_subclass_index"] == novel_ids["subclass"] for row in calibration_rows], device=device
    )
    novelty = fit_confidence_calibrator(
        calibration_probabilities["subclass"],
        is_novel,
        **config.calibration,
        target_novel_prior=config.target_novel_prior,
    )
    print(f"Subclass confidence calibration complete: BCE={novelty['binary_cross_entropy']:.4f}", flush=True)

    # Evaluation targets are first read after checkpoint and novelty calibration are fixed.
    evaluation_rows = read_csv(paths["evaluation"], REQUIRED)
    validate_partitions(
        {"train": train_rows, "calibration": calibration_rows, "evaluation": evaluation_rows},
        audit_rows,
        feature_paths,
        novel_ids,
    )
    evaluation_x = feature_tensor(evaluation_rows, matrix, index, device)
    probabilities = predict_probabilities(heads, evaluation_x, config.training["batch_size"])
    closed_payload = prediction_payload(evaluation_rows, orders, probabilities, novel_ids)
    payload = prediction_payload(evaluation_rows, orders, probabilities, novel_ids, novelty)
    reports = {}
    for key, predictions in [("closed_metrics", closed_payload), ("metrics", payload)]:
        reports[key] = evaluate_predictions(
            evaluation_rows,
            train_rows,
            predictions,
            novel_superclass_index=novel_ids["superclass"],
            novel_subclass_index=novel_ids["subclass"],
        )
    metadata = {
        "protocol": "frozen_linear_heads_subclass_novelty",
        "device": str(device),
        "best_epoch": best_epoch,
        "training": config.training,
        "calibration_settings": config.calibration,
        "labels": config.labels,
        "label_order": orders,
        "feature_identity": feature_metadata["identity"],
        "feature_sha256": feature_metadata["features_sha256"],
        "input_sha256": {
            key: hashlib.sha256(value.read_bytes()).hexdigest()
            for key, value in paths.items()
            if key != "output_directory"
        },
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "code_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ["training.py", "training_config.py", "novelty.py", "runtime.py", "evaluation.py"]
        },
        "versions": {package: version(package) for package in ["torch", "numpy"]},
        "partition_counts": {
            "train": len(train_rows),
            "calibration": len(calibration_rows),
            "evaluation": len(evaluation_rows),
        },
        "limitations": [
            "Single seed; no uncertainty estimate.",
            "Novel superclass probability is zero in this subclass-only experiment.",
            "Novel probabilities depend on the calibration prior; hidden-test prevalence may differ.",
            "Seeded runs need not be bitwise identical across hardware or software versions.",
        ],
    }
    if config.target_novel_prior is not None:
        metadata["calibration_settings"] = {
            **config.calibration,
            "target_novel_prior": config.target_novel_prior,
        }
    if augmentation_metadata is not None:
        metadata["augmentation"] = augmentation_metadata
    outputs = {
        "history": history,
        "calibration": novelty,
        "predictions": payload,
        "closed_predictions": closed_payload,
        "metadata": metadata,
        **reports,
    }
    paths["output_directory"].parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=paths["output_directory"].parent, prefix=".head-training-"
    ) as temporary:
        staging = Path(temporary)
        for name, value in outputs.items():
            (staging / config.outputs[name]).write_text(
                json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        torch.save(
            {
                "state_dict": {key: value.cpu() for key, value in heads.state_dict().items()},
                "label_order": orders,
                "feature_dimension": matrix.shape[1],
                "novelty_calibration": novelty,
                "best_epoch": best_epoch,
            },
            staging / config.outputs["checkpoint"],
        )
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
