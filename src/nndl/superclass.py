"""Leave-one-superclass-out evaluation with known-only superclass rejection tuning."""

import argparse
import hashlib
import json
import math
import tempfile
from importlib.metadata import version
from pathlib import Path

from nndl.evaluation import evaluate_predictions
from nndl.features import load_feature_cache, load_feature_config
from nndl.novelty import fit_score_calibrator, novelty_probability
from nndl.prototype_config import load_prototype_config
from nndl.prototypes import build_prototypes, prototype_scores, select_temperatures
from nndl.runtime import select_device
from nndl.splits import load_split_config, save_splits
from nndl.superclass_config import load_superclass_config
from nndl.tables import read_csv
from nndl.training import LEVELS, REQUIRED, feature_tensor, fit_heads, validate_partitions
from nndl.training_config import load_training_config


def fit_known_gate(scores, known_acceptance, width_multiplier, minimum_width):
    """No unknown superclass examples are used; select a known-score quantile."""
    import torch

    if scores.ndim != 1 or not len(scores) or not torch.isfinite(scores).all():
        raise ValueError("Gate scores must be a finite nonempty vector.")
    if not 0 < known_acceptance < 1 or width_multiplier <= 0 or minimum_width <= 0:
        raise ValueError("Invalid superclass gate settings.")
    rank = math.ceil(known_acceptance * len(scores)) - 1
    threshold = scores.sort().values[rank].item()
    width = max(scores.std(unbiased=False).item() * width_multiplier, minimum_width)
    return {
        "method": "known_only_quantile",
        "threshold": threshold,
        "width": width,
        "target_known_acceptance": known_acceptance,
        "validation_known_acceptance": (scores <= threshold).float().mean().item(),
        "validation_examples": len(scores),
        "unknown_superclass_examples_used": 0,
        "probability_note": "Fixed sigmoid smoothing around the cutoff; not calibrated as P(novel superclass).",
    }


def hierarchy_parents(train, orders, device):
    import torch

    parent = {row["subclass_index"]: row["superclass_index"] for row in train}
    return torch.tensor(
        [orders["superclass"].index(parent[label]) for label in orders["subclass"]], device=device
    )


def model_outputs(method, model, features, parents, batch_size, temperatures=None):
    """Route known subclass predictions through the selected known superclass."""
    import torch

    if method == "prototypes":
        scores = prototype_scores(features, model, batch_size)
        probabilities = {level: (scores[level] / temperatures[level]).softmax(1) for level in LEVELS}
        return probabilities, 1 - scores["superclass"].max(1).values, 1 - scores["subclass"].max(1).values
    model.eval()
    outputs = {level: [] for level in LEVELS}
    with torch.no_grad():
        for offset in range(0, len(features), batch_size):
            batch = features[offset : offset + batch_size]
            coarse = model["superclass"](batch).softmax(1)
            allowed = parents.unsqueeze(0) == coarse.argmax(1, keepdim=True)
            fine = model["subclass"](batch).masked_fill(~allowed, float("-inf")).softmax(1)
            outputs["superclass"].append(coarse)
            outputs["subclass"].append(fine)
    probabilities = {level: torch.cat(values) for level, values in outputs.items()}
    return (
        probabilities,
        1 - probabilities["superclass"].max(1).values,
        1 - probabilities["subclass"].max(1).values,
    )


def superclass_payload(
    rows,
    orders,
    probabilities,
    coarse_scores,
    fine_scores,
    gate,
    fine_calibration,
    novel_ids,
    reject_superclass=True,
):
    """Explicit hierarchical decisions; score-smoothed probabilities for CE analysis."""
    import torch

    if not reject_superclass:
        q_super = torch.zeros_like(coarse_scores)
    elif gate.get("probability_method", "sigmoid") == "score_ratio":
        # Anchor ideal known-class confidence (score zero) to zero novel mass.
        # The positive threshold is the 50% crossing; this remains a heuristic.
        q_super = coarse_scores / (coarse_scores + gate["threshold"]).clamp_min(1e-12)
    elif gate.get("probability_method", "sigmoid") == "sigmoid":
        q_super = torch.sigmoid((coarse_scores - gate["threshold"]) / gate["width"])
    else:
        raise ValueError("Unknown superclass probability method.")
    q_fine = novelty_probability(fine_scores, fine_calibration)
    coarse_probabilities = torch.cat(
        [(1 - q_super).unsqueeze(1) * probabilities["superclass"], q_super.unsqueeze(1)], 1
    )
    conditional_fine = torch.cat(
        [(1 - q_fine).unsqueeze(1) * probabilities["subclass"], q_fine.unsqueeze(1)], 1
    )
    total_fine_novel = q_super + (1 - q_super) * q_fine
    fine_probabilities = torch.cat(
        [(1 - q_super).unsqueeze(1) * conditional_fine[:, :-1], total_fine_novel.unsqueeze(1)], 1
    )
    coarse_indices = probabilities["superclass"].argmax(1).cpu().tolist()
    fine_indices = conditional_fine.argmax(1).cpu().tolist()
    rejected = (
        (coarse_scores > gate["threshold"]).cpu().tolist() if reject_superclass else [False] * len(rows)
    )
    coarse_values, fine_values = coarse_probabilities.cpu().tolist(), fine_probabilities.cpu().tolist()
    fine_order = orders["subclass"] + [novel_ids["subclass"]]
    return {
        "superclass_labels": orders["superclass"] + [novel_ids["superclass"]],
        "subclass_labels": fine_order,
        "predictions": [
            {
                "path": row["path"],
                "superclass_probabilities": coarse_values[i],
                "subclass_probabilities": fine_values[i],
                "predicted_superclass_index": novel_ids["superclass"]
                if rejected[i]
                else orders["superclass"][coarse_indices[i]],
                "predicted_subclass_index": novel_ids["subclass"]
                if rejected[i]
                else fine_order[fine_indices[i]],
            }
            for i, row in enumerate(rows)
        ],
    }


def run_superclass_experiments(config_path: Path):
    import torch

    config = load_superclass_config(config_path)
    if config.paths["output_directory"].exists():
        raise ValueError("Output directory already exists; choose a new directory.")
    heads_config = load_training_config(config.paths["heads_config"])
    prototypes_config = load_prototype_config(config.paths["prototypes_config"])
    if heads_config.labels != prototypes_config.labels:
        raise ValueError("Source configurations disagree about novel label IDs.")
    novel_ids = {level: heads_config.labels[f"novel_{level}_index"] for level in LEVELS}
    features_config = load_feature_config(config.paths["features_config"])
    matrix, feature_paths, feature_metadata = load_feature_cache(
        features_config.output_directory, features_config.features_name, features_config.metadata_name
    )
    if (
        hashlib.sha256(features_config.manifest.read_bytes()).hexdigest()
        != feature_metadata["identity"]["manifest_sha256"]
    ):
        raise ValueError("Feature cache belongs to a different audit manifest.")
    audit = read_csv(features_config.manifest, {"path", "sha256", "superclass_index", "subclass_index"})
    index = {path: i for i, path in enumerate(feature_paths)}
    device = select_device(config.inference["device"])
    root = config.paths["output_directory"]
    root.parent.mkdir(parents=True, exist_ok=True)
    summary = {}
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".superclass-") as temporary:
        staging = Path(temporary)
        for fold, split_path in config.folds.items():
            split = load_split_config(split_path)
            if split.settings.held_out_superclass_index is None:
                raise ValueError(f"Fold {fold} must hold out an entire superclass.")
            if (split.settings.novel_superclass_index, split.settings.novel_subclass_index) != (
                novel_ids["superclass"],
                novel_ids["subclass"],
            ):
                raise ValueError("Split and model novel label IDs differ.")
            if (
                hashlib.sha256(split.manifest.read_bytes()).hexdigest()
                != feature_metadata["identity"]["manifest_sha256"]
            ):
                raise ValueError("Fold belongs to a different audit manifest.")
            save_splits(split)
            files = {
                name: split.output_directory / split.output_names[name]
                for name in ["train", "calibration", "evaluation"]
            }
            train = read_csv(files["train"], REQUIRED)
            validation = read_csv(files["calibration"], REQUIRED)
            validate_partitions({"train": train, "calibration": validation}, audit, feature_paths, novel_ids)
            train_x = feature_tensor(train, matrix, index, device)
            validation_x = feature_tensor(validation, matrix, index, device)
            orders = {level: sorted({row[f"target_{level}_index"] for row in train}) for level in LEVELS}
            if len(orders["superclass"]) < 2:
                raise ValueError("Retain at least two known superclasses.")
            parents = hierarchy_parents(train, orders, device)
            summary[fold] = {}
            prepared = {}
            for method in config.methods:
                print(f"Fold {fold}, method {method}, device {device}", flush=True)
                temperatures, best_epoch, counts = None, None, None
                if method == "heads":
                    model, history, best_epoch = fit_heads(
                        train_x,
                        train,
                        validation_x,
                        validation,
                        orders,
                        heads_config.training,
                        novel_ids,
                        device,
                    )
                else:
                    model, prototype_orders, counts = build_prototypes(train_x, train)
                    if prototype_orders != orders:
                        raise ValueError("Prototype class orders differ from training labels.")
                    scores = prototype_scores(validation_x, model, config.inference["batch_size"])
                    temperatures, history = select_temperatures(
                        scores,
                        validation,
                        orders,
                        prototypes_config.temperature["candidates"],
                        novel_ids,
                        config.gate["epsilon"],
                    )
                probabilities, coarse_scores, fine_scores = model_outputs(
                    method, model, validation_x, parents, config.inference["batch_size"], temperatures
                )
                gate = fit_known_gate(
                    coarse_scores,
                    config.gate["known_acceptance"],
                    config.gate["width_multiplier"],
                    config.gate["minimum_width"],
                )
                fine_novel = torch.tensor(
                    [row["target_subclass_index"] == novel_ids["subclass"] for row in validation],
                    device=device,
                )
                calibration = fit_score_calibrator(
                    fine_scores,
                    fine_novel,
                    **config.calibration,
                    method=f"{method}_subclass_within_known_superclass",
                )
                prepared[method] = {
                    "model": model,
                    "temperatures": temperatures,
                    "history": history,
                    "best_epoch": best_epoch,
                    "gate": gate,
                    "calibration": calibration,
                    "counts": counts,
                }
                print(f"{fold}/{method}: superclass cutoff fixed on known validation images only", flush=True)

            # Both methods' cutoffs/calibration are fixed before this fold's evaluation labels are read.
            evaluation = read_csv(files["evaluation"], REQUIRED)
            validate_partitions(
                {"train": train, "calibration": validation, "evaluation": evaluation},
                audit,
                feature_paths,
                novel_ids,
                allow_novel_superclasses=True,
            )
            actual_unknown = {
                row["superclass_index"]
                for row in evaluation
                if row["target_superclass_index"] == novel_ids["superclass"]
            }
            if actual_unknown != {split.settings.held_out_superclass_index}:
                raise ValueError("Evaluation fold does not match its configured held-out superclass.")
            evaluation_x = feature_tensor(evaluation, matrix, index, device)
            for method, fitted in prepared.items():
                probabilities, coarse_scores, fine_scores = model_outputs(
                    method,
                    fitted["model"],
                    evaluation_x,
                    parents,
                    config.inference["batch_size"],
                    fitted["temperatures"],
                )
                payload = superclass_payload(
                    evaluation,
                    orders,
                    probabilities,
                    coarse_scores,
                    fine_scores,
                    fitted["gate"],
                    fitted["calibration"],
                    novel_ids,
                )
                baseline_payload = superclass_payload(
                    evaluation,
                    orders,
                    probabilities,
                    coarse_scores,
                    fine_scores,
                    fitted["gate"],
                    fitted["calibration"],
                    novel_ids,
                    reject_superclass=False,
                )
                reports = {
                    name: evaluate_predictions(
                        evaluation,
                        train,
                        predictions,
                        **heads_config.labels,
                        epsilon=config.gate["epsilon"],
                        use_explicit_decisions=True,
                    )
                    for name, predictions in [("metrics", payload), ("baseline_metrics", baseline_payload)]
                }
                summary[fold][method] = {
                    "superclass": reports["metrics"]["superclass"],
                    "subclass": reports["metrics"]["subclass"],
                    "by_case": reports["metrics"]["by_case"],
                    "hierarchy": reports["metrics"]["hierarchy"],
                    "no_superclass_rejection": {
                        level: reports["baseline_metrics"][level] for level in LEVELS
                    },
                    "gate": fitted["gate"],
                }
                metadata = {
                    "protocol": "leave_one_superclass_out_known_only_gate",
                    "fold": fold,
                    "method": method,
                    "device": str(device),
                    "held_out_superclass_index": split.settings.held_out_superclass_index,
                    "label_order": orders,
                    "best_epoch": fitted["best_epoch"],
                    "temperatures": fitted["temperatures"],
                    "prototype_image_counts": fitted["counts"],
                    "training_settings": heads_config.training if method == "heads" else None,
                    "calibration_settings": config.calibration,
                    "superclass_gate_settings": config.gate,
                    "feature_identity": feature_metadata["identity"],
                    "feature_sha256": feature_metadata["features_sha256"],
                    "input_sha256": {
                        name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()
                    },
                    "partition_counts": {
                        "train": len(train),
                        "calibration": len(validation),
                        "evaluation": len(evaluation),
                    },
                    "limitations": [
                        "No novel superclass examples were used for calibration; superclass probabilities are heuristic sigmoid scores.",
                        "Overall/subclass probability estimates inherit that uncertainty; CE is reported, not claimed calibrated.",
                        "Explicit hard decisions follow superclass-then-subclass routing; probability vectors are not claimed to form a coherent joint hierarchy.",
                        "Folds overlap in images and classes; do not treat them as independent repetitions.",
                    ],
                }
                directory = staging / fold / method
                directory.mkdir(parents=True)
                outputs = {
                    "predictions": payload,
                    "baseline_predictions": baseline_payload,
                    "calibration": {"superclass_gate": fitted["gate"], "subclass": fitted["calibration"]},
                    "history": fitted["history"],
                    "metadata": metadata,
                    **reports,
                }
                for name, value in outputs.items():
                    (directory / config.outputs[name]).write_text(
                        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                    )
                checkpoint = {
                    "method": method,
                    "label_order": orders,
                    "feature_dimension": matrix.shape[1],
                    "parents": parents.cpu(),
                    "temperatures": fitted["temperatures"],
                    "superclass_gate": fitted["gate"],
                    "subclass_calibration": fitted["calibration"],
                }
                checkpoint["state_dict" if method == "heads" else "prototypes"] = {
                    key: value.detach().cpu()
                    for key, value in (
                        fitted["model"].state_dict() if method == "heads" else fitted["model"]
                    ).items()
                }
                torch.save(checkpoint, directory / config.outputs["checkpoint"])
                coarse = reports["metrics"]["superclass"]
                print(
                    f"{fold}/{method}: known superclass accuracy={coarse['seen']['accuracy']:.4f}; novel detection={coarse['novel']['accuracy']:.4f}",
                    flush=True,
                )
            del prepared
        metadata = {
            "device": str(device),
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "input_sha256": {
                name: hashlib.sha256(path.read_bytes()).hexdigest()
                for name, path in config.paths.items()
                if name != "output_directory"
            },
            "fold_config_sha256": {
                name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in config.folds.items()
            },
            "code_sha256": {
                name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in [
                    "superclass.py",
                    "superclass_config.py",
                    "training.py",
                    "prototypes.py",
                    "novelty.py",
                    "evaluation.py",
                    "runtime.py",
                ]
            },
            "versions": {package: version(package) for package in ["torch", "numpy"]},
            "inference": config.inference,
            "calibration": config.calibration,
            "superclass_rejection": config.gate,
        }
        (staging / config.outputs["summary"]).write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        (staging / config.outputs["metadata"]).write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n"
        )
        if root.exists():
            raise ValueError("Output appeared during execution; refusing to replace it.")
        staging.rename(root)
    print(f"Superclass experiments saved to {root}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        run_superclass_experiments(args.config)
    except ImportError as error:
        parser.error(f"Install ML dependencies with uv sync --extra ml --locked: {error}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
