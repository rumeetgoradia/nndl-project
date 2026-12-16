"""Compare confidence and kNN rejection with the same frozen classifiers."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from nndl.augmentation import sha256_file
from nndl.features import load_feature_cache, load_feature_config
from nndl.final_model import make_heads
from nndl.rejection import select_cutoffs, threshold_statistics
from nndl.runtime import select_device
from nndl.splits import load_split_config
from nndl.superclass import fit_known_gate, hierarchy_parents, model_outputs
from nndl.superclass_config import load_superclass_config
from nndl.tables import read_csv
from nndl.training import LEVELS, REQUIRED, feature_tensor, validate_partitions
from nndl.training_config import load_training_config


@dataclass(frozen=True)
class Fold:
    level: str
    files: dict[str, Path]
    checkpoint: Path
    metadata: Path


def neighbor_scores(train: Tensor, queries: Tensor, neighbors: list[int], batch: int) -> dict[str, Tensor]:
    """Cosine distance to each kth neighbor, using training images only."""
    if not neighbors or min(neighbors) < 1 or max(neighbors) > len(train):
        raise ValueError("Each k must be between one and the training set size.")
    reference = torch.nn.functional.normalize(train).T
    ranks = [k - 1 for k in neighbors]
    distances = []
    for chunk in queries.split(batch):
        similarities = torch.nn.functional.normalize(chunk) @ reference
        distances.append(1 - similarities.topk(max(neighbors)).values[:, ranks])
    return dict(zip((f"k={k}" for k in neighbors), torch.cat(distances).T))


def folds(config_path: Path, heads: list[Path]) -> dict[str, Fold]:
    config = load_superclass_config(config_path)
    result = {}
    parts = ("train", "calibration", "evaluation")
    for name, path in config.folds.items():
        split = load_split_config(path)
        files = {p: split.output_directory / split.output_names[p] for p in parts}
        run = config.paths["output_directory"] / name / "heads"
        result[name] = Fold(
            "superclass", files, run / config.outputs["checkpoint"], run / config.outputs["metadata"]
        )
    for path in heads:
        source = load_training_config(path)
        run = source.paths["output_directory"]
        result[path.stem] = Fold(
            "subclass",
            {p: source.paths[p] for p in parts},
            run / source.outputs["checkpoint"],
            run / source.outputs["metadata"],
        )
    return result


def compare(
    scores: dict[str, Tensor],
    targets: np.ndarray,
    predicted: np.ndarray,
    novel_id: str,
    boundary: int,
    acceptance: float,
    level: str,
) -> dict:
    novel = targets == novel_id
    correct = predicted == targets
    results = {}
    for method, values in scores.items():
        calibration = values[:boundary]
        if level == "superclass":
            gate = fit_known_gate(calibration, acceptance, 1.0, 1e-6)
            rule = {"kind": "threshold", "threshold": gate["threshold"]}
        else:
            _, rule, _ = select_cutoffs(
                calibration.cpu().numpy(), novel[:boundary], correct[:boundary], acceptance
            )
        stats = threshold_statistics(
            values[boundary:].cpu().numpy(), novel[boundary:], correct[boundary:], rule
        )
        results[method] = {"rule": rule, **stats}
    return results


def rejection_masks(scores: Tensor, cutoff: float, fine: Tensor, minimum: float) -> tuple[Tensor, Tensor]:
    """An unknown parent forces an unknown child even for confident predictions."""
    if not 0 < minimum < 1:
        raise ValueError("Subclass confidence must lie between zero and one.")
    unknown = scores > cutoff
    return unknown, unknown | (fine > 1 - minimum)


def run(args: argparse.Namespace) -> dict:
    config = load_superclass_config(args.config)
    settings = load_training_config(config.paths["heads_config"])
    novel = {level: settings.labels[f"novel_{level}_index"] for level in LEVELS}
    features = load_feature_config(config.paths["features_config"])
    matrix, paths, cache = load_feature_cache(
        features.output_directory, features.features_name, features.metadata_name
    )
    if sha256_file(features.manifest) != cache["identity"]["manifest_sha256"]:
        raise ValueError("Wrong feature manifest.")
    audit = read_csv(features.manifest, {"path", "sha256", "superclass_index", "subclass_index"})
    index = {path: i for i, path in enumerate(paths)}
    device = select_device(config.inference["device"])
    batch = config.inference["batch_size"]
    acceptance = config.gate["known_acceptance"]
    report = {"device": str(device), "known_acceptance_target": acceptance, "folds": {}}
    for name, fold in folds(args.config, args.heads).items():
        metadata = json.loads(fold.metadata.read_text())
        if metadata["feature_sha256"] != cache["features_sha256"] or any(
            sha256_file(path) != metadata["input_sha256"][key] for key, path in fold.files.items()
        ):
            raise ValueError(f"Feature or partition mismatch for {name}")
        groups = {key: read_csv(path, REQUIRED) for key, path in fold.files.items()}
        validate_partitions(groups, audit, paths, novel, allow_novel_superclasses=fold.level == "superclass")
        train = groups["train"]
        rows = groups["calibration"] + groups["evaluation"]
        checkpoint = torch.load(fold.checkpoint, map_location="cpu", weights_only=True)
        orders = {level: sorted({r[f"target_{level}_index"] for r in train}) for level in LEVELS}
        if checkpoint["label_order"] != orders:
            raise ValueError(f"Checkpoint classes do not match {name}")
        model = make_heads(matrix.shape[1], orders, device)
        model.load_state_dict(checkpoint["state_dict"])
        queries = feature_tensor(rows, matrix, index, device)
        probs, coarse, fine = model_outputs(
            "heads", model, queries, hierarchy_parents(train, orders, device), batch
        )
        scores = {"confidence": coarse if fold.level == "superclass" else fine}
        scores.update(neighbor_scores(feature_tensor(train, matrix, index, device), queries, args.k, batch))
        predicted = np.array(orders[fold.level])[probs[fold.level].argmax(1).cpu().numpy()]
        targets = np.array([row[f"target_{fold.level}_index"] for row in rows])
        results = compare(
            scores, targets, predicted, novel[fold.level], len(groups["calibration"]), acceptance, fold.level
        )
        report["folds"][name] = {
            "level": fold.level,
            "checkpoint_sha256": sha256_file(fold.checkpoint),
            "evaluation_images": len(groups["evaluation"]),
            "results": results,
        }
        if args.minimum is not None:
            joint = {}
            boundary = len(groups["calibration"])
            for method, values in scores.items():
                distance = coarse if method == "confidence" else values
                cutoff = fit_known_gate(distance[:boundary], acceptance, 1.0, 1e-6)["threshold"]
                masks = rejection_masks(distance[boundary:], cutoff, fine[boundary:], args.minimum)
                joint[method] = {"cutoff": cutoff, "minimum": args.minimum}
                for level, mask in zip(LEVELS, masks):
                    labels = np.array(orders[level])[probs[level][boundary:].argmax(1).cpu().numpy()]
                    actual = np.array([r[f"target_{level}_index"] for r in groups["evaluation"]])
                    correct = np.where(mask.cpu().numpy(), novel[level], labels) == actual
                    joint[method][level] = float(correct.mean())
                print(
                    f"{name} joint {method} superclass {joint[method]['superclass']:.2%} "
                    f"subclass {joint[method]['subclass']:.2%}"
                )
            report["folds"][name]["joint"] = joint
        for method, stats in results.items():
            print(
                f"{name} {method} known {stats['known_accuracy']:.2%} "
                f"novel {stats['novel_accuracy']:.2%} balanced {stats['balanced_accuracy']:.2%}"
            )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="superclass experiment configuration")
    parser.add_argument(
        "--heads", nargs="*", type=Path, default=[], help="optional subclass training configs"
    )
    parser.add_argument("--k", nargs="+", type=int, default=[1, 5, 10, 20])
    parser.add_argument("--minimum", type=float, help="also compare gates with this fixed subclass cutoff")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
