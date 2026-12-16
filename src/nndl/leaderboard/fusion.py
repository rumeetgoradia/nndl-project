"""Compare CLIP and combined subclass features under identical CLIP superclass decisions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from nndl.augmentation import sha256_file
from nndl.features import load_feature_cache, load_feature_config
from nndl.final_model import make_heads
from nndl.leaderboard.knn import neighbor_scores
from nndl.rejection import reject_mask, select_cutoffs, threshold_statistics
from nndl.runtime import select_device
from nndl.superclass import fit_known_gate, hierarchy_parents
from nndl.tables import read_csv
from nndl.training import LEVELS, REQUIRED, feature_tensor, fit_heads, validate_partitions
from nndl.training_config import load_training_config


def load_embeddings(path: Path) -> tuple[np.ndarray, list[str], dict]:
    config = load_feature_config(path)
    matrix, paths, metadata = load_feature_cache(
        config.output_directory, config.features_name, config.metadata_name
    )
    identity = metadata["identity"]
    if (
        not identity["normalize"]
        or identity["manifest_sha256"] != sha256_file(config.manifest)
        or identity["model"] != config.model_name
        or identity["revision"] != config.revision
    ):
        raise ValueError(f"Expected normalized features matching {path}")
    return matrix, paths, metadata


def combine(clip: Tensor, dino: Tensor) -> Tensor:
    """Give the two unit-length embeddings equal weight."""
    return torch.cat((clip, dino), dim=1) / 2**0.5


def evaluate(
    logits: Tensor,
    allowed: Tensor,
    rejected: Tensor,
    labels: list[str],
    targets: np.ndarray,
    novel: str,
    boundary: int,
    minimum: float,
) -> dict:
    confidence, winner = logits.masked_fill(~allowed, -torch.inf).softmax(1).max(1)
    correct = np.array(labels)[winner.cpu().numpy()] == targets
    unknown = targets == novel
    # Superclass rejects stay novel regardless of the subclass cutoff.
    scores = (1 - confidence).masked_fill(rejected, 1.0).cpu().numpy()
    _, balanced, _ = select_cutoffs(
        scores[:boundary], unknown[:boundary], correct[:boundary] & ~rejected[:boundary].cpu().numpy(), 0.95
    )
    if balanced.get("threshold", 0) >= 1:
        balanced = {"kind": "threshold", "threshold": float(np.nextafter(1.0, 0.0))}
    results = {}
    for name, rule in [("fixed", {"kind": "threshold", "threshold": 1 - minimum}), ("balanced", balanced)]:
        stats = threshold_statistics(scores[boundary:], unknown[boundary:], correct[boundary:], rule)
        reject = reject_mask(scores[boundary:], rule)
        hits = np.where(reject, unknown[boundary:], correct[boundary:])
        results[name] = {"rule": rule, "accuracy": float(hits.mean()), **stats}
    return results


def run(split: Path, args: argparse.Namespace, device: torch.device) -> dict:
    config = load_training_config(split)
    clip, paths, cache = load_embeddings(config.paths["features_config"])
    dino, dino_paths, extra = load_embeddings(args.dino)
    if paths != dino_paths or cache["identity"]["manifest_sha256"] != extra["identity"]["manifest_sha256"]:
        raise ValueError("Embedding rows must refer to the same audited images in the same order.")
    source = config.paths["output_directory"]
    metadata = json.loads((source / config.outputs["metadata"]).read_text())
    parts = ("train", "calibration", "evaluation")
    if metadata["feature_sha256"] != cache["features_sha256"] or any(
        metadata["input_sha256"][p] != sha256_file(config.paths[p]) for p in parts
    ):
        raise ValueError("CLIP run does not match the features and partitions.")
    audit = read_csv(
        load_feature_config(args.dino).manifest, {"path", "sha256", "superclass_index", "subclass_index"}
    )
    groups = {p: read_csv(config.paths[p], REQUIRED) for p in parts}
    novel = {level: config.labels[f"novel_{level}_index"] for level in LEVELS}
    validate_partitions(groups, audit, paths, novel)
    train, calibration = groups["train"], groups["calibration"]
    queries = calibration + groups["evaluation"]
    boundary = len(calibration)
    index = {p: i for i, p in enumerate(paths)}
    train_x = feature_tensor(train, clip, index, device)
    query_x = feature_tensor(queries, clip, index, device)
    joint_train = combine(train_x, feature_tensor(train, dino, index, device))
    joint_queries = combine(query_x, feature_tensor(queries, dino, index, device))

    checkpoint = source / config.outputs["checkpoint"]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    orders = {level: sorted({row[f"target_{level}_index"] for row in train}) for level in LEVELS}
    if orders != saved["label_order"]:
        raise ValueError("CLIP label order mismatch.")
    baseline = make_heads(clip.shape[1], orders, device)
    baseline.load_state_dict(saved["state_dict"])
    baseline.eval().requires_grad_(False)
    distance = neighbor_scores(train_x, query_x, [args.k], args.batch)[f"k={args.k}"]
    gate = fit_known_gate(distance[:boundary], args.acceptance, 1.0, 1e-6)
    rejected = distance > gate["threshold"]
    parent = baseline["superclass"](query_x).argmax(1, keepdim=True)
    allowed = parent == hierarchy_parents(train, orders, device).unsqueeze(0)
    targets = np.array([row["target_subclass_index"] for row in queries])
    # The saved CLIP head handles all parent decisions, including during evaluation.
    settings = {**config.training, "superclass_loss_weight": 0.0}
    joint, _, epoch = fit_heads(
        joint_train, train, joint_queries[:boundary], calibration, orders, settings, novel, device
    )
    joint.eval().requires_grad_(False)
    report = {
        "clip_sha256": cache["features_sha256"],
        "dino_sha256": extra["features_sha256"],
        "checkpoint_sha256": sha256_file(checkpoint),
        "config_sha256": sha256_file(split),
        "k": args.k,
        "gate": gate,
        "epoch": epoch,
        "device": str(device),
        "evaluation_counts": {
            "known": int((targets[boundary:] != novel["subclass"]).sum()),
            "novel": int((targets[boundary:] == novel["subclass"]).sum()),
        },
    }
    for name, model, values in [("clip", baseline, query_x), ("combined", joint, joint_queries)]:
        result = evaluate(
            model["subclass"](values),
            allowed,
            rejected,
            orders["subclass"],
            targets,
            novel["subclass"],
            boundary,
            args.minimum,
        )
        report[name] = result
        for policy, metrics in result.items():
            print(
                f"{split.stem} {name} {policy} known {metrics['known_accuracy']:.2%} "
                f"novel {metrics['novel_accuracy']:.2%} overall {metrics['accuracy']:.2%} "
                f"balanced {metrics['balanced_accuracy']:.2%}",
                flush=True,
            )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=Path, nargs="+", required=True)
    parser.add_argument("--dino", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--minimum", type=float, default=0.92)
    parser.add_argument("--acceptance", type=float, default=0.95)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if not 0 < args.minimum < 1 or args.batch < 1 or args.output.exists():
        parser.error("Use a confidence in (0, 1), a positive batch size and a new output path.")
    device = select_device(args.device)
    results = {str(path): run(path, args, device) for path in args.heads}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
