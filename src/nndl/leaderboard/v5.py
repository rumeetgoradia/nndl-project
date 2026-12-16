"""Evaluate, refit, and export combined subclass novelty without test labels."""

import csv
import json
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import ModuleDict

from nndl.config import load_config as load_data_config
from nndl.final_model import all_class_orders, fit_all_heads, load_config, make_heads, sha, write_json
from nndl.leaderboard.fusion import load_embeddings
from nndl.leaderboard.fusion_export import COLUMNS, paired_features
from nndl.leaderboard.knn import neighbor_scores
from nndl.leaderboard.v5_scores import (
    Flags,
    NoveltyScores,
    class_relative_distance,
    matched_cutoff,
)
from nndl.rejection import reject_mask, select_cutoffs
from nndl.runtime import select_device
from nndl.superclass import fit_known_gate, hierarchy_parents
from nndl.tables import read_csv, read_mapping
from nndl.training import LEVELS, REQUIRED, fit_heads, validate_partitions
from nndl.training_config import TrainingConfig, load_training_config

TRAIN_CONFIG = Path("configs/final_train.toml")
PREDICT_CONFIG = Path("configs/final_predict.toml")
DINO_CONFIG = Path("configs/features_dinov2.toml")
DINO_TEST_CONFIG = Path("configs/features_dinov2_test.toml")
CONFIDENCE_WEIGHT = 0.5
SUPERCLASS_NEIGHBORS = 20


@dataclass(frozen=True)
class Embeddings:
    clip: Tensor
    combined: Tensor
    rows: list[dict[str, str]]
    index: dict[str, int]
    caches: dict[str, Any]

    def indices(self, rows: list[dict[str, str]]) -> list[int]:
        return [self.index[row["path"]] for row in rows]

    @property
    def hashes(self) -> dict[str, str]:
        return {name: cache["features_sha256"] for name, cache in self.caches.items()}


def training_embeddings(clip_config: Path, dino_config: Path, device: torch.device) -> Embeddings:
    combined, rows, caches = paired_features(clip_config, dino_config, device)
    clip, paths, _ = load_embeddings(clip_config)
    return Embeddings(
        torch.from_numpy(clip).to(device),
        combined,
        rows,
        {path: index for index, path in enumerate(paths)},
        caches,
    )


@dataclass(frozen=True)
class HoldoutScores:
    scores: NoveltyScores
    novel: Flags
    parent_rejected: Flags
    correct: Flags

    def apply_confidence_rule(self, rule: dict[str, Any]) -> Flags:
        confidence = np.where(self.parent_rejected, 1.0, self.scores.confidence)
        return self.parent_rejected | reject_mask(confidence, rule)

    def fit_confidence_rule(self, acceptance: float) -> dict[str, Any]:
        confidence = np.where(self.parent_rejected, 1.0, self.scores.confidence)
        _, rule, _ = select_cutoffs(confidence, self.novel, self.correct & ~self.parent_rejected, acceptance)
        if rule.get("threshold", 0) >= 1:
            return {"kind": "threshold", "threshold": float(np.nextafter(1.0, 0.0))}
        return rule

    def confidence_diagnostic(self, minimum: float) -> dict[str, int | float]:
        rejected = self.parent_rejected | (self.scores.confidence > 1 - minimum)
        correct_rejected = ~self.novel & self.correct & ~self.parent_rejected & rejected
        return {
            **self.metrics(rejected),
            "correct_familiar_rejected_by_subclass": int(correct_rejected.sum()),
        }

    def metrics(self, rejected: Flags) -> dict[str, int | float]:
        familiar_total = int((~self.novel).sum())
        novel_total = int(self.novel.sum())
        familiar_correct = int((~self.novel & self.correct & ~rejected).sum())
        novel_detected = int((self.novel & rejected).sum())
        familiar_accuracy = familiar_correct / familiar_total
        novel_detection = novel_detected / novel_total
        return {
            "familiar_total": familiar_total,
            "novel_total": novel_total,
            "familiar_correct": familiar_correct,
            "novel_detected": novel_detected,
            "familiar_accuracy": familiar_accuracy,
            "novel_detection": novel_detection,
            "equal_group_mean": (familiar_accuracy + novel_detection) / 2,
            "overall_accuracy": (familiar_correct + novel_detected) / len(self.novel),
        }


@dataclass(frozen=True)
class Holdout:
    config: TrainingConfig
    train: list[dict[str, str]]
    calibration: list[dict[str, str]]
    novel_ids: dict[str, str]
    clip_heads: ModuleDict
    joint_heads: ModuleDict
    orders: dict[str, list[str]]
    parent_columns: Tensor
    superclass_cutoff: float
    epoch: int

    @torch.inference_mode()
    def score(self, data: Embeddings, rows: list[dict[str, str]]) -> HoldoutScores:
        train_indices, indices = data.indices(self.train), data.indices(rows)
        clip, combined = data.clip[indices], data.combined[indices]
        parent = self.clip_heads["superclass"](clip).argmax(1, keepdim=True)
        allowed = parent == self.parent_columns.unsqueeze(0)
        probability, winner = (
            self.joint_heads["subclass"](combined).masked_fill(~allowed, -torch.inf).softmax(1).max(1)
        )
        predicted = np.asarray(self.orders["subclass"])[winner.cpu().numpy()]
        labels = np.asarray([row["target_subclass_index"] for row in rows])
        parent_score = neighbor_scores(data.clip[train_indices], clip, [SUPERCLASS_NEIGHBORS], 256)[
            f"k={SUPERCLASS_NEIGHBORS}"
        ]
        reference_labels = np.asarray([row["target_subclass_index"] for row in self.train])
        distance = class_relative_distance(
            data.combined[train_indices], reference_labels, combined, predicted
        )
        return HoldoutScores(
            NoveltyScores((1 - probability).cpu().numpy().astype(np.float64), distance),
            labels == self.novel_ids["subclass"],
            (parent_score > self.superclass_cutoff).cpu().numpy(),
            predicted == labels,
        )


def fit_holdout(path: Path, data: Embeddings, acceptance: float) -> Holdout:
    config = load_training_config(path)
    source = config.paths["output_directory"]
    metadata = json.loads((source / config.outputs["metadata"]).read_text())
    if metadata["feature_sha256"] != data.hashes["clip"] or any(
        metadata["input_sha256"][part] != sha(config.paths[part]) for part in ("train", "calibration")
    ):
        raise ValueError(f"CLIP checkpoint inputs differ for {path}.")
    train = read_csv(config.paths["train"], REQUIRED)
    calibration = read_csv(config.paths["calibration"], REQUIRED)
    novel_ids = {level: config.labels[f"novel_{level}_index"] for level in LEVELS}
    validate_partitions({"train": train, "calibration": calibration}, data.rows, list(data.index), novel_ids)
    train_indices, cal_indices = data.indices(train), data.indices(calibration)
    orders = {level: sorted({row[f"target_{level}_index"] for row in train}) for level in LEVELS}
    checkpoint = torch.load(source / config.outputs["checkpoint"], map_location="cpu", weights_only=True)
    if checkpoint["label_order"] != orders:
        raise ValueError(f"CLIP checkpoint labels differ for {path}.")
    device = data.combined.device
    clip_heads = make_heads(data.clip.shape[1], orders, device)
    clip_heads.load_state_dict(checkpoint["state_dict"])
    settings = {**config.training, "superclass_loss_weight": 0.0}
    joint, _, epoch = fit_heads(
        data.combined[train_indices],
        train,
        data.combined[cal_indices],
        calibration,
        orders,
        settings,
        novel_ids,
        device,
    )
    distances = neighbor_scores(
        data.clip[train_indices], data.clip[cal_indices], [SUPERCLASS_NEIGHBORS], 256
    )[f"k={SUPERCLASS_NEIGHBORS}"]
    gate = fit_known_gate(distances, acceptance, 1.0, 1e-6)
    return Holdout(
        config,
        train,
        calibration,
        novel_ids,
        clip_heads.eval(),
        joint.eval(),
        orders,
        hierarchy_parents(train, orders, device),
        gate["threshold"],
        epoch,
    )


def compare(
    data: Embeddings,
    paths: list[Path],
    weights: list[float],
    confidence_cutoffs: list[float],
    acceptance: float,
    output: Path,
) -> None:
    if output.exists():
        raise FileExistsError(output)
    results = {}
    for path in paths:
        holdout = fit_holdout(path, data, acceptance)
        calibration = holdout.score(data, holdout.calibration)
        rule = calibration.fit_confidence_rule(acceptance)
        baseline = calibration.apply_confidence_rule(rule)
        target = int((calibration.novel & baseline).sum())
        reference = calibration.scores.familiar_reference(~calibration.novel & ~calibration.parent_rejected)
        # Weight zero reproduces the raw class-relative control.
        cal_scores = {
            w: calibration.scores.mix(reference, w) if w else calibration.scores.distance for w in weights
        }
        cutoffs = {
            w: matched_cutoff(scores, calibration.novel, calibration.parent_rejected, target)
            for w, scores in cal_scores.items()
        }

        # Read evaluation labels only after fitting the rules.
        rows = read_csv(holdout.config.paths["evaluation"], REQUIRED)
        validate_partitions(
            {"train": holdout.train, "calibration": holdout.calibration, "evaluation": rows},
            data.rows,
            list(data.index),
            holdout.novel_ids,
        )
        evaluation = holdout.score(data, rows)
        candidates = {}
        for weight, cutoff in cutoffs.items():
            scores = evaluation.scores.mix(reference, weight) if weight else evaluation.scores.distance
            candidates[str(weight)] = {
                "cutoff": cutoff,
                "calibration": calibration.metrics(
                    calibration.parent_rejected | (cal_scores[weight] > cutoff)
                ),
                "evaluation": evaluation.metrics(evaluation.parent_rejected | (scores > cutoff)),
            }
        results[path.stem] = {
            "epoch": holdout.epoch,
            "calibration_novel_target": target,
            "confidence": evaluation.metrics(evaluation.apply_confidence_rule(rule)),
            "weights": candidates,
            "fixed_confidence": {
                str(minimum): evaluation.confidence_diagnostic(minimum) for minimum in confidence_cutoffs
            },
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump({"feature_sha256": data.hashes, "splits": results}, stream, indent=2, allow_nan=False)
        stream.write("\n")


def refit(
    data: Embeddings,
    config: dict[str, Any],
    paths: list[Path],
    v4_results: Path,
    output: Path,
) -> None:
    if output.exists():
        raise FileExistsError(output)
    acceptance = config["gate"]["known_acceptance"]
    holdouts = [fit_holdout(path, data, acceptance) for path in paths]
    calibration = [holdout.score(data, holdout.calibration) for holdout in holdouts]
    scores = NoveltyScores.concatenate([item.scores for item in calibration])
    novel = np.concatenate([item.novel for item in calibration])
    parent_rejected = np.concatenate([item.parent_rejected for item in calibration])
    reference = scores.familiar_reference(~novel & ~parent_rejected)
    target = sum(
        int((item.novel & item.apply_confidence_rule(item.fit_confidence_rule(acceptance))).sum())
        for item in calibration
    )
    combined = scores.mix(reference, CONFIDENCE_WEIGHT)
    cutoff = matched_cutoff(combined, novel, parent_rejected, target)

    # Keep the v4 all-class epoch and optimizer recipe.
    sources = list(json.loads(v4_results.read_text()).values())
    if sorted(s["config_sha256"] for s in sources) != sorted(sha(p) for p in config["sources"].values()):
        raise ValueError("V4 results need the original CLIP proxy splits.")
    if any(s[f"{encoder}_sha256"] != digest for s in sources for encoder, digest in data.hashes.items()):
        raise ValueError("V4 results and v5 refit must use identical frozen features.")
    data_config = load_data_config(config["paths"]["data_config"])
    mappings = {level: read_mapping(getattr(data_config, f"{level}_mapping")) for level in LEVELS}
    novel_ids = {level: config["labels"][f"novel_{level}_index"] for level in LEVELS}
    orders, parents = all_class_orders(data.rows, mappings, novel_ids)
    epochs = round(mean(s["epoch"] for s in sources))
    settings = {**config["training"], "epochs": epochs, "superclass_loss_weight": 0.0}
    heads, history = fit_all_heads(data.combined, data.rows, orders, settings, data.combined.device)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".v5-fit-") as temporary:
        staging = Path(temporary)
        checkpoint = staging / "heads.pt"
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in heads.state_dict().items()},
                "label_order": orders,
                "subclass_parents": parents,
                "novel_ids": novel_ids,
            },
            checkpoint,
        )
        write_json(
            staging / "calibration.json",
            {
                "confidence_weight": CONFIDENCE_WEIGHT,
                "cutoff": cutoff,
                "confidence_reference": reference.confidence.tolist(),
                "distance_reference": reference.distance.tolist(),
                "novel_target": target,
                "novel_detected": int((novel & (parent_rejected | (combined > cutoff))).sum()),
                "novel_rows": int(novel.sum()),
                "calibration_rows": len(novel),
                "config_sha256": [sha(path) for path in paths],
                "calibration_manifest_sha256": [
                    sha(holdout.config.paths["calibration"]) for holdout in holdouts
                ],
            },
        )
        write_json(staging / "history.json", history)
        write_json(
            staging / "metadata.json",
            {
                "feature_sha256": data.hashes,
                "checkpoint_sha256": sha(checkpoint),
                "calibration_sha256": sha(staging / "calibration.json"),
                "v4_results_sha256": sha(v4_results),
                "epochs": epochs,
                "training_images": len(data.rows),
                "training_subclasses": len(orders["subclass"]),
            },
        )
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)


def export(
    data: Embeddings,
    predict_config: dict[str, Any],
    dino_test: Path,
    model: Path,
    parents_csv: Path,
    output: Path,
) -> None:
    if output.exists():
        raise FileExistsError(output)
    device = data.combined.device
    test, rows, caches = paired_features(predict_config["paths"]["features_config"], dino_test, device)
    if any(
        caches[encoder]["identity"][key] != data.caches[encoder]["identity"][key]
        for encoder in caches
        for key in ("model", "revision", "normalize")
    ):
        raise ValueError("Training and test encoder settings differ.")
    if {row["sha256"] for row in data.rows} & {row["sha256"] for row in rows}:
        raise ValueError("Training and test images overlap.")
    metadata = json.loads((model / "metadata.json").read_text())
    checkpoint, calibration_path = model / "heads.pt", model / "calibration.json"
    if (
        metadata["feature_sha256"] != data.hashes
        or metadata["checkpoint_sha256"] != sha(checkpoint)
        or metadata["calibration_sha256"] != sha(calibration_path)
    ):
        raise ValueError("The fitted head, calibration, or training feature hash differs.")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    calibration = json.loads(calibration_path.read_text())
    orders, mapping, novel = state["label_order"], state["subclass_parents"], state["novel_ids"]
    heads = make_heads(data.combined.shape[1], orders, device)
    heads.load_state_dict(state["state_dict"])
    parent_rows = read_csv(parents_csv, set(COLUMNS))
    by_image = {row["image"]: row["superclass_index"] for row in parent_rows}
    names = [row["path"] for row in rows]
    if len(by_image) != len(parent_rows) or set(by_image) != set(names):
        raise ValueError("The superclass CSV must cover each audited test image exactly once.")
    parents = np.asarray([by_image[name] for name in names])
    if not set(parents) <= set(orders["superclass"]) | {novel["superclass"]}:
        raise ValueError("Unknown superclass label in parent CSV.")
    classes = np.asarray(orders["subclass"])
    eligible = np.flatnonzero(parents != novel["superclass"])
    allowed = torch.from_numpy(
        parents[eligible, None] == np.asarray([mapping[label] for label in classes])
    ).to(device)
    children = np.full(len(rows), novel["subclass"], dtype=classes.dtype)
    if len(eligible):
        # Apply only the subclass rule to examples that passed the superclass gate.
        indices = eligible.tolist()
        with torch.inference_mode():
            logits = heads["subclass"](test[indices]).masked_fill(~allowed, -torch.inf)
            probability, winner = logits.softmax(1).max(1)
            predicted = classes[winner.cpu().numpy()]
            distance = class_relative_distance(
                data.combined,
                np.asarray([row["subclass_index"] for row in data.rows]),
                test[indices],
                predicted,
            )
        scores = NoveltyScores((1 - probability).cpu().numpy().astype(np.float64), distance)
        reference = NoveltyScores(
            np.asarray(calibration["confidence_reference"]), np.asarray(calibration["distance_reference"])
        )
        keep = scores.mix(reference, calibration["confidence_weight"]) <= calibration["cutoff"]
        children[eligible[keep]] = predicted[keep]

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".v5-export-") as temporary:
        staging = Path(temporary)
        output_csv = staging / "submission.csv"
        with output_csv.open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            # Keep the test manifest order used by the v4 exporter.
            writer.writerows(zip(names, parents.tolist(), children.tolist(), strict=True))
        write_json(
            staging / "coverage.json",
            {
                "csv_rows": len(names),
                "superclass_predictions": dict(Counter(parents.tolist())),
                "subclass_predictions": dict(Counter(children.tolist())),
                "csv_sha256": sha(output_csv),
                "checkpoint_sha256": sha(checkpoint),
                "calibration_sha256": sha(calibration_path),
                "source_parent_predictions_sha256": sha(parents_csv),
            },
        )
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_CONFIG)
    parser.add_argument("--dino", type=Path, default=DINO_CONFIG)
    commands = parser.add_subparsers(dest="action", required=True)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--heads", type=Path, nargs="+", required=True)
    evaluation.add_argument("--weights", type=float, nargs="+", default=[0, CONFIDENCE_WEIGHT])
    evaluation.add_argument("--confidence-cutoffs", type=float, nargs="+", default=[])
    fitting = commands.add_parser("fit")
    fitting.add_argument("--heads", type=Path, nargs="+", required=True)
    fitting.add_argument("--v4-results", type=Path, required=True)
    exporting = commands.add_parser("export")
    exporting.add_argument("--predict", type=Path, default=PREDICT_CONFIG)
    exporting.add_argument("--dino-test", type=Path, default=DINO_TEST_CONFIG)
    exporting.add_argument("--model", type=Path, required=True)
    exporting.add_argument("--parents", type=Path, required=True)
    for command in (evaluation, fitting, exporting):
        command.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"))
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "evaluate":
        if any(not 0 <= weight < 1 for weight in args.weights):
            parser.error("Use weights in [0, 1). Confidence alone is always reported separately.")
        if any(not 0 < cutoff < 1 for cutoff in args.confidence_cutoffs):
            parser.error("Confidence cutoffs must be between 0 and 1.")
    if args.action in {"evaluate", "fit"} and len({path.stem for path in args.heads}) != len(args.heads):
        parser.error("Each proxy config must have a distinct name.")
    config = load_config(args.train, "train")
    device = select_device(args.device or config["training"]["device"])
    if device.type == "cpu":
        torch.set_num_threads(4)
    data = training_embeddings(config["paths"]["features_config"], args.dino, device)
    if args.action == "evaluate":
        compare(
            data,
            args.heads,
            args.weights,
            args.confidence_cutoffs,
            config["gate"]["known_acceptance"],
            args.output,
        )
    elif args.action == "fit":
        refit(data, config, args.heads, args.v4_results, args.output)
    else:
        export(
            data, load_config(args.predict, "predict"), args.dino_test, args.model, args.parents, args.output
        )
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
