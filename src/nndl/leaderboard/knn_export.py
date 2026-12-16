"""Export all-class predictions using a transferred kNN cutoff and routed confidence."""

import argparse
import csv
import json
from pathlib import Path

import torch

from nndl.features import load_feature_config
from nndl.final_model import load_config, make_heads, sha, verified_cache
from nndl.leaderboard.knn import neighbor_scores, rejection_masks
from nndl.runtime import select_device
from nndl.superclass import fit_known_gate, model_outputs
from nndl.tables import read_csv
from nndl.training import REQUIRED, feature_tensor, validate_partitions
from nndl.training_config import load_training_config


def export(args: argparse.Namespace) -> None:
    train = load_config(args.train, "train")
    predict = load_config(args.predict, "predict")
    source = predict["paths"]["model_directory"]
    metadata = json.loads((source / predict["inputs"]["metadata"]).read_text())
    checkpoint = source / predict["inputs"]["checkpoint"]
    if sha(checkpoint) != metadata["checkpoint_sha256"] or sha(args.train) != metadata["config_sha256"]:
        raise ValueError("Final checkpoint or training configuration mismatch.")
    model = torch.load(checkpoint, map_location="cpu", weights_only=True)
    audit, matrix, paths, cache = verified_cache(load_feature_config(train["paths"]["features_config"]))
    if cache["features_sha256"] != metadata["feature_sha256"]:
        raise ValueError("Training features differ from the final fit.")
    device = select_device(predict["inference"]["device"])
    batch = predict["inference"]["batch_size"]
    index = {path: i for i, path in enumerate(paths)}
    novel = model["novel_ids"]
    scores = []
    for record in model["calibration"]["sources"]:
        proxy = load_training_config(train["sources"][record["name"]])
        groups = {}
        for part, key in [
            ("train", "training_manifest_sha256"),
            ("calibration", "calibration_manifest_sha256"),
        ]:
            if sha(proxy.paths[part]) != record[key]:
                raise ValueError(f"Unexpected proxy {part} partition.")
            groups[part] = read_csv(proxy.paths[part], REQUIRED)
        validate_partitions(groups, audit, paths, novel)
        reference = feature_tensor(groups["train"], matrix, index, device)
        calibration = feature_tensor(groups["calibration"], matrix, index, device)
        scores.append(neighbor_scores(reference, calibration, [args.k], batch)[f"k={args.k}"])
    cutoff = fit_known_gate(torch.cat(scores), train["gate"]["known_acceptance"], 1.0, 1e-6)["threshold"]

    rows, test, test_paths, test_cache = verified_cache(
        load_feature_config(predict["paths"]["features_config"])
    )
    for key in ("model", "revision", "normalize", "checkpoint_sha256"):
        if test_cache["identity"].get(key) != model["encoder_identity"].get(key):
            raise ValueError("Incompatible test encoder.")
    if set(model["training_image_hashes"]) & {row["sha256"] for row in rows}:
        raise ValueError("Test and training images overlap.")
    queries = feature_tensor(rows, test, {p: i for i, p in enumerate(test_paths)}, device)
    reference = feature_tensor(audit, matrix, index, device)
    distance = neighbor_scores(reference, queries, [args.k], batch)[f"k={args.k}"]
    orders = model["label_order"]
    heads = make_heads(matrix.shape[1], orders, device)
    heads.load_state_dict(model["state_dict"])
    parents = torch.tensor(
        [orders["superclass"].index(model["subclass_parents"][label]) for label in orders["subclass"]],
        device=device,
    )
    probs, _, fine = model_outputs("heads", heads, queries, parents, batch)
    masks = rejection_masks(distance, cutoff, fine, args.minimum)
    columns = []
    for level, mask in zip(("superclass", "subclass"), masks):
        labels = probs[level].argmax(1).tolist()
        columns.append(
            [novel[level] if reject else orders[level][i] for i, reject in zip(labels, mask.tolist())]
        )
        print(f"{level} novel: {int(mask.sum())}/{len(rows)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "superclass_index", "subclass_index"])
        writer.writerows(zip((r["path"] for r in rows), *columns, strict=True))
    print(f"device {device}, k={args.k}, cutoff {cutoff}, minimum {args.minimum}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--predict", type=Path, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--minimum", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    export(parser.parse_args())


if __name__ == "__main__":
    main()
