"""Fit the combined subclass head and reuse the submitted superclass decisions."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch
from torch import Tensor

from nndl.augmentation import sha256_file
from nndl.config import load_config as load_data_config
from nndl.features import load_feature_config
from nndl.final_model import all_class_orders, fit_all_heads, load_config
from nndl.leaderboard.fusion import combine, load_embeddings
from nndl.runtime import select_device
from nndl.tables import read_csv, read_mapping
from nndl.training import LEVELS

COLUMNS = ("image", "superclass_index", "subclass_index")


def paired_features(
    clip_config: Path, dino_config: Path, device: torch.device
) -> tuple[Tensor, list[dict], dict]:
    """Join only when both encoders used the same images in the same order."""
    clip, paths, left = load_embeddings(clip_config)
    dino, other, right = load_embeddings(dino_config)
    if paths != other or left["identity"]["manifest_sha256"] != right["identity"]["manifest_sha256"]:
        raise ValueError("CLIP and DINOv2 caches do not align.")
    rows = read_csv(load_feature_config(clip_config).manifest, {"path", "sha256"})
    if paths != [r["path"] for r in rows]:
        raise ValueError("Feature rows must cover the full manifest in order.")
    features = combine(torch.from_numpy(clip).to(device), torch.from_numpy(dino).to(device))
    return features, rows, {"clip": left, "dino": right}


def routed_labels(
    logits: Tensor,
    parents: list[str],
    children: list[str],
    mapping: dict[str, str],
    novel: dict[str, str],
    minimum: float,
) -> list[str]:
    """Restrict each prediction to the family selected by the previous submission."""
    if len(parents) != len(logits) or not 0 < minimum < 1:
        raise ValueError("Invalid parent count or confidence threshold.")
    families = sorted(set(mapping.values()))
    if not set(parents) <= set(families) | {novel["superclass"]}:
        raise ValueError("Unexpected superclass in the source CSV.")
    # Skip rejected rows so softmax never receives an entirely masked vector.
    output = [novel["subclass"]] * len(parents)
    for family in families:
        indices = [i for i, label in enumerate(parents) if label == family]
        if not indices:
            continue
        columns = [i for i, label in enumerate(children) if mapping[label] == family]
        probabilities = logits[indices][:, columns].softmax(1)
        confidence, winner = probabilities.max(1)
        for i, score, choice in zip(indices, confidence.tolist(), winner.tolist(), strict=True):
            if score >= minimum:
                output[i] = children[columns[choice]]
    return output


def export(args: argparse.Namespace) -> None:
    config = load_config(args.train, "train")
    device = select_device(config["training"]["device"])
    train, rows, caches = paired_features(config["paths"]["features_config"], args.dino, device)
    test, images, test_caches = paired_features(args.clip_test, args.dino_test, device)
    for name in caches:
        for key in ("model", "revision"):
            if caches[name]["identity"][key] != test_caches[name]["identity"][key]:
                raise ValueError(f"{name} encoder mismatch")
    if {r["sha256"] for r in rows} & {r["sha256"] for r in images}:
        raise ValueError("Training and test sets overlap.")
    data = load_data_config(config["paths"]["data_config"])
    mappings = {level: read_mapping(getattr(data, f"{level}_mapping")) for level in LEVELS}
    novel = {level: config["labels"][f"novel_{level}_index"] for level in LEVELS}
    orders, mapping = all_class_orders(rows, mappings, novel)
    previous = read_csv(args.parents, set(COLUMNS))
    by_image = {r["image"]: r["superclass_index"] for r in previous}
    if len(by_image) != len(previous) or set(by_image) != {r["path"] for r in images}:
        raise ValueError("Source CSV must cover every test image exactly once.")
    parents = [by_image[r["path"]] for r in images]
    runs = list(json.loads(args.results.read_text()).values())
    expected = sorted(sha256_file(path) for path in config["sources"].values())
    if sorted(r["config_sha256"] for r in runs) != expected:
        raise ValueError("Unexpected calibration splits.")
    for run in runs:
        if any(run[f"{name}_sha256"] != cache["features_sha256"] for name, cache in caches.items()):
            raise ValueError("Calibration and final fit must use identical training features.")
    epochs = round(mean(r["epoch"] for r in runs))
    minimum = 1 - mean(r["combined"]["balanced"]["rule"]["threshold"] for r in runs)
    settings = {**config["training"], "epochs": epochs, "superclass_loss_weight": 0.0}
    model, _ = fit_all_heads(train, rows, orders, settings, device)
    with torch.inference_mode():
        logits = model["subclass"](test)
        labels = routed_labels(logits, parents, orders["subclass"], mapping, novel, minimum)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        writer.writerows(zip((r["path"] for r in images), parents, labels, strict=True))
    print(f"device {device}, epochs {epochs}, minimum confidence {minimum:.8f}")
    print(f"wrote {len(labels)} predictions, {labels.count(novel['subclass'])} novel subclasses")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("train", "dino", "clip-test", "dino-test", "parents", "results", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    export(args)


if __name__ == "__main__":
    main()
