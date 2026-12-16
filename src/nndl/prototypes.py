"""Nearest superclass and within-superclass prototypes, using frozen image features."""

import argparse
import hashlib
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

from nndl.evaluation import evaluate_predictions
from nndl.features import load_feature_cache, load_feature_config
from nndl.novelty import fit_score_calibrator, novelty_probability
from nndl.prototype_config import load_prototype_config
from nndl.runtime import select_device
from nndl.tables import read_csv
from nndl.training import LEVELS, REQUIRED, feature_tensor, validate_partitions


def unit_features(features):
    import torch

    if features.ndim != 2 or not len(features) or not torch.isfinite(features).all():
        raise ValueError("Features must be a nonempty finite matrix.")
    norms = features.norm(dim=1, keepdim=True)
    if torch.any(norms <= 0):
        raise ValueError("Cosine similarity requires nonzero feature vectors.")
    return features / norms


def build_prototypes(features, rows):
    """Average training image vectors per class, then normalize each class mean."""
    import torch

    if len(features) != len(rows):
        raise ValueError("Training features and rows must align.")
    features = unit_features(features)
    orders = {level: sorted({row[f"{level}_index"] for row in rows}) for level in LEVELS}
    prototypes = {}
    counts = {}
    for level in LEVELS:
        means, counts[level] = [], []
        for label in orders[level]:
            indices = [i for i, row in enumerate(rows) if row[f"{level}_index"] == label]
            means.append(features[indices].mean(dim=0))
            counts[level].append(len(indices))
        prototypes[level] = unit_features(torch.stack(means))
    parents = {}
    for row in rows:
        child, parent = row["subclass_index"], row["superclass_index"]
        if child in parents and parents[child] != parent:
            raise ValueError("A subclass maps to multiple superclasses.")
        parents[child] = parent
    prototypes["parents"] = torch.tensor(
        [orders["superclass"].index(parents[label]) for label in orders["subclass"]], device=features.device
    )
    return prototypes, orders, counts


def prototype_scores(features, prototypes, batch_size):
    """Choose a superclass, then restrict subclass similarity to its children."""
    import torch

    outputs = {level: [] for level in LEVELS}
    with torch.no_grad():
        for offset in range(0, len(features), batch_size):
            batch = unit_features(features[offset : offset + batch_size])
            coarse = batch @ prototypes["superclass"].T
            fine = batch @ prototypes["subclass"].T
            allowed = prototypes["parents"].unsqueeze(0) == coarse.argmax(dim=1, keepdim=True)
            outputs["superclass"].append(coarse)
            outputs["subclass"].append(fine.masked_fill(~allowed, float("-inf")))
    return {level: torch.cat(values) for level, values in outputs.items()}


def select_temperatures(scores, rows, orders, candidates, novel_ids, epsilon):
    """Select probability temperatures by known-label validation cross-entropy."""
    import torch

    selected, trials = {}, {}
    for level in LEVELS:
        positions = [i for i, row in enumerate(rows) if row[f"target_{level}_index"] != novel_ids[level]]
        if not positions:
            raise ValueError(f"No known {level} validation images for temperature selection.")
        known_scores = scores[level][positions]
        targets = torch.tensor(
            [orders[level].index(rows[i][f"target_{level}_index"]) for i in positions],
            device=known_scores.device,
        )
        trials[level] = []
        for temperature in candidates:
            probabilities = (known_scores / temperature).softmax(dim=1)
            truth_probabilities = probabilities.gather(1, targets.unsqueeze(1)).squeeze(1)
            loss = -truth_probabilities.clamp_min(epsilon).log().mean().item()
            trials[level].append({"temperature": temperature, "known_cross_entropy": loss})
        selected[level] = min(trials[level], key=lambda row: row["known_cross_entropy"])["temperature"]
    return selected, trials


def prototype_payload(rows, orders, scores, temperatures, novel_ids, calibration=None):
    import torch

    probabilities = {level: (scores[level] / temperatures[level]).softmax(dim=1) for level in LEVELS}
    distance = 1 - scores["subclass"].max(dim=1).values
    for level in LEVELS:
        values = probabilities[level]
        novel = (
            novelty_probability(distance, calibration).unsqueeze(1)
            if level == "subclass" and calibration is not None
            else torch.zeros((len(values), 1), device=values.device)
        )
        probabilities[level] = torch.cat([(1 - novel) * values, novel], dim=1).cpu().tolist()
    similarities = (1 - distance).cpu().tolist()
    return {
        **{f"{level}_labels": orders[level] + [novel_ids[level]] for level in LEVELS},
        "predictions": [
            {
                "path": row["path"],
                "nearest_subclass_similarity": similarities[i],
                **{f"{level}_probabilities": probabilities[level][i] for level in LEVELS},
            }
            for i, row in enumerate(rows)
        ],
    }


def run_prototypes(config_path: Path):
    import torch

    config = load_prototype_config(config_path)
    paths = config.paths
    if paths["output_directory"].exists():
        raise ValueError("Run output directory already exists; choose a new directory.")
    features_config = load_feature_config(paths["features_config"])
    matrix, feature_paths, feature_metadata = load_feature_cache(
        features_config.output_directory, features_config.features_name, features_config.metadata_name
    )
    if (
        hashlib.sha256(features_config.manifest.read_bytes()).hexdigest()
        != feature_metadata["identity"]["manifest_sha256"]
    ):
        raise ValueError("Feature cache belongs to a different audit manifest.")
    audit = read_csv(features_config.manifest, {"path", "sha256", "superclass_index", "subclass_index"})
    train = read_csv(paths["train"], REQUIRED)
    calibration_rows = read_csv(paths["calibration"], REQUIRED)
    novel_ids = {level: config.labels[f"novel_{level}_index"] for level in LEVELS}
    validate_partitions({"train": train, "calibration": calibration_rows}, audit, feature_paths, novel_ids)
    device = select_device(config.inference["device"])
    index = {path: i for i, path in enumerate(feature_paths)}
    train_x = feature_tensor(train, matrix, index, device)
    prototypes, orders, counts = build_prototypes(train_x, train)
    print(
        f"Selected device: {device}; built {len(orders['superclass'])} superclass and {len(orders['subclass'])} subclass prototypes",
        flush=True,
    )
    calibration_x = feature_tensor(calibration_rows, matrix, index, device)
    scores = prototype_scores(calibration_x, prototypes, config.inference["batch_size"])
    temperatures, trials = select_temperatures(
        scores,
        calibration_rows,
        orders,
        config.temperature["candidates"],
        novel_ids,
        config.temperature["epsilon"],
    )
    distance = 1 - scores["subclass"].max(dim=1).values
    is_novel = torch.tensor(
        [row["target_subclass_index"] == novel_ids["subclass"] for row in calibration_rows], device=device
    )
    novelty = fit_score_calibrator(
        distance, is_novel, **config.calibration, method="monotone_logistic_prototype_cosine_distance"
    )
    print(
        f"Validation-selected temperatures: {temperatures}; novelty calibration BCE={novelty['binary_cross_entropy']:.4f}",
        flush=True,
    )

    # Evaluation labels are read only after prototypes and calibration are fixed.
    evaluation = read_csv(paths["evaluation"], REQUIRED)
    validate_partitions(
        {"train": train, "calibration": calibration_rows, "evaluation": evaluation},
        audit,
        feature_paths,
        novel_ids,
    )
    evaluation_x = feature_tensor(evaluation, matrix, index, device)
    scores = prototype_scores(evaluation_x, prototypes, config.inference["batch_size"])
    closed = prototype_payload(evaluation, orders, scores, temperatures, novel_ids)
    predictions = prototype_payload(evaluation, orders, scores, temperatures, novel_ids, novelty)
    reports = {
        name: evaluate_predictions(
            evaluation, train, payload, **config.labels, epsilon=config.temperature["epsilon"]
        )
        for name, payload in [("closed_metrics", closed), ("metrics", predictions)]
    }
    metadata = {
        "protocol": "hierarchical_mean_prototypes_subclass_novelty",
        "device": str(device),
        "inference": config.inference,
        "temperature_settings": config.temperature,
        "temperatures": temperatures,
        "calibration_settings": config.calibration,
        "labels": config.labels,
        "label_order": orders,
        "prototype_image_counts": counts,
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
            for name in [
                "prototypes.py",
                "prototype_config.py",
                "novelty.py",
                "training.py",
                "runtime.py",
                "evaluation.py",
            ]
        },
        "versions": {package: version(package) for package in ["torch", "numpy"]},
        "partition_counts": {
            "train": len(train),
            "calibration": len(calibration_rows),
            "evaluation": len(evaluation),
        },
        "limitations": [
            "Single split; no uncertainty estimate.",
            "Superclass novel probability is zero in this subclass-only experiment.",
            "Hard superclass routing can exclude the correct subclass.",
            "Novel probabilities reflect validation prevalence.",
            "Mean prototypes implement the proposal's baseline, not a reproduction of learned prototype architectures.",
        ],
    }
    outputs = {
        "temperature_search": trials,
        "calibration": novelty,
        "predictions": predictions,
        "closed_predictions": closed,
        "metadata": metadata,
        **reports,
    }
    paths["output_directory"].parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=paths["output_directory"].parent, prefix=".prototypes-"
    ) as temporary:
        staging = Path(temporary)
        for key, value in outputs.items():
            (staging / config.outputs[key]).write_text(
                json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        torch.save(
            {
                "prototypes": {key: value.cpu() for key, value in prototypes.items()},
                "label_order": orders,
                "temperatures": temperatures,
                "novelty_calibration": novelty,
                "feature_dimension": matrix.shape[1],
            },
            staging / config.outputs["checkpoint"],
        )
        if paths["output_directory"].exists():
            raise ValueError("Output appeared during execution; refusing to replace it.")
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
        run_prototypes(args.config)
    except ImportError as error:
        parser.error(f"Install ML dependencies with uv sync --extra ml --locked: {error}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
