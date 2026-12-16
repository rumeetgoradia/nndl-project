"""Compare validation-selected rejection policies without retraining encoders/heads."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

from nndl.evaluation import evaluate_predictions
from nndl.features import load_feature_cache, load_feature_config
from nndl.novelty import fit_score_calibrator, novelty_probability
from nndl.prototypes import prototype_scores
from nndl.rejection_config import POLICIES, SOURCES, load_rejection_config
from nndl.runtime import select_device
from nndl.tables import read_csv
from nndl.training import LEVELS, REQUIRED, feature_tensor, predict_probabilities, validate_partitions


def reject_mask(scores, rule):
    import numpy as np

    scores = np.asarray(scores, dtype=np.float64)
    if rule["kind"] == "reject_all":
        return np.ones(len(scores), dtype=bool)
    if rule["kind"] != "threshold":
        raise ValueError("Unknown rejection rule.")
    return scores > rule["threshold"]


def threshold_statistics(scores, is_novel, known_correct, rule):
    import numpy as np

    rejected = reject_mask(scores, rule)
    is_novel, known_correct = np.asarray(is_novel, dtype=bool), np.asarray(known_correct, dtype=bool)
    known_accuracy = float((~rejected[~is_novel] & known_correct[~is_novel]).mean())
    novel_accuracy = float(rejected[is_novel].mean())
    return {
        "known_accuracy": known_accuracy,
        "novel_accuracy": novel_accuracy,
        "balanced_accuracy": (known_accuracy + novel_accuracy) / 2,
        "known_acceptance": float((~rejected[~is_novel]).mean()),
    }


def select_cutoffs(scores, is_novel, known_correct, known_acceptance):
    """Select only on validation data; ties prefer retaining known images."""
    import numpy as np

    scores = np.asarray(scores, dtype=np.float64)
    is_novel, known_correct = np.asarray(is_novel, dtype=bool), np.asarray(known_correct, dtype=bool)
    if (
        scores.ndim != 1
        or len(scores) != len(is_novel)
        or len(scores) != len(known_correct)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Scores, novelty labels, and correctness must be matching finite vectors.")
    if not np.any(is_novel) or np.all(is_novel):
        raise ValueError("Cutoff selection requires known and novel validation examples.")
    if not 0 < known_acceptance < 1:
        raise ValueError("known_acceptance must be between 0 and 1.")
    known_scores = np.sort(scores[~is_novel])
    rank = math.ceil(known_acceptance * len(known_scores)) - 1
    coverage = {
        "kind": "threshold",
        "threshold": float(known_scores[rank]),
        "target_known_acceptance": known_acceptance,
    }
    coverage["validation"] = threshold_statistics(scores, is_novel, known_correct, coverage)
    candidates = [{"kind": "reject_all"}] + [
        {"kind": "threshold", "threshold": float(value)} for value in np.unique(scores)
    ]
    sweep = [{**rule, **threshold_statistics(scores, is_novel, known_correct, rule)} for rule in candidates]
    best = max(
        sweep, key=lambda row: (row["balanced_accuracy"], row["known_accuracy"], row["known_acceptance"])
    )
    balanced = {key: best[key] for key in ["kind", "threshold"] if key in best}
    balanced["validation"] = {
        key: best[key]
        for key in ["known_accuracy", "novel_accuracy", "balanced_accuracy", "known_acceptance"]
    }
    return coverage, balanced, sweep


def policy_payload(rows, source, probabilities, scores, rule, novel_ids, explicit=False):
    import torch

    orders = source["orders"]
    novel = novelty_probability(scores, rule["calibration"]).unsqueeze(1)
    sub = torch.cat([(1 - novel) * probabilities["subclass"], novel], dim=1).cpu().tolist()
    coarse = torch.cat([probabilities["superclass"], torch.zeros_like(novel)], dim=1).cpu().tolist()
    predictions = [
        {"path": row["path"], "superclass_probabilities": coarse[i], "subclass_probabilities": sub[i]}
        for i, row in enumerate(rows)
    ]
    if explicit:
        rejected = reject_mask(scores.detach().cpu().numpy(), rule["cutoff"])
        known_sub = probabilities["subclass"].argmax(1).cpu().tolist()
        known_super = probabilities["superclass"].argmax(1).cpu().tolist()
        for i, prediction in enumerate(predictions):
            prediction["predicted_superclass_index"] = orders["superclass"][known_super[i]]
            prediction["predicted_subclass_index"] = (
                novel_ids["subclass"] if rejected[i] else orders["subclass"][known_sub[i]]
            )
    return {
        **{f"{level}_labels": orders[level] + [novel_ids[level]] for level in LEVELS},
        "predictions": predictions,
    }


def summarize(report, rows, payload, novel_ids, explicit):
    sub = report["subclass"]
    known_predictions = []
    lookup = {row["path"]: row for row in payload["predictions"]}
    for row in rows:
        if row["target_subclass_index"] == novel_ids["subclass"]:
            continue
        prediction = lookup[row["path"]]
        if explicit:
            label = prediction["predicted_subclass_index"]
        else:
            values = prediction["subclass_probabilities"]
            label = payload["subclass_labels"][max(range(len(values)), key=values.__getitem__)]
        known_predictions.append(label != novel_ids["subclass"])
    return {
        "known_accuracy": sub["seen"]["accuracy"],
        "novel_accuracy": sub["novel"]["accuracy"],
        "balanced_accuracy": (sub["seen"]["accuracy"] + sub["novel"]["accuracy"]) / 2,
        "overall_accuracy": sub["overall"]["accuracy"],
        "cross_entropy": sub["overall"]["cross_entropy"],
        "known_acceptance": sum(known_predictions) / len(known_predictions),
        "accuracy_source": "explicit_cutoff" if explicit else "probability_argmax",
    }


def source_outputs(source, features, batch_size):
    if source["kind"] == "heads":
        probabilities = predict_probabilities(source["model"], features, batch_size)
        scores = 1 - probabilities["subclass"].max(1).values
    else:
        similarities = prototype_scores(features, source["model"], batch_size)
        probabilities = {
            level: (similarities[level] / source["temperatures"][level]).softmax(1) for level in LEVELS
        }
        scores = 1 - similarities["subclass"].max(1).values
    return probabilities, scores


def run_rejection(config_path: Path):
    import torch

    config = load_rejection_config(config_path)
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
    validation = read_csv(paths["calibration"], REQUIRED)
    novel_ids = {level: config.labels[f"novel_{level}_index"] for level in LEVELS}
    validate_partitions({"train": train, "calibration": validation}, audit, feature_paths, novel_ids)
    device = select_device(config.inference["device"])
    index = {path: i for i, path in enumerate(feature_paths)}
    validation_x = feature_tensor(validation, matrix, index, device)
    is_novel = torch.tensor(
        [row["target_subclass_index"] == novel_ids["subclass"] for row in validation], device=device
    )
    sources, source_metadata = {}, {}
    for name in SOURCES:
        metadata = json.loads(paths[f"{name}_metadata"].read_text())
        if metadata["feature_sha256"] != feature_metadata["features_sha256"]:
            raise ValueError(f"{name} checkpoint was fitted using different features.")
        for partition in ["train", "calibration"]:
            if (
                metadata["input_sha256"][partition]
                != hashlib.sha256(paths[partition].read_bytes()).hexdigest()
            ):
                raise ValueError(f"{name} checkpoint belongs to different {partition} data.")
        checkpoint = torch.load(paths[f"{name}_checkpoint"], map_location="cpu", weights_only=True)
        orders = checkpoint["label_order"]
        for level in LEVELS:
            if len(set(orders[level])) != len(orders[level]) or set(orders[level]) != {
                row[f"target_{level}_index"] for row in train
            }:
                raise ValueError(f"{name} checkpoint has incompatible class labels.")
        if name == "heads":
            model = torch.nn.ModuleDict(
                {
                    level: torch.nn.Linear(checkpoint["feature_dimension"], len(orders[level]))
                    for level in LEVELS
                }
            ).to(device)
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model = {key: value.to(device) for key, value in checkpoint["prototypes"].items()}
        sources[name] = {
            "kind": name,
            "model": model,
            "orders": orders,
            "original_calibration": checkpoint["novelty_calibration"],
        }
        if name == "prototypes":
            sources[name]["temperatures"] = checkpoint["temperatures"]
        source_metadata[name] = metadata
    print(f"Selected device: {device}; comparing fixed checkpoints on validation data", flush=True)
    policies, sweeps, summary = {}, {}, {"validation": {}, "evaluation": {}}
    for name, source in sources.items():
        probabilities, scores = source_outputs(source, validation_x, config.inference["batch_size"])
        balanced_calibration = fit_score_calibrator(
            scores, is_novel, **config.calibration, method=f"balanced_prior_{name}"
        )
        best_known = [
            source["orders"]["subclass"][i] for i in probabilities["subclass"].argmax(1).cpu().tolist()
        ]
        known_correct = [label == row["target_subclass_index"] for label, row in zip(best_known, validation)]
        coverage, balanced, sweeps[name] = select_cutoffs(
            scores.cpu().numpy(), is_novel.cpu().numpy(), known_correct, config.rejection["known_acceptance"]
        )
        policies[name] = {
            "original_argmax": {"calibration": source["original_calibration"]},
            "balanced_argmax": {"calibration": balanced_calibration},
            "keep_known": {"calibration": balanced_calibration, "cutoff": coverage},
            "balanced_cutoff": {"calibration": balanced_calibration, "cutoff": balanced},
        }
        summary["validation"][name] = {}
        for policy, rule in policies[name].items():
            explicit = "cutoff" in rule
            payload = policy_payload(validation, source, probabilities, scores, rule, novel_ids, explicit)
            report = evaluate_predictions(
                validation,
                train,
                payload,
                **config.labels,
                epsilon=config.rejection["epsilon"],
                use_explicit_decisions=explicit,
            )
            summary["validation"][name][policy] = summarize(report, validation, payload, novel_ids, explicit)
        print(
            f"{name}: validation cutoffs fixed; balanced objective={balanced['validation']['balanced_accuracy']:.4f}",
            flush=True,
        )

    chosen_source, chosen_policy = max(
        ((name, policy) for name in SOURCES for policy in POLICIES),
        key=lambda pair: tuple(
            summary["validation"][pair[0]][pair[1]][key]
            for key in ["balanced_accuracy", "known_accuracy", "known_acceptance"]
        ),
    )
    summary["validation_selected_policy"] = {
        "source": chosen_source,
        "policy": chosen_policy,
        "criterion": "mean of known-class accuracy and novel-class accuracy",
    }
    print(f"Validation-selected policy: {chosen_source}/{chosen_policy}", flush=True)

    # Freeze every policy before reading evaluation targets. Never select a policy from evaluation scores.
    evaluation = read_csv(paths["evaluation"], REQUIRED)
    validate_partitions(
        {"train": train, "calibration": validation, "evaluation": evaluation}, audit, feature_paths, novel_ids
    )
    for name in SOURCES:
        if (
            source_metadata[name]["input_sha256"]["evaluation"]
            != hashlib.sha256(paths["evaluation"].read_bytes()).hexdigest()
        ):
            raise ValueError(f"{name} checkpoint used a different evaluation split.")
    evaluation_x = feature_tensor(evaluation, matrix, index, device)
    outputs = {}
    for name, source in sources.items():
        probabilities, scores = source_outputs(source, evaluation_x, config.inference["batch_size"])
        summary["evaluation"][name] = {}
        for policy, rule in policies[name].items():
            explicit = "cutoff" in rule
            payload = policy_payload(evaluation, source, probabilities, scores, rule, novel_ids, explicit)
            report = evaluate_predictions(
                evaluation,
                train,
                payload,
                **config.labels,
                epsilon=config.rejection["epsilon"],
                use_explicit_decisions=explicit,
            )
            outputs[f"{name}_{policy}_predictions"] = payload
            outputs[f"{name}_{policy}_metrics"] = report
            summary["evaluation"][name][policy] = summarize(report, evaluation, payload, novel_ids, explicit)
    metadata = {
        "protocol": "fixed_checkpoint_rejection_comparison",
        "device": str(device),
        "inference": config.inference,
        "calibration_settings": config.calibration,
        "rejection_settings": config.rejection,
        "labels": config.labels,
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
                "rejection.py",
                "rejection_config.py",
                "novelty.py",
                "evaluation.py",
                "prototypes.py",
                "training.py",
                "runtime.py",
            ]
        },
        "limitations": [
            "Same previously inspected split; exploratory comparison, not fresh final-test evidence.",
            "Explicit cutoff accuracy is separate from probability argmax; cross-entropy measures the unchanged balanced-prior probabilities.",
            "Balanced-prior probabilities assume the configured novel prevalence, not the empirical or hidden-test prevalence.",
            "Superclass rejection remains disabled; underlying classifiers are not retrained.",
        ],
    }
    outputs.update(summary=summary, policies=policies, validation_sweep=sweeps, metadata=metadata)
    names = config.output_names()
    paths["output_directory"].parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths["output_directory"].parent, prefix=".rejection-") as temporary:
        staging = Path(temporary)
        for key, value in outputs.items():
            (staging / names[key]).write_text(
                json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        if paths["output_directory"].exists():
            raise ValueError("Output appeared during execution; refusing to replace it.")
        staging.rename(paths["output_directory"])
    print(f"Run saved to {paths['output_directory']}", flush=True)
    print(json.dumps(summary["evaluation"], indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        run_rejection(args.config)
    except ImportError as error:
        parser.error(f"Install ML dependencies with uv sync --extra ml --locked: {error}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
