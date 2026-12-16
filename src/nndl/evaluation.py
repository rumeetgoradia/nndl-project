"""Evaluate probability predictions matched to split targets by image path."""

import argparse
import hashlib
import json
import math
import tomllib
from pathlib import Path

from nndl.tables import read_csv


def _indexed(rows: list[dict], name: str) -> dict:
    result = {row["path"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate image paths in {name}.")
    return result


def _probabilities(values, labels):
    if not isinstance(values, list) or len(values) != len(labels):
        raise ValueError("Probability vector length does not match its label list.")
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 for value in values
    ):
        raise ValueError("Probabilities must be finite numbers between 0 and 1.")
    if not math.isclose(sum(values), 1, rel_tol=0, abs_tol=1e-6):
        raise ValueError("Probabilities must sum to 1 (absolute tolerance 1e-6).")
    return labels[max(range(len(values)), key=values.__getitem__)]


def _summary(records):
    return {
        "count": len(records),
        "accuracy": sum(row["correct"] for row in records) / len(records) if records else None,
        "cross_entropy": sum(row["loss"] for row in records) / len(records) if records else None,
        "clipped_targets": sum(row["clipped"] for row in records),
    }


def evaluate_predictions(
    targets: list[dict],
    training: list[dict],
    payload: dict,
    novel_superclass_index: str,
    novel_subclass_index: str,
    epsilon: float = 1e-12,
    use_explicit_decisions: bool = False,
) -> dict:
    """Compute fractions and mean cross-entropies in nats; never normalize inputs."""
    if type(use_explicit_decisions) is not bool:
        raise ValueError("use_explicit_decisions must be a boolean.")
    if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("epsilon must be finite and between 0 and 1.")
    if not targets or not training:
        raise ValueError("Targets and training manifest must be nonempty.")
    if any(
        row["superclass_index"] == novel_superclass_index or row["subclass_index"] == novel_subclass_index
        for row in training
    ):
        raise ValueError("Novel labels cannot be present in the training manifest.")
    target_by_path = _indexed(targets, "targets")
    train_by_path = _indexed(training, "training manifest")
    if target_by_path.keys() & train_by_path.keys():
        raise ValueError("Evaluation targets overlap training images.")
    train_hashes = {row["sha256"] for row in training if row.get("sha256")}
    target_hashes = {row["sha256"] for row in targets if row.get("sha256")}
    if train_hashes & target_hashes:
        raise ValueError("Evaluation targets overlap training image hashes.")
    predictions = _indexed(payload["predictions"], "predictions")
    if predictions.keys() != target_by_path.keys():
        raise ValueError("Prediction paths must match target paths exactly.")
    hierarchy = {}
    for row in training:
        subclass, superclass = row["subclass_index"], row["superclass_index"]
        if subclass in hierarchy and hierarchy[subclass] != superclass:
            raise ValueError("A training subclass maps to multiple superclasses.")
        hierarchy[subclass] = superclass
    novel_ids = {"superclass": novel_superclass_index, "subclass": novel_subclass_index}
    labels = {}
    for level, novel in novel_ids.items():
        order = payload[f"{level}_labels"]
        expected = {row[f"{level}_index"] for row in training} | {novel}
        if not isinstance(order, list) or any(not isinstance(value, str) for value in order):
            raise ValueError("Label orders must be lists of string class IDs.")
        if len(set(order)) != len(order) or set(order) != expected:
            raise ValueError(f"{level} labels must contain exactly the training classes plus novel.")
        labels[level] = order
    records = {level: [] for level in novel_ids}
    hierarchy_violations = 0
    for path, target in target_by_path.items():
        super_target = target["target_superclass_index"]
        sub_target = target["target_subclass_index"]
        if super_target == novel_superclass_index and sub_target != novel_subclass_index:
            raise ValueError("Novel superclass targets must also have a novel subclass target.")
        if sub_target != novel_subclass_index and hierarchy.get(sub_target) != super_target:
            raise ValueError("Known subclass targets must match the training hierarchy.")
        case = (
            "novel_superclass"
            if super_target == novel_superclass_index
            else "novel_subclass"
            if sub_target == novel_subclass_index
            else "seen"
        )
        predicted = {}
        for level, novel in novel_ids.items():
            values = predictions[path][f"{level}_probabilities"]
            predicted[level] = _probabilities(values, labels[level])
            if use_explicit_decisions:
                decision = predictions[path][f"predicted_{level}_index"]
                if not isinstance(decision, str) or decision not in labels[level]:
                    raise ValueError(f"Explicit {level} decision must be an allowed string class ID.")
                predicted[level] = decision
            truth = target[f"target_{level}_index"]
            if truth not in labels[level]:
                raise ValueError(f"Target class {truth} is outside the {level} prediction space.")
            probability = values[labels[level].index(truth)]
            records[level].append(
                {
                    "correct": predicted[level] == truth,
                    "loss": -math.log(max(probability, epsilon)),
                    "clipped": probability < epsilon,
                    "novel": truth == novel,
                    "case": case,
                }
            )
        if (
            predicted["subclass"] != novel_subclass_index
            and hierarchy[predicted["subclass"]] != predicted["superclass"]
        ):
            hierarchy_violations += 1
    report = {
        "epsilon": epsilon,
        "label_order": labels,
        **{
            level: {
                "overall": _summary(samples),
                "seen": _summary([row for row in samples if not row["novel"]]),
                "novel": _summary([row for row in samples if row["novel"]]),
            }
            for level, samples in records.items()
        },
        "by_case": {
            case: {
                level: _summary([row for row in samples if row["case"] == case])
                for level, samples in records.items()
            }
            for case in ["seen", "novel_subclass", "novel_superclass"]
        },
        "hierarchy": {"violations": hierarchy_violations, "rate": hierarchy_violations / len(targets)},
    }
    if use_explicit_decisions:
        report["accuracy_source"] = "explicit_decisions"
        report["cross_entropy_source"] = "probabilities"
    return report


def run_evaluation(config_path: Path) -> dict:
    config_path = config_path.resolve()
    with config_path.open("rb") as source:
        config = tomllib.load(source)
    if set(config) != {"paths", "evaluation"} or not all(
        isinstance(value, dict) for value in config.values()
    ):
        raise ValueError("Expected [paths] and [evaluation] tables.")
    if set(config["paths"]) != {"targets", "training", "predictions", "report"}:
        raise ValueError("Expected [paths] with targets, training, predictions, report; and [evaluation].")
    settings = config["evaluation"]
    required = {"novel_superclass_index", "novel_subclass_index", "epsilon"}
    if not required <= settings.keys() or settings.keys() - required - {"use_explicit_decisions"}:
        raise ValueError(
            "[evaluation] requires novel_superclass_index, novel_subclass_index, epsilon; use_explicit_decisions is optional."
        )
    if any(
        not isinstance(settings[key], str) or not settings[key].strip()
        for key in ["novel_superclass_index", "novel_subclass_index"]
    ):
        raise ValueError("Novel label IDs must be nonempty strings.")
    if any(not isinstance(value, str) or not value.strip() for value in config["paths"].values()):
        raise ValueError("Paths must be nonempty strings.")
    paths = {
        key: (config_path.parent / Path(value).expanduser()).resolve()
        for key, value in config["paths"].items()
    }
    if paths["report"] in {config_path, *(value for key, value in paths.items() if key != "report")}:
        raise ValueError("Report path must not overwrite an input file.")
    targets = read_csv(paths["targets"], {"path", "target_superclass_index", "target_subclass_index"})
    training = read_csv(paths["training"], {"path", "superclass_index", "subclass_index"})
    payload = json.loads(paths["predictions"].read_text(encoding="utf-8"))
    report = evaluate_predictions(targets, training, payload, **settings)
    report["input_sha256"] = {
        key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items() if key != "report"
    }
    paths["report"].parent.mkdir(parents=True, exist_ok=True)
    paths["report"].write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run_evaluation(args.config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    for level in ["superclass", "subclass"]:
        print(f"{level}: {report[level]['overall']}")


if __name__ == "__main__":
    main()
