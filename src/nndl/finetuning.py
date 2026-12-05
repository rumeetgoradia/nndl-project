"""Fine-tune CLIP's last vision block, starting from verified frozen heads."""

import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import tempfile
import time
import tomllib

from PIL import Image

from nndl.evaluation import evaluate_predictions
from nndl.features import load_feature_config, verified_rows
from nndl.novelty import calibrated_probabilities, fit_score_calibrator
from nndl.runtime import select_device
from nndl.tables import read_csv
from nndl.training import LEVELS, REQUIRED, prediction_payload, validate_partitions
from nndl.training_config import load_training_config


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_config(path):
    path = path.resolve()
    with path.open("rb") as source:
        config = tomllib.load(source)
    schema = {
        "paths": {"baseline_config", "output_directory"},
        "finetuning": {"epochs", "patience", "batch_size", "encoder_learning_rate", "head_learning_rate", "weight_decay", "target_novel_prior"},
        "outputs": {"frozen_predictions", "frozen_metrics"},
    }
    if set(config) not in (set(schema), set(schema) | {"selection"}) or any(not isinstance(config[k], dict) or set(config[k]) != v for k, v in schema.items()):
        raise ValueError("Configuration must match configs/finetune_clip.toml.")
    selection = config.get("selection", {"criterion": "known_loss"})
    if not isinstance(selection, dict) or set(selection) != {"criterion"} or selection["criterion"] not in {"known_loss", "balanced_accuracy"}:
        raise ValueError("selection.criterion must be known_loss or balanced_accuracy.")
    if any(not isinstance(v, str) or not v.strip() for v in config["paths"].values()):
        raise ValueError("Paths must be nonempty strings.")
    paths = {k: (path.parent / Path(v).expanduser()).resolve() for k, v in config["paths"].items()}
    base = load_training_config(paths["baseline_config"])
    features = load_feature_config(base.paths["features_config"])
    output = paths["output_directory"]
    inputs = [*base.paths.values(), paths["baseline_config"], features.image_root, features.manifest, features.model_cache, features.output_directory]
    if any(output == p or output in p.parents or p in output.parents for p in inputs):
        raise ValueError("Fine-tuning output must be separate from input files/directories.")
    settings = config["finetuning"]
    for k, v in settings.items():
        if k in {"epochs", "patience", "batch_size"}:
            if type(v) is not int or v < 1:
                raise ValueError(f"{k} must be a positive integer.")
        elif type(v) not in (int, float) or not math.isfinite(v) or v < 0 or (k != "weight_decay" and v == 0):
            raise ValueError(f"Invalid {k}.")
    if not 0 < settings["target_novel_prior"] < 1:
        raise ValueError("target_novel_prior must be between 0 and 1.")
    names = {**base.outputs, **config["outputs"]}
    if any(not isinstance(v, str) or not v or Path(v).name != v or v in {".", ".."} for v in names.values()) or len(set(names.values())) != len(names):
        raise ValueError("Output filenames must be simple and distinct.")
    if not features.normalize:
        raise ValueError("This comparison requires normalized CLIP features.")
    settings["selection_criterion"] = selection["criterion"]
    return paths, settings, names, base, features


def configure_last_block(model):
    """Freeze the prefix, projection and norms; unfreeze exactly the final block."""
    model.eval().requires_grad_(False)
    model.vision_model.encoder.layers[-1].requires_grad_(True)


def prefix_tokens(model, pixels):
    """Cache only the frozen computation; no augmentation/dropout is used."""
    vision = model.vision_model
    hidden = vision.pre_layrnorm(vision.embeddings(pixels))
    for layer in vision.encoder.layers[:-1]:
        hidden = layer(hidden, attention_mask=None, causal_attention_mask=None)[0]
    return hidden


def last_block_features(model, tokens):
    import torch.nn.functional as F
    vision = model.vision_model
    hidden = vision.encoder.layers[-1](tokens, attention_mask=None, causal_attention_mask=None)[0]
    return F.normalize(model.visual_projection(vision.post_layernorm(hidden[:, 0, :])), dim=1)


def encode_prefix(rows, features, model, processor, device, batch_size):
    import torch
    stored = []
    started = time.monotonic()
    # no_grad (rather than inference_mode) leaves tensors usable in autograd later.
    with torch.no_grad():
        for offset in range(0, len(rows), batch_size):
            images = []
            for row in rows[offset:offset + batch_size]:
                with Image.open(features.image_root / row["path"]) as image:
                    images.append(image.convert("RGB"))
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            stored.append(prefix_tokens(model, pixels).cpu())
            if offset == 0 or offset // batch_size % 20 == 0:
                done = min(offset + batch_size, len(rows))
                print(f"Frozen prefix {done}/{len(rows)}; elapsed {time.monotonic()-started:.0f}s", flush=True)
    return torch.cat(stored)


def probabilities(model, heads, tokens, device, batch_size):
    import torch
    model.eval()
    heads.eval()
    result = {level: [] for level in LEVELS}
    with torch.no_grad():
        for batch in tokens.split(batch_size):
            features = last_block_features(model, batch.to(device))
            for level in LEVELS:
                result[level].append(heads[level](features).softmax(1))
    return {level: torch.cat(values) for level, values in result.items()}


def cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def balanced_validation_stats(probs, rows, order, novel_id, calibration_settings, target_prior):
    """Equal weight for known-label accuracy and unknown rejection, using validation only."""
    import torch
    flags = torch.tensor([r["target_subclass_index"] == novel_id for r in rows], device=probs.device)
    calibration = fit_score_calibrator(1-probs.max(1).values, flags, **calibration_settings,
        target_novel_prior=target_prior, method="monotone_logistic_max_softmax")
    predicted = calibrated_probabilities(probs, calibration).argmax(1)
    label_map = {label: i for i, label in enumerate(order)}
    targets = torch.tensor([label_map[r["target_subclass_index"]] for r in rows if r["target_subclass_index"] != novel_id], device=probs.device)
    known = (predicted[~flags] == targets).float().mean().item()
    novel = (predicted[flags] == len(order)).float().mean().item()
    return {"known_subclass_accuracy": known, "novel_subclass_detection": novel, "balanced_accuracy": (known+novel)/2}


def selection_key(stats, criterion):
    """Minimize; loss breaks balanced-accuracy ties without consulting evaluation."""
    if criterion == "balanced_accuracy":
        return (-stats["balanced_accuracy"], stats["known_calibration_loss"])
    return (stats["known_calibration_loss"],)


def fit(model, heads, tokens, rows, calibration_tokens, calibration_rows, orders, novel, settings, base_settings, device, calibration_settings=None):
    import torch
    from torch.nn import functional as F
    maps = {level: {label: i for i, label in enumerate(orders[level])} for level in LEVELS}
    targets = {level: torch.tensor([maps[level][r[f"target_{level}_index"]] for r in rows], device=device) for level in LEVELS}
    masks = {level: torch.tensor([r[f"target_{level}_index"] != novel[level] for r in calibration_rows], device=device) for level in LEVELS}
    cal_y = {level: torch.tensor([maps[level][r[f"target_{level}_index"]] for r in calibration_rows if r[f"target_{level}_index"] != novel[level]], device=device) for level in LEVELS}
    if any(not len(v) for v in cal_y.values()):
        raise ValueError("Each level needs known calibration examples.")

    criterion = settings.get("selection_criterion", "known_loss")
    if criterion == "balanced_accuracy" and calibration_settings is None:
        raise ValueError("Balanced selection requires calibration optimizer settings.")

    def validation_stats():
        probs = probabilities(model, heads, calibration_tokens, device, settings["batch_size"])
        loss = sum(base_settings[f"{level}_loss_weight"] * F.nll_loss(probs[level][masks[level]].clamp_min(1e-12).log(), cal_y[level]).item() for level in LEVELS)
        if not math.isfinite(loss):
            raise ValueError("Nonfinite calibration loss.")
        stats = {"known_calibration_loss": loss}
        if criterion == "balanced_accuracy":
            stats.update(balanced_validation_stats(probs["subclass"], calibration_rows, orders["subclass"], novel["subclass"], calibration_settings, settings["target_novel_prior"]))
        return stats

    block = model.vision_model.encoder.layers[-1]
    optimizer = torch.optim.AdamW([
        {"params": block.parameters(), "lr": settings["encoder_learning_rate"]},
        {"params": heads.parameters(), "lr": settings["head_learning_rate"]},
    ], weight_decay=settings["weight_decay"])
    generator = torch.Generator().manual_seed(base_settings["seed"])
    initial = validation_stats()
    best_key, best_epoch, stale = selection_key(initial, criterion), 0, 0
    best_block, best_heads = cpu_state(block), cpu_state(heads)
    history = [{"epoch": 0, **initial}]
    print(f"Frozen starting checkpoint: {initial}; selection={criterion}", flush=True)
    for epoch in range(1, settings["epochs"] + 1):
        start = time.monotonic()
        block.train()
        heads.train()
        total = 0.0
        for indices in torch.randperm(len(tokens), generator=generator).split(settings["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            x = last_block_features(model, tokens[indices].to(device))
            loss = sum(base_settings[f"{level}_loss_weight"] * F.cross_entropy(heads[level](x), targets[level][indices.to(device)]) for level in LEVELS)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss.")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        stats = validation_stats()
        key = selection_key(stats, criterion)
        history.append({"epoch": epoch, "training_loss": total / len(tokens), **stats, "seconds": time.monotonic() - start})
        print(f"Epoch {epoch}: train={total/len(tokens):.4f}; validation={stats}; {time.monotonic()-start:.0f}s", flush=True)
        if key < best_key:
            best_key, best_epoch, stale = key, epoch, 0
            best_block, best_heads = cpu_state(block), cpu_state(heads)
        else:
            stale += 1
        if stale >= settings["patience"]:
            break
    block.load_state_dict(best_block)
    heads.load_state_dict(best_heads)
    return history, best_epoch


def run(config_path):
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    paths, settings, names, base, features = load_config(config_path)
    output = paths["output_directory"]
    if output.exists():
        raise ValueError("Run output directory already exists.")
    source = base.paths["output_directory"]
    metadata = json.loads((source / base.outputs["metadata"]).read_text())
    if metadata["protocol"] != "frozen_linear_heads_subclass_novelty":
        raise ValueError("Expected a frozen-head baseline checkpoint.")
    if sha(paths["baseline_config"]) != metadata["config_sha256"]:
        raise ValueError("Baseline configuration changed since its checkpoint was trained.")
    for key in ["train", "calibration", "evaluation", "features_config"]:
        if sha(base.paths[key]) != metadata["input_sha256"][key]:
            raise ValueError(f"Baseline input changed: {key}")
    identity = metadata["feature_identity"]
    if identity["model"] != features.model_name or identity["revision"] != features.revision or identity["manifest_sha256"] != sha(features.manifest):
        raise ValueError("Baseline encoder/audit identity differs.")
    audit = verified_rows(features)
    audit_paths = [row["path"] for row in audit]
    groups = {key: read_csv(base.paths[key], REQUIRED) for key in ["train", "calibration"]}
    novel = {level: base.labels[f"novel_{level}_index"] for level in LEVELS}
    validate_partitions(groups, audit, audit_paths, novel)
    orders = {level: sorted({r[f"target_{level}_index"] for r in groups["train"]}) for level in LEVELS}
    checkpoint_path = source / base.outputs["checkpoint"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["label_order"] != orders:
        raise ValueError("Baseline checkpoint label order differs.")
    device = select_device(base.training["device"])
    torch.manual_seed(base.training["seed"])
    options = dict(revision=features.revision, cache_dir=str(features.model_cache), local_files_only=True)
    processor = CLIPImageProcessor.from_pretrained(features.model_name, **options)
    model = CLIPVisionModelWithProjection.from_pretrained(features.model_name, use_safetensors=False, weights_only=True, attn_implementation="eager", **options).to(device)
    configure_last_block(model)
    heads = torch.nn.ModuleDict({level: torch.nn.Linear(checkpoint["feature_dimension"], len(orders[level])) for level in LEVELS}).to(device)
    heads.load_state_dict(checkpoint["state_dict"])
    print(f"Device: {device}; trainable encoder parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)
    tokens = {key: encode_prefix(rows, features, model, processor, device, settings["batch_size"]) for key, rows in groups.items()}
    frozen_block = cpu_state(model.vision_model.encoder.layers[-1])
    frozen_heads = cpu_state(heads)

    def calibrate(probs):
        flags = torch.tensor([r["target_subclass_index"] == novel["subclass"] for r in groups["calibration"]], device=device)
        return fit_score_calibrator(1-probs["subclass"].max(1).values, flags, **base.calibration, target_novel_prior=settings["target_novel_prior"], method="monotone_logistic_max_softmax")

    frozen_cal = calibrate(probabilities(model, heads, tokens["calibration"], device, settings["batch_size"]))
    history, best_epoch = fit(model, heads, tokens["train"], groups["train"], tokens["calibration"], groups["calibration"], orders, novel, settings, base.training, device, calibration_settings=base.calibration)
    novelty = calibrate(probabilities(model, heads, tokens["calibration"], device, settings["batch_size"]))
    # Keep evaluation labels unavailable until checkpoint and both calibrators are fixed.
    groups["evaluation"] = read_csv(base.paths["evaluation"], REQUIRED)
    validate_partitions(groups, audit, audit_paths, novel)
    evaluation_tokens = encode_prefix(groups["evaluation"], features, model, processor, device, settings["batch_size"])
    fine_probs = probabilities(model, heads, evaluation_tokens, device, settings["batch_size"])
    fine_state = cpu_state(model)
    fine_heads = cpu_state(heads)
    model.vision_model.encoder.layers[-1].load_state_dict(frozen_block)
    heads.load_state_dict(frozen_heads)
    frozen_probs = probabilities(model, heads, evaluation_tokens, device, settings["batch_size"])
    payloads = {
        "predictions": prediction_payload(groups["evaluation"], orders, fine_probs, novel, novelty),
        "closed_predictions": prediction_payload(groups["evaluation"], orders, fine_probs, novel),
        "frozen_predictions": prediction_payload(groups["evaluation"], orders, frozen_probs, novel, frozen_cal),
    }
    outputs = dict(payloads)
    for prefix in ["", "closed_", "frozen_"]:
        outputs[prefix+"metrics"] = evaluate_predictions(groups["evaluation"], groups["train"], payloads[prefix+"predictions"], **base.labels)
    outputs.update(history=history, calibration={"finetuned": novelty, "frozen": frozen_cal}, metadata={
        "protocol": "clip_final_block_from_frozen_heads", "device": str(device), "best_epoch": best_epoch,
        "settings": settings, "seed": base.training["seed"], "feature_identity": identity,
        "processor": processor.to_dict(), "label_order": orders,
        "baseline_checkpoint_sha256": sha(checkpoint_path), "config_sha256": sha(config_path),
        "baseline_config_sha256": sha(paths["baseline_config"]),
        "input_sha256": {k: sha(v) for k, v in base.paths.items() if k != "output_directory"},
        "code_sha256": {name: sha(Path(__file__).with_name(name)) for name in ["finetuning.py", "training.py", "novelty.py", "evaluation.py", "runtime.py"]},
        "versions": {p: version(p) for p in ["torch", "transformers", "numpy", "Pillow"]},
        "trainable_encoder_names": [k for k, p in model.named_parameters() if p.requires_grad],
        "limitations": ["Exploratory comparison on a previously inspected class split.", "Warm-started from frozen heads; epoch zero can win validation selection.", "Novel prior is an assumption; superclass rejection is disabled.", "Deterministic checkpoint preprocessing; no training augmentation.", "Post-layernorm and visual projection remain frozen; only the final transformer block and heads change."],
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".finetuning-") as temporary:
        staging = Path(temporary)
        for key, value in outputs.items():
            (staging / names[key]).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
        torch.save({"encoder_state_dict": fine_state, "heads_state_dict": fine_heads, "label_order": orders,
                    "model_name": features.model_name, "revision": features.revision, "normalize": True,
                    "novelty_calibration": novelty, "best_epoch": best_epoch}, staging / names["checkpoint"])
        if output.exists():
            raise ValueError("Output appeared during training; refusing to replace it.")
        staging.rename(output)
    print(f"Saved {output}; selected epoch {best_epoch}", flush=True)
    for key in ["frozen_metrics", "metrics"]:
        print(key, json.dumps(outputs[key]), flush=True)
    return outputs["metrics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.config)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
