"""Fine-tune the last encoder block, starting from verified frozen heads."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from PIL import Image

from nndl.augmentation import VARIANTS
from nndl.evaluation import evaluate_predictions
from nndl.features import (
    FeatureConfig,
    augmentation_rows,
    load_feature_cache,
    load_feature_config,
    load_resnet18_checkpoint,
    verified_rows,
    verify_image_rows,
)
from nndl.novelty import calibrated_probabilities, fit_score_calibrator
from nndl.runtime import select_device
from nndl.tables import read_csv
from nndl.training import LEVELS, REQUIRED, choose_training_views, prediction_payload, validate_partitions
from nndl.training_config import TrainingConfig, load_training_config, parse_augmentation

if TYPE_CHECKING:
    from torch import Tensor
    from torch import device as Device
    from torch.nn import Module, ModuleDict
    from transformers import CLIPVisionModelWithProjection


@dataclass(frozen=True)
class FinalBlockEncoder:
    model: Module
    block: Module
    preprocess: Callable[[list[Image.Image]], Tensor]
    prefix: Callable[[Tensor], Tensor]
    embed: Callable[[Tensor], Tensor]
    processor_settings: dict[str, object]
    train_block_mode: bool = True


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_config(
    path: Path,
) -> tuple[dict[str, Path], dict[str, Any], dict[str, str], TrainingConfig, FeatureConfig]:
    path = path.resolve()
    with path.open("rb") as source:
        config = tomllib.load(source)
    schema = {
        "paths": {"baseline_config", "output_directory"},
        "finetuning": {
            "epochs",
            "patience",
            "batch_size",
            "encoder_learning_rate",
            "head_learning_rate",
            "weight_decay",
            "target_novel_prior",
        },
        "outputs": {"frozen_predictions", "frozen_metrics"},
    }
    if (
        not set(schema) <= set(config)
        or set(config) - set(schema) - {"selection", "augmentation"}
        or any(not isinstance(config[k], dict) or set(config[k]) != v for k, v in schema.items())
    ):
        raise ValueError("Configuration must match configs/finetune_clip.toml.")
    selection = config.get("selection", {"criterion": "known_loss"})
    if (
        not isinstance(selection, dict)
        or set(selection) != {"criterion"}
        or selection["criterion"] not in {"known_loss", "balanced_accuracy"}
    ):
        raise ValueError("selection.criterion must be known_loss or balanced_accuracy.")
    if any(not isinstance(v, str) or not v.strip() for v in config["paths"].values()):
        raise ValueError("Paths must be nonempty strings.")
    paths = {k: (path.parent / Path(v).expanduser()).resolve() for k, v in config["paths"].items()}
    base = load_training_config(paths["baseline_config"])
    features = load_feature_config(base.paths["features_config"])
    output = paths["output_directory"]
    inputs = [
        *base.paths.values(),
        paths["baseline_config"],
        features.image_root,
        features.manifest,
        features.model_cache,
        features.output_directory,
    ]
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
    if any(
        not isinstance(v, str) or not v or Path(v).name != v or v in {".", ".."} for v in names.values()
    ) or len(set(names.values())) != len(names):
        raise ValueError("Output filenames must be simple and distinct.")
    if not features.normalize:
        raise ValueError("This comparison requires normalized frozen features.")
    settings["selection_criterion"] = selection["criterion"]
    if "augmentation" in config:
        augmentation = parse_augmentation(config["augmentation"], path)
        view_config = load_feature_config(augmentation.features_config)
        if base.augmentation is not None:
            raise ValueError("Fine-tuning augmentation comparisons require original-only baseline heads.")
        if any(
            output == p or output in p.parents or p in output.parents
            for p in [augmentation.features_config, view_config.image_root]
        ):
            raise ValueError("Fine-tuning output must be separate from augmentation inputs.")
        settings["augmentation"] = {
            "features_config": str(augmentation.features_config),
            "index": augmentation.index,
            "probability": augmentation.probability,
        }
    return paths, settings, names, base, features


def configure_last_block(model: CLIPVisionModelWithProjection) -> None:
    """Freeze the prefix, projection and norms; unfreeze exactly the final block."""
    model.eval().requires_grad_(False)
    model.vision_model.encoder.layers[-1].requires_grad_(True)


def prefix_tokens(model: CLIPVisionModelWithProjection, pixels: Tensor) -> Tensor:
    """Cache only the frozen computation; no augmentation/dropout is used."""
    vision = model.vision_model
    hidden = vision.pre_layrnorm(vision.embeddings(pixels))
    for layer in vision.encoder.layers[:-1]:
        hidden = layer(hidden, attention_mask=None, causal_attention_mask=None)[0]
    return hidden


def last_block_features(model: CLIPVisionModelWithProjection, tokens: Tensor) -> Tensor:
    import torch.nn.functional as F

    vision = model.vision_model
    hidden = vision.encoder.layers[-1](tokens, attention_mask=None, causal_attention_mask=None)[0]
    return F.normalize(model.visual_projection(vision.post_layernorm(hidden[:, 0, :])), dim=1)


def load_clip_encoder(features: FeatureConfig, device: Device) -> FinalBlockEncoder:
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    processor = CLIPImageProcessor.from_pretrained(
        features.model_name,
        revision=features.revision,
        cache_dir=str(features.model_cache),
        local_files_only=True,
    )
    model = CLIPVisionModelWithProjection.from_pretrained(
        features.model_name,
        revision=features.revision,
        cache_dir=str(features.model_cache),
        local_files_only=True,
        use_safetensors=False,
        weights_only=True,
        attn_implementation="eager",
    )
    # Transformers wraps .to, but the unquantized model has the usual Module interface.
    cast("Module", model).to(device)
    configure_last_block(model)

    def preprocess(images: list[Image.Image]) -> Tensor:
        return processor(images=images, return_tensors="pt")["pixel_values"]

    return FinalBlockEncoder(
        model,
        model.vision_model.encoder.layers[-1],
        preprocess,
        partial(prefix_tokens, model),
        partial(last_block_features, model),
        processor.to_dict(),
    )


def load_resnet_encoder(features: FeatureConfig, device: Device) -> FinalBlockEncoder:
    import torch
    from torch.nn import Sequential
    from torch.nn import functional as F

    model, processor, preprocessing = load_resnet18_checkpoint(replace(features, local_files_only=True))
    model.to(device).eval().requires_grad_(False)
    last_block = model.layer4[-1].requires_grad_(True)
    # Cache activations up to the last residual block.
    prefix = Sequential(
        model.conv1,
        model.bn1,
        model.relu,
        model.maxpool,
        model.layer1,
        model.layer2,
        model.layer3,
        model.layer4[:-1],
    ).eval()

    def preprocess(images: list[Image.Image]) -> Tensor:
        return torch.stack([processor(image) for image in images])

    def embed(activations: Tensor) -> Tensor:
        pooled = model.avgpool(last_block(activations)).flatten(1)
        return F.normalize(pooled, dim=1)

    # Keep running BatchNorm statistics fixed, including inside the last block.
    return FinalBlockEncoder(
        model, last_block, preprocess, prefix, embed, preprocessing, train_block_mode=False
    )


def encode_prefix(
    rows: list[dict[str, str]],
    features: FeatureConfig,
    encoder: FinalBlockEncoder,
    device: Device,
    batch_size: int,
) -> Tensor:
    import torch

    stored = []
    started = time.monotonic()
    # no_grad (rather than inference_mode) leaves tensors usable in autograd later.
    with torch.no_grad():
        for offset in range(0, len(rows), batch_size):
            images = []
            for row in rows[offset : offset + batch_size]:
                with Image.open(features.image_root / row["path"]) as image:
                    images.append(image.convert("RGB"))
            pixels = encoder.preprocess(images).to(device)
            stored.append(encoder.prefix(pixels).cpu())
            if offset == 0 or offset // batch_size % 20 == 0:
                done = min(offset + batch_size, len(rows))
                print(
                    f"Frozen prefix {done}/{len(rows)}; elapsed {time.monotonic() - started:.0f}s", flush=True
                )
    return torch.cat(stored)


def training_view_rows(
    settings: dict, features: FeatureConfig, training_manifest: Path, train_rows: list[dict[str, str]]
) -> tuple[FeatureConfig, list[dict[str, str]], dict]:
    """Validate saved views against this exact split; never accept held-out sources."""
    view_config = load_feature_config(Path(settings["features_config"]))
    if settings["index"] not in view_config.augmentation_indexes:
        raise ValueError("Augmentation feature configuration does not include this training index.")
    if (view_config.model_name, view_config.revision, view_config.normalize) != (
        features.model_name,
        features.revision,
        features.normalize,
    ):
        raise ValueError("Augmentation settings must use the same encoder and normalization.")
    view_config = replace(view_config, augmentation_indexes=(settings["index"],))
    rows, provenance = augmentation_rows(view_config, sha(features.manifest))
    if provenance["training_manifest_sha256"][settings["index"]] != sha(training_manifest):
        raise ValueError("Augmentation index belongs to a different training split.")
    sources = {row["path"]: row["sha256"] for row in train_rows}
    by_key = {(row["source_path"], row["variant"]): row for row in rows}
    expected = {(source, variant) for source in sources for variant in VARIANTS}
    if (
        set(by_key) != expected
        or len(rows) != len(expected)
        or any(sources.get(row["source_path"]) != row["source_sha256"] for row in rows)
    ):
        raise ValueError("Augmentation views do not match this split's training images.")
    verify_image_rows(rows, view_config.image_root, 0, "augmentation")
    ordered = [by_key[(row["path"], variant)] for row in train_rows for variant in VARIANTS]
    return (
        view_config,
        ordered,
        {
            **provenance,
            "features_config_sha256": sha(Path(settings["features_config"])),
            "probability": settings["probability"],
            "index": settings["index"],
            "variants": list(VARIANTS),
        },
    )


def sample_epoch_tokens(
    originals: Tensor,
    view_rows: list[dict[str, str]],
    probability: float,
    generator: Any,
    encode_views: Callable[[list[dict[str, str]]], Tensor],
) -> Tensor:
    """Use the same view draws as frozen heads; encode only selected transformed images."""
    import torch

    count = len(originals)
    if len(view_rows) != count * len(VARIANTS):
        raise ValueError("Expected one row per training image and augmentation variant.")
    choices = choose_training_views(
        torch.arange(count).reshape(count, 1),
        torch.arange(count, count * (1 + len(VARIANTS))).reshape(count, len(VARIANTS), 1),
        probability,
        generator,
    ).flatten()
    positions = (choices >= count).nonzero().flatten()
    result = originals.clone()
    if len(positions):
        selected = [view_rows[i - count] for i in choices[positions].tolist()]
        result[positions] = encode_views(selected)
    return result


def probabilities(
    model: FinalBlockEncoder | CLIPVisionModelWithProjection,
    heads: ModuleDict,
    tokens: Tensor,
    device: Device,
    batch_size: int,
) -> dict[str, Tensor]:
    import torch

    if isinstance(model, FinalBlockEncoder):
        model.model.eval()
        embed = model.embed
    else:
        model.eval()
        embed = partial(last_block_features, model)
    heads.eval()
    result: dict[str, list[Tensor]] = {level: [] for level in LEVELS}
    with torch.no_grad():
        for batch in tokens.split(batch_size):
            features = embed(batch.to(device))
            for level in LEVELS:
                result[level].append(heads[level](features).softmax(1))
    return {level: torch.cat(values) for level, values in result.items()}


def cpu_state(module: Module) -> dict[str, Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def balanced_validation_stats(
    probs: Tensor,
    rows: list[dict[str, str]],
    order: list[str],
    novel_id: str,
    calibration_settings: dict[str, Any],
    target_prior: float,
) -> dict[str, float]:
    """Equal weight for known-label accuracy and unknown rejection, using validation only."""
    import torch

    flags = torch.tensor([r["target_subclass_index"] == novel_id for r in rows], device=probs.device)
    calibration = fit_score_calibrator(
        1 - probs.max(1).values,
        flags,
        **calibration_settings,
        target_novel_prior=target_prior,
        method="monotone_logistic_max_softmax",
    )
    predicted = calibrated_probabilities(probs, calibration).argmax(1)
    label_map = {label: i for i, label in enumerate(order)}
    targets = torch.tensor(
        [label_map[r["target_subclass_index"]] for r in rows if r["target_subclass_index"] != novel_id],
        device=probs.device,
    )
    known = (predicted[~flags] == targets).float().mean().item()
    novel = (predicted[flags] == len(order)).float().mean().item()
    return {
        "known_subclass_accuracy": known,
        "novel_subclass_detection": novel,
        "balanced_accuracy": (known + novel) / 2,
    }


def selection_key(stats: dict[str, float], criterion: str) -> tuple[float, ...]:
    """Minimize; loss breaks balanced-accuracy ties without consulting evaluation."""
    if criterion == "balanced_accuracy":
        return (-stats["balanced_accuracy"], stats["known_calibration_loss"])
    return (stats["known_calibration_loss"],)


def fit(
    model: FinalBlockEncoder | CLIPVisionModelWithProjection,
    heads: ModuleDict,
    tokens: Tensor,
    rows: list[dict[str, str]],
    calibration_tokens: Tensor,
    calibration_rows: list[dict[str, str]],
    orders: dict[str, list[str]],
    novel: dict[str, str],
    settings: dict[str, Any],
    base_settings: dict[str, Any],
    device: Device,
    calibration_settings: dict[str, Any] | None = None,
    training_tokens_for_epoch: Callable[[], Tensor] | None = None,
) -> tuple[list[dict[str, float]], int]:
    import torch
    from torch.nn import functional as F

    maps = {level: {label: i for i, label in enumerate(orders[level])} for level in LEVELS}
    targets = {
        level: torch.tensor([maps[level][r[f"target_{level}_index"]] for r in rows], device=device)
        for level in LEVELS
    }
    masks = {
        level: torch.tensor(
            [r[f"target_{level}_index"] != novel[level] for r in calibration_rows], device=device
        )
        for level in LEVELS
    }
    cal_y = {
        level: torch.tensor(
            [
                maps[level][r[f"target_{level}_index"]]
                for r in calibration_rows
                if r[f"target_{level}_index"] != novel[level]
            ],
            device=device,
        )
        for level in LEVELS
    }
    if any(not len(v) for v in cal_y.values()):
        raise ValueError("Each level needs known calibration examples.")

    criterion = settings.get("selection_criterion", "known_loss")
    if criterion == "balanced_accuracy" and calibration_settings is None:
        raise ValueError("Balanced selection requires calibration optimizer settings.")

    def validation_stats() -> dict[str, float]:
        probs = probabilities(model, heads, calibration_tokens, device, settings["batch_size"])
        loss = sum(
            base_settings[f"{level}_loss_weight"]
            * F.nll_loss(probs[level][masks[level]].clamp_min(1e-12).log(), cal_y[level]).item()
            for level in LEVELS
        )
        if not math.isfinite(loss):
            raise ValueError("Nonfinite calibration loss.")
        stats: dict[str, float] = {"known_calibration_loss": float(loss)}
        if criterion == "balanced_accuracy" and calibration_settings is not None:
            stats.update(
                balanced_validation_stats(
                    probs["subclass"],
                    calibration_rows,
                    orders["subclass"],
                    novel["subclass"],
                    calibration_settings,
                    settings["target_novel_prior"],
                )
            )
        return stats

    if isinstance(model, FinalBlockEncoder):
        block, embed, train_block_mode = model.block, model.embed, model.train_block_mode
    else:
        block = model.vision_model.encoder.layers[-1]
        embed = partial(last_block_features, model)
        train_block_mode = True
    optimizer = torch.optim.AdamW(
        [
            {"params": block.parameters(), "lr": settings["encoder_learning_rate"]},
            {"params": heads.parameters(), "lr": settings["head_learning_rate"]},
        ],
        weight_decay=settings["weight_decay"],
    )
    generator = torch.Generator().manual_seed(base_settings["seed"])
    initial = validation_stats()
    best_key, best_epoch, stale = selection_key(initial, criterion), 0, 0
    best_block, best_heads = cpu_state(block), cpu_state(heads)
    history: list[dict[str, float]] = [{"epoch": 0, **initial}]
    print(f"Frozen starting checkpoint: {initial}; selection={criterion}", flush=True)
    for epoch in range(1, settings["epochs"] + 1):
        start = time.monotonic()
        epoch_tokens = tokens if training_tokens_for_epoch is None else training_tokens_for_epoch()
        if epoch_tokens.shape != tokens.shape:
            raise ValueError("Augmented prefix tokens must preserve training shape and label alignment.")
        block.train(train_block_mode)
        heads.train()
        total = 0.0
        for indices in torch.randperm(len(tokens), generator=generator).split(settings["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            x = embed(epoch_tokens[indices].to(device))
            batch_targets = {level: targets[level][indices.to(device)] for level in LEVELS}
            loss = (
                F.cross_entropy(heads["superclass"](x), batch_targets["superclass"])
                * base_settings["superclass_loss_weight"]
                + F.cross_entropy(heads["subclass"](x), batch_targets["subclass"])
                * base_settings["subclass_loss_weight"]
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss.")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        stats = validation_stats()
        key = selection_key(stats, criterion)
        history.append(
            {
                "epoch": epoch,
                "training_loss": total / len(tokens),
                **stats,
                "seconds": time.monotonic() - start,
            }
        )
        print(
            f"Epoch {epoch}: train={total / len(tokens):.4f}; validation={stats}; {time.monotonic() - start:.0f}s",
            flush=True,
        )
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


def verify_resnet_baseline(
    features: FeatureConfig,
    feature_sha256: str,
    encoder: FinalBlockEncoder,
    rows: list[dict[str, str]],
    activations: Tensor,
    device: Device,
    batch_size: int,
) -> float:
    import torch

    matrix, paths, metadata = load_feature_cache(
        features.output_directory, features.features_name, features.metadata_name
    )
    if metadata["features_sha256"] != feature_sha256:
        raise ValueError("Feature cache differs from the one used to train the baseline heads.")
    by_path = {path: i for i, path in enumerate(paths)}
    max_error = 0.0
    # Check that splitting the network at the last block preserves epoch-zero features.
    with torch.no_grad():
        for offset, batch in enumerate(activations.split(batch_size)):
            start = offset * batch_size
            expected = torch.from_numpy(
                matrix[[by_path[row["path"]] for row in rows[start : start + len(batch)]]]
            )
            actual = encoder.embed(batch.to(device)).cpu()
            if not torch.allclose(actual, expected, atol=5e-5, rtol=1e-4):
                raise ValueError("Epoch-zero ResNet-18 features differ from the frozen feature cache.")
            max_error = max(max_error, (actual - expected).abs().max().item())
    return max_error


def run(config_path: Path) -> dict[str, Any]:
    import torch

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
    if (
        identity["model"] != features.model_name
        or identity["revision"] != features.revision
        or identity["manifest_sha256"] != sha(features.manifest)
    ):
        raise ValueError("Baseline encoder/audit identity differs.")
    is_resnet = features.model_name == "resnet18"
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
    encoder = load_resnet_encoder(features, device) if is_resnet else load_clip_encoder(features, device)
    heads = torch.nn.ModuleDict(
        {level: torch.nn.Linear(checkpoint["feature_dimension"], len(orders[level])) for level in LEVELS}
    ).to(device)
    heads.load_state_dict(checkpoint["state_dict"])
    print(
        f"Device: {device}; trainable encoder parameters: {sum(p.numel() for p in encoder.block.parameters()):,}",
        flush=True,
    )
    tokens = {
        key: encode_prefix(rows, features, encoder, device, settings["batch_size"])
        for key, rows in groups.items()
    }
    training_tokens_for_epoch = None
    augmentation_metadata = None
    if "augmentation" in settings:
        view_config, view_rows, augmentation_metadata = training_view_rows(
            settings["augmentation"], features, base.paths["train"], groups["train"]
        )
        view_generator = torch.Generator(device="cpu").manual_seed(base.training["seed"] + 1)
        augmentation_metadata.update(
            sampling_seed=base.training["seed"] + 1, mode="selected_saved_views_reencoded_each_epoch"
        )
        training_tokens_for_epoch = partial(
            sample_epoch_tokens,
            tokens["train"],
            view_rows,
            settings["augmentation"]["probability"],
            view_generator,
            partial(
                encode_prefix,
                features=view_config,
                encoder=encoder,
                device=device,
                batch_size=settings["batch_size"],
            ),
        )
    baseline_error: float | None = None
    if is_resnet:
        baseline_error = verify_resnet_baseline(
            features,
            metadata["feature_sha256"],
            encoder,
            groups["calibration"],
            tokens["calibration"],
            device,
            settings["batch_size"],
        )
        print(
            f"Epoch-zero calibration features match the cache (max absolute difference {baseline_error:.2e})",
            flush=True,
        )
    frozen_block = cpu_state(encoder.block)
    frozen_heads = cpu_state(heads)

    def calibrate(probs: dict[str, Tensor]) -> dict[str, Any]:
        flags = torch.tensor(
            [r["target_subclass_index"] == novel["subclass"] for r in groups["calibration"]], device=device
        )
        return fit_score_calibrator(
            1 - probs["subclass"].max(1).values,
            flags,
            **base.calibration,
            target_novel_prior=settings["target_novel_prior"],
            method="monotone_logistic_max_softmax",
        )

    frozen_cal = calibrate(
        probabilities(encoder, heads, tokens["calibration"], device, settings["batch_size"])
    )
    history, best_epoch = fit(
        encoder,
        heads,
        tokens["train"],
        groups["train"],
        tokens["calibration"],
        groups["calibration"],
        orders,
        novel,
        settings,
        base.training,
        device,
        calibration_settings=base.calibration,
        training_tokens_for_epoch=training_tokens_for_epoch,
    )
    novelty = calibrate(probabilities(encoder, heads, tokens["calibration"], device, settings["batch_size"]))
    # Keep evaluation labels unavailable until checkpoint and both calibrators are fixed.
    groups["evaluation"] = read_csv(base.paths["evaluation"], REQUIRED)
    validate_partitions(groups, audit, audit_paths, novel)
    evaluation_tokens = encode_prefix(groups["evaluation"], features, encoder, device, settings["batch_size"])
    fine_probs = probabilities(encoder, heads, evaluation_tokens, device, settings["batch_size"])
    fine_state = cpu_state(encoder.model)
    fine_heads = cpu_state(heads)
    encoder.block.load_state_dict(frozen_block)
    heads.load_state_dict(frozen_heads)
    frozen_probs = probabilities(encoder, heads, evaluation_tokens, device, settings["batch_size"])
    payloads = {
        "predictions": prediction_payload(groups["evaluation"], orders, fine_probs, novel, novelty),
        "closed_predictions": prediction_payload(groups["evaluation"], orders, fine_probs, novel),
        "frozen_predictions": prediction_payload(
            groups["evaluation"], orders, frozen_probs, novel, frozen_cal
        ),
    }
    outputs: dict[str, Any] = dict(payloads)
    for prefix in ["", "closed_", "frozen_"]:
        outputs[prefix + "metrics"] = evaluate_predictions(
            groups["evaluation"],
            groups["train"],
            payloads[prefix + "predictions"],
            novel_superclass_index=novel["superclass"],
            novel_subclass_index=novel["subclass"],
        )
    source_package = "torchvision" if is_resnet else "transformers"
    block_note = (
        "Only the final residual block and heads change. BatchNorm running statistics stay fixed."
        if is_resnet
        else "Post-layernorm and visual projection remain frozen; only the final transformer block and heads change."
    )
    outputs.update(
        history=history,
        calibration={"finetuned": novelty, "frozen": frozen_cal},
        metadata={
            "protocol": f"{features.model_name if is_resnet else 'clip'}_final_block_from_frozen_heads",
            "device": str(device),
            "best_epoch": best_epoch,
            "settings": settings,
            "seed": base.training["seed"],
            "feature_identity": identity,
            "processor": encoder.processor_settings,
            "label_order": orders,
            "baseline_checkpoint_sha256": sha(checkpoint_path),
            "config_sha256": sha(config_path),
            "baseline_config_sha256": sha(paths["baseline_config"]),
            "input_sha256": {k: sha(v) for k, v in base.paths.items() if k != "output_directory"},
            "code_sha256": {
                name: sha(Path(__file__).with_name(name))
                for name in [
                    "finetuning.py",
                    "features.py",
                    "training.py",
                    "training_config.py",
                    "augmentation.py",
                    "novelty.py",
                    "evaluation.py",
                    "runtime.py",
                ]
            },
            "versions": {p: version(p) for p in ["torch", source_package, "numpy", "Pillow"]},
            "trainable_encoder_names": [k for k, p in encoder.model.named_parameters() if p.requires_grad],
            "limitations": [
                "Exploratory comparison on a previously inspected class split.",
                "Warm-started from frozen heads; epoch zero can win validation selection.",
                "Novel prior is an assumption; superclass rejection is disabled.",
                "Training-only saved augmentation views; calibration and evaluation use original images."
                if augmentation_metadata
                else "Deterministic checkpoint preprocessing; no training augmentation.",
                block_note,
            ],
        },
    )
    if augmentation_metadata is not None:
        outputs["metadata"]["augmentation"] = augmentation_metadata
    if baseline_error is not None:
        outputs["metadata"]["epoch_zero_feature_max_abs_error"] = baseline_error
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".finetuning-") as temporary:
        staging = Path(temporary)
        for key, value in outputs.items():
            (staging / names[key]).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        torch.save(
            {
                "encoder_state_dict": fine_state,
                "heads_state_dict": fine_heads,
                "label_order": orders,
                "model_name": features.model_name,
                "revision": features.revision,
                "normalize": True,
                "novelty_calibration": novelty,
                "best_epoch": best_epoch,
            },
            staging / names["checkpoint"],
        )
        if output.exists():
            raise ValueError("Output appeared during training; refusing to replace it.")
        staging.rename(output)
    print(f"Saved {output}; selected epoch {best_epoch}", flush=True)
    for key in ["frozen_metrics", "metrics"]:
        print(key, json.dumps(outputs[key]), flush=True)
    return outputs["metrics"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.config)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
