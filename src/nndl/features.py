"""Cache frozen image features with audited paths and reproducible provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from PIL import Image

from nndl.augmentation import INDEX_FIELDS, VARIANTS, sha256_file, view_path
from nndl.runtime import select_device
from nndl.tables import read_csv

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
    from torch import Tensor
    from torch import device as Device
    from torch.fx import GraphModule
    from torch.nn import Module
    from torchvision.models.resnet import ResNet
    from torchvision.transforms._presets import ImageClassification
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection


RESNET18_WEIGHTS: str = "IMAGENET1K_V1"
RESNET18_SHA256: str = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


@dataclass(frozen=True)
class FeatureConfig:
    manifest: Path
    image_root: Path
    output_directory: Path
    model_cache: Path
    model_name: str
    revision: str
    device: str
    batch_size: int
    normalize: bool
    local_files_only: bool
    features_name: str
    metadata_name: str
    augmentation_indexes: tuple[str, ...] = ()

    def validate(self) -> None:
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("Model name must be a nonempty string.")
        if self.model_name == "resnet18":
            if self.revision != RESNET18_WEIGHTS:
                raise ValueError(f"ResNet-18 revision must be {RESNET18_WEIGHTS}.")
        elif not isinstance(self.revision, str) or not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("Pin the model revision to an immutable 40-character commit SHA.")
        if self.device not in {"auto", "cuda", "mps", "cpu"}:
            raise ValueError("device must be auto, cuda, mps, or cpu.")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if type(self.normalize) is not bool or type(self.local_files_only) is not bool:
            raise ValueError("normalize and local_files_only must be booleans.")
        names = [self.features_name, self.metadata_name]
        if any(
            not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}
            for name in names
        ):
            raise ValueError("Output names must be simple filenames.")
        if self.features_name == self.metadata_name or not self.features_name.endswith(".npz"):
            raise ValueError("Feature output must end in .npz and differ from metadata output.")
        if any(
            not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]*", name)
            for name in self.augmentation_indexes
        ) or len(set(self.augmentation_indexes)) != len(self.augmentation_indexes):
            raise ValueError("Augmentation index names must be simple and distinct.")
        root, output = self.image_root.resolve(), self.output_directory.resolve()
        if output == root or root in output.parents:
            raise ValueError("Feature outputs must be outside the raw image directory.")
        if output == self.manifest.resolve() or output in self.manifest.resolve().parents:
            raise ValueError("Feature output directory must not contain the input manifest.")


def load_feature_config(path: Path) -> FeatureConfig:
    path = path.resolve()
    with path.open("rb") as source:
        document = tomllib.load(source)
    expected = {
        "paths": {"manifest", "image_root", "output_directory", "model_cache"},
        "model": {"name", "revision"},
        "inference": {"device", "batch_size", "normalize", "local_files_only"},
        "outputs": {"features", "metadata"},
    }
    if set(document) not in (set(expected), set(expected) | {"augmentation"}) or any(
        not isinstance(document[key], dict) or set(document[key]) != keys for key, keys in expected.items()
    ):
        raise ValueError("Configuration sections/keys must match configs/features.toml.")
    if any(not isinstance(value, str) or not value.strip() for value in document["paths"].values()):
        raise ValueError("Paths must be nonempty strings.")
    indexes: tuple[str, ...] = ()
    if "augmentation" in document:
        augmentation = document["augmentation"]
        if not isinstance(augmentation, dict) or set(augmentation) != {"indexes"}:
            raise ValueError("[augmentation] requires indexes.")
        names = augmentation["indexes"]
        if not isinstance(names, list) or not names or any(not isinstance(name, str) for name in names):
            raise ValueError("Provide a nonempty list of augmentation index names.")
        indexes = tuple(names)
    config = FeatureConfig(
        **{
            key: (path.parent / Path(value).expanduser()).resolve()
            for key, value in document["paths"].items()
        },
        model_name=document["model"]["name"],
        revision=document["model"]["revision"],
        **document["inference"],
        features_name=document["outputs"]["features"],
        metadata_name=document["outputs"]["metadata"],
        augmentation_indexes=indexes,
    )
    config.validate()
    return config


def verified_rows(config: FeatureConfig, limit: int = 0) -> list[dict[str, str]]:
    """Check current file hashes so modified images cannot reuse a stale audit."""
    rows = read_csv(config.manifest, {"path", "sha256", "width", "height"})
    return verify_image_rows(rows, config.image_root, limit, "the audit")


def augmentation_rows(
    config: FeatureConfig, audit_sha256: str
) -> tuple[list[dict[str, str]], dict[str, object]]:
    metadata_path = config.image_root / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["identity"]["audit_manifest_sha256"] != audit_sha256:
        raise ValueError("Augmentation indexes belong to a different audit manifest.")
    source_hashes = {row["path"]: row["sha256"] for row in read_csv(config.manifest, {"path", "sha256"})}
    rows_by_path: dict[str, dict[str, str]] = {}
    index_hashes: dict[str, str] = {}
    training_hashes: dict[str, str] = {}
    for name in config.augmentation_indexes:
        index = config.image_root / f"{name}.csv"
        index_hash = sha256_file(index)
        if index_hash != metadata["index_sha256"].get(name):
            raise ValueError(f"Augmentation index checksum mismatch: {index}")
        index_hashes[name] = index_hash
        training_hashes[name] = metadata["identity"]["training_manifest_sha256"][name]
        rows = read_csv(index, set(INDEX_FIELDS))
        if not rows or len({row["path"] for row in rows}) != len(rows):
            raise ValueError(f"Augmentation index must contain unique views: {index}")
        for row in rows:
            if (
                source_hashes.get(row["source_path"]) != row["source_sha256"]
                or row["variant"] not in VARIANTS
                or row["path"] != view_path(row["source_path"], row["variant"])
            ):
                raise ValueError(f"Augmentation index has an invalid view: {row['path']}")
            # A view included in both training splits needs one vector.
            if rows_by_path.setdefault(row["path"], row) != row:
                raise ValueError(f"Augmentation indexes disagree on view: {row['path']}")
    return list(rows_by_path.values()), {
        "metadata_sha256": sha256_file(metadata_path),
        "index_sha256": index_hashes,
        "training_manifest_sha256": training_hashes,
    }


def verify_image_rows(
    rows: list[dict[str, str]],
    image_root: Path,
    limit: int,
    source: str,
) -> list[dict[str, str]]:
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer; 0 means all images.")
    rows = sorted(rows, key=lambda row: row["path"])
    if not rows or len({row["path"] for row in rows}) != len(rows):
        raise ValueError("Audit manifest must contain unique image paths and at least one image.")
    rows = rows[:limit] if limit else rows
    root = image_root.resolve()
    for row in rows:
        image_path = (root / row["path"]).resolve()
        if not image_path.is_relative_to(root):
            raise ValueError(f"Image path escapes the image root: {row['path']}")
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError(f"Invalid audit hash for {row['path']}")
        if sha256_file(image_path) != row["sha256"]:
            raise ValueError(f"Image changed since {source}: {row['path']}; regenerate the input files.")
    return rows


def load_resnet18_checkpoint(config: FeatureConfig) -> tuple[ResNet, ImageClassification, dict[str, object]]:
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights[config.revision]
    checkpoint = config.model_cache / Path(urlparse(weights.url).path).name
    if not checkpoint.is_file():
        if config.local_files_only:
            raise FileNotFoundError(f"ResNet-18 checkpoint is missing: {checkpoint}")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(weights.url, str(checkpoint), hash_prefix=RESNET18_SHA256)
    # Verify cached weights as well as fresh downloads.
    with checkpoint.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != RESNET18_SHA256:
            raise ValueError(f"ResNet-18 checkpoint checksum mismatch: {checkpoint}")

    model = resnet18(weights=None)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    processor: ImageClassification = weights.transforms()
    preprocessing: dict[str, object] = {
        "resize_size": processor.resize_size,
        "crop_size": processor.crop_size,
        "mean": processor.mean,
        "std": processor.std,
        "antialias": processor.antialias,
        "interpolation": processor.interpolation.value,
    }
    return model, processor, preprocessing


def load_resnet18(config: FeatureConfig) -> tuple[GraphModule, ImageClassification, dict[str, object]]:
    from torchvision.models.feature_extraction import create_feature_extractor

    model, processor, preprocessing = load_resnet18_checkpoint(config)
    # The flatten node returns the 512 pooled features before the classifier.
    encoder = create_feature_extractor(model, return_nodes={"flatten": "embedding"})
    return encoder, processor, preprocessing


def encode_batches(
    rows: list[dict[str, str]],
    image_root: Path,
    model: CLIPVisionModelWithProjection,
    processor: CLIPImageProcessor,
    device: Device,
    batch_size: int,
    normalize: bool,
) -> NDArray[np.float32]:
    def encode(images: list[Image.Image]) -> Tensor:
        batch = processor(images=images, return_tensors="pt").to(device)
        return model(**batch).image_embeds

    return _encode_batches(rows, image_root, model, encode, device, batch_size, normalize)


def _encode_batches(
    rows: list[dict[str, str]],
    image_root: Path,
    model: Module,
    encode: Callable[[list[Image.Image]], Tensor],
    device: Device,
    batch_size: int,
    normalize: bool,
) -> NDArray[np.float32]:
    """All model work uses the single device passed by the caller; storage is CPU float32."""
    import numpy as np
    import torch

    model.to(device).eval().requires_grad_(False)
    outputs: list[NDArray[np.float32]] = []
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            images = []
            for row in rows[offset : offset + batch_size]:
                with Image.open(image_root / row["path"]) as image:
                    images.append(image.convert("RGB"))
            features = encode(images).float()
            if features.ndim != 2 or features.shape[0] != len(images) or not torch.isfinite(features).all():
                raise ValueError("Encoder produced invalid feature dimensions or nonfinite values.")
            if normalize:
                norms = features.norm(dim=1, keepdim=True)
                if torch.any(norms <= 0):
                    raise ValueError("Encoder produced a zero feature vector.")
                features = features / norms
            outputs.append(features.cpu().numpy())
            print(f"Encoded {min(offset + batch_size, len(rows))}/{len(rows)} images on {device}", flush=True)
    return np.concatenate(outputs).astype(np.float32, copy=False)


def load_feature_cache(directory: Path, features_name="features.npz", metadata_name="metadata.json"):
    """Read the cache safely and verify integrity and path-to-row alignment."""
    import numpy as np

    metadata = json.loads((directory / metadata_name).read_text(encoding="utf-8"))
    feature_path = directory / features_name
    if hashlib.sha256(feature_path.read_bytes()).hexdigest() != metadata["features_sha256"]:
        raise ValueError("Feature cache checksum mismatch.")
    with np.load(feature_path, allow_pickle=False) as stored:
        matrix, paths = stored["features"], stored["paths"].tolist()
    if matrix.dtype != np.float32 or matrix.shape != tuple(metadata["shape"]) or matrix.ndim != 2:
        raise ValueError("Feature cache shape/dtype mismatch.")
    if (
        not paths
        or any(not isinstance(path, str) for path in paths)
        or len(paths) != len(matrix)
        or len(set(paths)) != len(paths)
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Feature cache has invalid paths or nonfinite values.")
    if (
        metadata["identity"]["image_count"] != len(paths)
        or metadata["identity"]["selected_paths_sha256"]
        != hashlib.sha256(json.dumps(paths).encode()).hexdigest()
    ):
        raise ValueError("Feature cache paths do not match its provenance.")
    if metadata["identity"]["normalize"] and not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
        raise ValueError("Normalized feature cache contains non-unit vectors.")
    return matrix, paths, metadata


def extract_features(config: FeatureConfig, limit: int = 0) -> dict[str, object]:
    import numpy as np

    config.validate()
    is_resnet = config.model_name == "resnet18"
    encoder_package = "torchvision" if is_resnet else "transformers"
    audit_sha256 = sha256_file(config.manifest)
    augmentation_identity = None
    if config.augmentation_indexes:
        indexed, augmentation_identity = augmentation_rows(config, audit_sha256)
        rows = verify_image_rows(indexed, config.image_root, limit, "augmentation")
    else:
        rows = verified_rows(config, limit)
    paths = [row["path"] for row in rows]
    identity: dict[str, object] = {
        "model": config.model_name,
        "revision": config.revision,
        "normalize": config.normalize,
        "manifest_sha256": audit_sha256,
        "selected_paths_sha256": hashlib.sha256(json.dumps(paths).encode()).hexdigest(),
        "image_count": len(rows),
        "dtype": "float32",
        "versions": {package: version(package) for package in ["torch", encoder_package, "numpy", "Pillow"]},
    }
    if is_resnet:
        identity["checkpoint_sha256"] = RESNET18_SHA256
    if augmentation_identity is not None:
        identity["augmentation"] = augmentation_identity
    if config.output_directory.exists():
        _, cached_paths, metadata = load_feature_cache(
            config.output_directory, config.features_name, config.metadata_name
        )
        if metadata["identity"] != identity or cached_paths != paths:
            raise ValueError(
                "Existing cache belongs to different inputs/settings; choose a new output directory."
            )
        print(f"Reusing verified feature cache: {config.output_directory}", flush=True)
        return metadata
    device = select_device(config.device)
    print(f"Selected device: {device}", flush=True)
    if is_resnet:
        import torch

        encoder, resnet_processor, preprocessing = load_resnet18(config)

        def encode(images: list[Image.Image]) -> Tensor:
            # Torchvision transforms one image at a time.
            batch = torch.stack([resnet_processor(image) for image in images]).to(device)
            return encoder(batch)["embedding"]

        matrix = _encode_batches(
            rows, config.image_root, encoder, encode, device, config.batch_size, config.normalize
        )
    elif config.model_name == "facebook/dinov2-base":
        from transformers import AutoImageProcessor, Dinov2Model

        options = {
            "revision": config.revision,
            "cache_dir": str(config.model_cache),
            "local_files_only": config.local_files_only,
        }
        processor = AutoImageProcessor.from_pretrained(config.model_name, use_fast=False, **options)
        model = Dinov2Model.from_pretrained(config.model_name, use_safetensors=True, **options)
        preprocessing = processor.to_dict()

        def encode(images: list[Image.Image]) -> Tensor:
            pixels = processor(images=images, return_tensors="pt").pixel_values.to(device)
            return model(pixel_values=pixels).pooler_output

        matrix = _encode_batches(
            rows, config.image_root, model, encode, device, config.batch_size, config.normalize
        )
    else:
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        options = {
            "revision": config.revision,
            "cache_dir": str(config.model_cache),
            "local_files_only": config.local_files_only,
        }
        processor = CLIPImageProcessor.from_pretrained(config.model_name, **options)
        model = CLIPVisionModelWithProjection.from_pretrained(
            config.model_name, use_safetensors=False, weights_only=True, **options
        )
        preprocessing = processor.to_dict()
        matrix = encode_batches(
            rows, config.image_root, model, processor, device, config.batch_size, config.normalize
        )
    metadata: dict[str, object] = {
        "identity": identity,
        "shape": list(matrix.shape),
        "device": str(device),
        "batch_size": config.batch_size,
        "processor": preprocessing,
    }
    config.output_directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=config.output_directory.parent, prefix=".feature-extraction-"
    ) as temporary:
        staging = Path(temporary)
        np.savez_compressed(
            staging / config.features_name, features=matrix, paths=np.asarray(paths, dtype=str)
        )
        metadata["features_sha256"] = hashlib.sha256(
            (staging / config.features_name).read_bytes()
        ).hexdigest()
        (staging / config.metadata_name).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        if config.output_directory.exists():
            raise ValueError("Output appeared during extraction; refusing to replace it.")
        staging.rename(config.output_directory)
    print(f"Saved {matrix.shape} feature matrix to {config.output_directory}", flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--limit", type=int, default=0, help="Smoke-test image limit; default 0 extracts all images"
    )
    parser.add_argument(
        "--output-directory", type=Path, help="Override output directory, relative to the working directory"
    )
    args = parser.parse_args()
    try:
        config = load_feature_config(args.config)
        if args.output_directory:
            config = replace(config, output_directory=args.output_directory.resolve())
        extract_features(config, args.limit)
    except ImportError as error:
        parser.error(f"Install the ML dependencies with uv sync --extra ml --locked: {error}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
