"""Cache frozen CLIP image features with audited paths and reproducible provenance."""

import argparse
from dataclasses import dataclass, replace
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import tempfile
import tomllib

from PIL import Image

from nndl.runtime import select_device
from nndl.tables import read_csv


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

    def validate(self):
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("Model name must be a nonempty string.")
        if not isinstance(self.revision, str) or not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("Pin the model revision to an immutable 40-character commit SHA.")
        if self.device not in {"auto", "cuda", "mps", "cpu"}:
            raise ValueError("device must be auto, cuda, mps, or cpu.")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if type(self.normalize) is not bool or type(self.local_files_only) is not bool:
            raise ValueError("normalize and local_files_only must be booleans.")
        names = [self.features_name, self.metadata_name]
        if any(not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."} for name in names):
            raise ValueError("Output names must be simple filenames.")
        if self.features_name == self.metadata_name or not self.features_name.endswith(".npz"):
            raise ValueError("Feature output must end in .npz and differ from metadata output.")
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
    if set(document) != set(expected) or any(not isinstance(document[key], dict) or set(document[key]) != keys for key, keys in expected.items()):
        raise ValueError("Configuration sections/keys must match configs/features.toml.")
    if any(not isinstance(value, str) or not value.strip() for value in document["paths"].values()):
        raise ValueError("Paths must be nonempty strings.")
    config = FeatureConfig(
        **{key: (path.parent / Path(value).expanduser()).resolve() for key, value in document["paths"].items()},
        model_name=document["model"]["name"], revision=document["model"]["revision"],
        **document["inference"], features_name=document["outputs"]["features"], metadata_name=document["outputs"]["metadata"],
    )
    config.validate()
    return config


def verified_rows(config: FeatureConfig, limit: int = 0) -> list[dict]:
    """Check current file hashes so modified images cannot reuse a stale audit."""
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer; 0 means all images.")
    rows = sorted(read_csv(config.manifest, {"path", "sha256", "width", "height"}), key=lambda row: row["path"])
    if not rows or len({row["path"] for row in rows}) != len(rows):
        raise ValueError("Audit manifest must contain unique image paths and at least one image.")
    rows = rows[:limit] if limit else rows
    root = config.image_root.resolve()
    for row in rows:
        image_path = (root / row["path"]).resolve()
        if not image_path.is_relative_to(root):
            raise ValueError(f"Image path escapes the image root: {row['path']}")
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError(f"Invalid audit hash for {row['path']}")
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Image changed since the audit: {row['path']}; rerun the audit.")
    return rows


def encode_batches(rows, image_root, model, processor, device, batch_size, normalize):
    """All model work uses the single device passed by the caller; storage is CPU float32."""
    import numpy as np
    import torch

    model.to(device).eval().requires_grad_(False)
    outputs = []
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            images = []
            for row in rows[offset:offset + batch_size]:
                with Image.open(image_root / row["path"]) as image:
                    images.append(image.convert("RGB"))
            batch = processor(images=images, return_tensors="pt")
            batch = {key: value.to(device) for key, value in batch.items()}
            features = model(**batch).image_embeds.float()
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
    if (not paths or any(not isinstance(path, str) for path in paths)
            or len(paths) != len(matrix) or len(set(paths)) != len(paths) or not np.isfinite(matrix).all()):
        raise ValueError("Feature cache has invalid paths or nonfinite values.")
    if (metadata["identity"]["image_count"] != len(paths)
            or metadata["identity"]["selected_paths_sha256"] != hashlib.sha256(json.dumps(paths).encode()).hexdigest()):
        raise ValueError("Feature cache paths do not match its provenance.")
    if metadata["identity"]["normalize"] and not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
        raise ValueError("Normalized feature cache contains non-unit vectors.")
    return matrix, paths, metadata


def extract_features(config: FeatureConfig, limit: int = 0) -> dict:
    import numpy as np
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    config.validate()
    rows = verified_rows(config, limit)
    paths = [row["path"] for row in rows]
    identity = {
        "model": config.model_name, "revision": config.revision, "normalize": config.normalize,
        "manifest_sha256": hashlib.sha256(config.manifest.read_bytes()).hexdigest(),
        "selected_paths_sha256": hashlib.sha256(json.dumps(paths).encode()).hexdigest(),
        "image_count": len(rows), "dtype": "float32",
        "versions": {package: version(package) for package in ["torch", "transformers", "numpy", "Pillow"]},
    }
    if config.output_directory.exists():
        _, cached_paths, metadata = load_feature_cache(config.output_directory, config.features_name, config.metadata_name)
        if metadata["identity"] != identity or cached_paths != paths:
            raise ValueError("Existing cache belongs to different inputs/settings; choose a new output directory.")
        print(f"Reusing verified feature cache: {config.output_directory}", flush=True)
        return metadata
    device = select_device(config.device)
    print(f"Selected device: {device}", flush=True)
    options = {"revision": config.revision, "cache_dir": str(config.model_cache), "local_files_only": config.local_files_only}
    processor = CLIPImageProcessor.from_pretrained(config.model_name, **options)
    model = CLIPVisionModelWithProjection.from_pretrained(config.model_name, use_safetensors=False, weights_only=True, **options)
    matrix = encode_batches(rows, config.image_root, model, processor, device, config.batch_size, config.normalize)
    metadata = {"identity": identity, "shape": list(matrix.shape), "device": str(device),
                "batch_size": config.batch_size, "processor": processor.to_dict()}
    config.output_directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=config.output_directory.parent, prefix=".feature-extraction-") as temporary:
        staging = Path(temporary)
        np.savez_compressed(staging / config.features_name, features=matrix, paths=np.asarray(paths, dtype=str))
        metadata["features_sha256"] = hashlib.sha256((staging / config.features_name).read_bytes()).hexdigest()
        (staging / config.metadata_name).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        if config.output_directory.exists():
            raise ValueError("Output appeared during extraction; refusing to replace it.")
        staging.rename(config.output_directory)
    print(f"Saved {matrix.shape} feature matrix to {config.output_directory}", flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="Smoke-test image limit; default 0 extracts all images")
    parser.add_argument("--output-directory", type=Path, help="Override output directory, relative to the working directory")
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
