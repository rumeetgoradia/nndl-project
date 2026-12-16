"""Configuration loading with paths relative to the TOML file."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AuditConfig:
    train_images: Path
    train_annotations: Path
    superclass_mapping: Path
    subclass_mapping: Path
    output_directory: Path
    test_images: Path | None = None
    example_predictions: Path | None = None
    train_manifest: str = "manifest.csv"
    test_manifest: str = "test_manifest.csv"
    summary: str = "summary.json"

    def validate(self) -> None:
        names = [self.train_manifest, self.test_manifest, self.summary]
        if any(not name or Path(name).name != name or name in {".", ".."} for name in names):
            raise ValueError("Output filenames must be simple filenames without directories.")
        if len(set(names)) != len(names):
            raise ValueError("Output filenames must be distinct.")
        output = self.output_directory.resolve()
        for root in [self.train_images, self.test_images]:
            if root is not None and (output == root.resolve() or root.resolve() in output.parents):
                raise ValueError("Output directory must be outside image directories.")
        inputs = [
            self.train_annotations,
            self.superclass_mapping,
            self.subclass_mapping,
            self.example_predictions,
        ]
        destinations = {output / name for name in names}
        if any(path is not None and path.resolve() in destinations for path in inputs):
            raise ValueError("Audit outputs must not overwrite input CSV files.")


def load_config(path: Path) -> AuditConfig:
    path = path.resolve()
    with path.open("rb") as source:
        document = tomllib.load(source)
    if set(document) != {"paths", "outputs"}:
        raise ValueError("Configuration must contain exactly [paths] and [outputs] sections.")
    paths, outputs = document["paths"], document["outputs"]
    required = {"train_images", "train_annotations", "superclass_mapping", "subclass_mapping"}
    optional = {"test_images", "example_predictions"}
    if not required <= paths.keys() or paths.keys() - required - optional:
        raise ValueError(f"[paths] requires {sorted(required)}; optional keys: {sorted(optional)}.")
    if "directory" not in outputs or outputs.keys() - {
        "directory",
        "train_manifest",
        "test_manifest",
        "summary",
    }:
        raise ValueError(
            "[outputs] requires directory; optional keys: train_manifest, test_manifest, summary."
        )

    def resolve(value: str) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Configured paths must be nonempty strings.")
        return (path.parent / Path(value).expanduser()).resolve()

    config = AuditConfig(
        **{key: resolve(value) for key, value in paths.items()},
        output_directory=resolve(outputs["directory"]),
        **{key: value for key, value in outputs.items() if key != "directory"},
    )
    if not all(
        isinstance(value, str) for value in [config.train_manifest, config.test_manifest, config.summary]
    ):
        raise ValueError("Output filenames must be strings.")
    config.validate()
    return config
