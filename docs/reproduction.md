# Reproduce the leaderboard models

Start from the repository root with Python 3.11 or newer and uv. The first
feature extraction downloads pinned weights. The test configurations reuse
those weights offline. TOML paths resolve relative to each configuration file.
Use fresh output directories for new runs. Feature caches are reused only when
their identity matches.

## Data and environment

Extract the course archives under `data/raw/` with this layout. The course
provides the images and annotations separately from the code.

```text
data/raw/
  train_images/
  test_images/
  train_data.csv
  superclass_mapping.csv
  subclass_mapping.csv
  example_test_predictions.csv
```

The legacy example CSV is used for audit diagnostics. Its 12,377 rows belong
to an older dataset. The 11,180 images in the test archive determine the export.

```sh
uv sync --extra ml --locked
source .venv/bin/activate
nndl-audit --config configs/data.toml
nndl-features --config configs/features.toml
nndl-features --config configs/features_dinov2.toml
nndl-split --config configs/splits.toml
nndl-train-heads --config configs/train_heads.toml
for seed in 43 44 45 46 47; do
  nndl-split --config "configs/splits_seed${seed}.toml"
  nndl-train-heads --config "configs/train_heads_split${seed}.toml"
done
```

Each split trains on 57 subclasses and reserves 15 different subclasses for
each of calibration and evaluation. The training seed stays fixed. Splits 42
and 43 set the V4 training budget. V5 uses 45 and 46 for calibration. Splits
44 and 47 are needed only for the comparisons below.

## Local comparisons

The first run isolates distance as a rejection signal. The second compares
confidence weights on development splits. The third checks the two leading
choices on a separate split. These commands use the CPU to match the original
V5 runs. Omit `--device cpu` for automatic CUDA, MPS or CPU selection.

```sh
python -m nndl.leaderboard.v5 evaluate --device cpu \
  --heads configs/train_heads.toml configs/train_heads_split43.toml configs/train_heads_split44.toml \
  --weights 0 --confidence-cutoffs 0.92 0.9927 --output artifacts/runs/v5/distance_only.json
python -m nndl.leaderboard.v5 evaluate --device cpu \
  --heads configs/train_heads_split45.toml configs/train_heads_split46.toml \
  --weights 0 0.25 0.5 0.75 --output artifacts/runs/v5/development.json
python -m nndl.leaderboard.v5 evaluate --device cpu \
  --heads configs/train_heads_split47.toml --weights 0.25 0.5 \
  --output artifacts/runs/v5/holdout47.json
```

## Fit and export

The V3 file supplies the parent labels for both subsequent models. The
combined classifier uses the V4 control runs to set its training budget.
V5 learns a rejection cutoff from the two calibration partitions.

```sh
python -m nndl.leaderboard.fusion \
  --heads configs/train_heads.toml configs/train_heads_split43.toml \
  --dino configs/features_dinov2.toml --output artifacts/runs/v5/v4_controls.json
python -m nndl.final_model train --config configs/final_train.toml
nndl-features --config configs/features_test.toml
nndl-features --config configs/features_dinov2_test.toml
python -m nndl.leaderboard.knn_export \
  --train configs/final_train.toml --predict configs/final_predict.toml \
  --k 20 --minimum 0.92 --output artifacts/runs/v5/v3_parents.csv
python -m nndl.leaderboard.fusion_export \
  --train configs/final_train.toml --dino configs/features_dinov2.toml \
  --clip-test configs/features_test.toml --dino-test configs/features_dinov2_test.toml \
  --parents artifacts/runs/v5/v3_parents.csv --results artifacts/runs/v5/v4_controls.json \
  --output artifacts/predictions/v4.csv
python -m nndl.leaderboard.v5 fit --device cpu \
  --heads configs/train_heads_split45.toml configs/train_heads_split46.toml \
  --v4-results artifacts/runs/v5/v4_controls.json --output artifacts/runs/v5/model
python -m nndl.leaderboard.v5 export --device cpu \
  --model artifacts/runs/v5/model --parents artifacts/runs/v5/v3_parents.csv \
  --output artifacts/predictions/v5
```

The final file is `artifacts/predictions/v5/submission.csv`. Each row contains
`image,superclass_index,subclass_index`. A novel parent (3) requires a novel
child (87). A familiar parent may also have a novel child. The adjacent
`coverage.json` records label counts and file checksums. No local command
submits predictions or computes a hidden test score.
