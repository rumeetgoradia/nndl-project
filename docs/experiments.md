# Experiments

## Subclass rejection

V4 uses CLIP's 20-neighbor superclass gate and a linear subclass head on
concatenated frozen CLIP and DINOv2 features. V5 keeps that classifier recipe
and the superclass predictions. For each predicted subclass, it computes
the mean cosine distance to its five nearest examples from the training set.
It subtracts the training subclass's median distance and divides by its
interquartile range. The reference distances exclude self-matches. The two
signals are one minus classifier confidence and this class-relative distance.
Their ranks among familiar calibration scores receive equal weight.

Match the confidence-only rule's calibration novel detection count before
comparing the rules on evaluation labels. At the submitted v4 cutoff, 143
of 158 familiar errors on splits 42 and 43 came from correct subclass choices
that the confidence threshold rejected. On split 42, lowering the required
confidence from 99.27% to 92% increased familiar accuracy from 79.43% to
94.79% and reduced novel detection from 79.14% to 57.70%.

The table compares v4-style confidence with the 50/50 rule. Each row uses
that split's calibration data for threshold selection. Mean gives familiar
accuracy and novel detection equal weight.

| Split | Familiar accuracy | Novel detection | Mean |
|---|---:|---:|---:|
| 45 | 86.22% → 89.97% | 71.89% → 81.55% | 79.05% → 85.76% |
| 46 | 78.05% → 88.05% | 82.55% → 82.65% | 80.30% → 85.35% |
| 47 | 84.60% → 93.99% | 84.12% → 80.76% | 84.36% → 87.38% |

Distance alone produced mixed results on splits 42–44, including a mean
change of 87.43% to 87.04% on split 44. The 25%, 50%, and 75% confidence weights
scored 85.95%, 85.56%, and 83.32% on average across splits 45 and 46. We
compared the best development weight with 50/50 on fresh split 47. Giving
confidence 25% kept four more correct familiar predictions than 50/50
and detected 26 fewer novel images, for a mean of 86.72%.

## Baselines and fine-tuning

Run the [data and environment steps](reproduction.md#data-and-environment)
before these commands. The two baseline encoders use the same split files.
The superclass experiments hold out birds, dogs and reptiles in turn.

```sh
nndl-features --config configs/features_resnet18.toml
for suffix in '' _split43; do
  nndl-train-heads --config "configs/train_heads_resnet18${suffix}.toml"
  for encoder in '' _resnet18; do
    nndl-prototypes --config "configs/prototypes${encoder}${suffix}.toml"
    nndl-rejection --config "configs/rejection${encoder}${suffix}.toml"
  done
  for encoder in clip resnet18; do
    for policy in '' _balanced _conservative; do
      nndl-finetune --config "configs/finetune_${encoder}${policy}${suffix}.toml"
    done
  done
done
nndl-superclass --config configs/superclass_experiments.toml
nndl-superclass --config configs/superclass_experiments_resnet18.toml
python -m nndl.leaderboard.knn --config configs/superclass_experiments.toml \
  --heads configs/train_heads.toml configs/train_heads_split43.toml \
  --minimum 0.92 --output artifacts/runs/knn_comparison.json
```

## Training augmentation

Only training images receive alternate views. Both splits share the stored
flips, crops and color changes. Their indices restrict which views each model
can use. Calibration and evaluation always use the originals.

```sh
nndl-augment --config configs/augmentation.toml
nndl-features --config configs/features_clip_augmented.toml
nndl-features --config configs/features_resnet18_augmented.toml
for suffix in '' _split43; do
  for variant in clip_control clip_augmented resnet18_augmented; do
    nndl-train-heads --config "configs/train_heads_${variant}${suffix}.toml"
  done
  nndl-finetune --config "configs/finetune_clip_augmented${suffix}.toml"
done
```

The [report manifest](../report/experiments.toml) identifies the metrics
used in generated tables. Run `make -C report tables` only after generating
those files. The tracked tables are sufficient for `make -C report pdf`.
