# Animal classification and novelty detection

Research question: does adapting a pretrained encoder improve known-class
classification at the expense of detecting novel classes, and do hierarchical
prototypes change that trade-off?

## Current state

The data audit, subclass novelty splits, three superclass novelty folds,
and frozen CLIP head/prototype comparisons are complete. Final-block fine-tuning
and two validation-selection recipes did not establish an improvement over frozen
CLIP. The latest conservative recipe is documented below. The frozen ResNet-18
heads have local results on both subclass splits with empirical- and equal-prior
calibration. The final CLIP augmentation comparison is complete, with small mixed
effects on frozen heads and no validation-selected fine-tuning improvement. The
report is in `report/main.tex`. The leaderboard records v4 and v5 results.
V5 combined confidence and class-relative distance for subclass rejection
and improved overall subclass accuracy from 91.42% to 91.89%.

Dataset link from the competition handout:
<https://drive.google.com/drive/folders/1pu04H7-4pCamLKD3MyeybogXIZ2uZcgx?usp=sharing>

## Folder structure

```text
project/
  data/
    raw/          # Download archives here; extract here preserving original structure
    processed/    # Derived data only
    splits/       # Saved training/calibration/evaluation manifests
  src/nndl/       # Shared dataset, model, novelty, and evaluation code
  configs/        # Experiment settings and seeds
  tests/          # Small fixtures and integrity checks
  notebooks/      # Exploration and result inspection
  artifacts/
    audit/        # Dataset audit outputs
    features/     # Cached encoder features
    runs/         # Metrics, predictions, logs, and figures by run
  checkpoints/    # Trained model weights
  report/         # Report source and final figures
```

Data, artifacts, checkpoints, and the local environment are ignored by Git.
The existing course PDFs remain at the project root. Download into `data/raw/`
first; the exact training-root path depends on the archive's contents.

## First milestone: data audit

Run commands from this directory. Create the environment:

```sh
uv sync --locked
```

Keep downloaded data in `data/` (ignored by Git). Preserve the original archives
and folder names. Images are stored in flat `train_images/` and `test_images/`
folders. Labels come from the CSV annotations and mapping files, not filenames.
The archives contain macOS metadata; this was skipped during extraction.

Edit `configs/data.toml` to change input paths, CSV filenames, and audit output
locations/names. Paths resolve relative to the configuration file, not the current
working directory. Copy the configuration for a different machine or dataset.

```sh
uv run --locked nndl-audit --config configs/data.toml
uv run --locked python -m unittest discover -s tests -v
```

Outputs: training and test manifests with relative paths, sizes, dimensions,
and file hashes; the training manifest also includes labels. The JSON summary
contains class counts, missing/unreadable images, exact duplicates within and
between datasets, and filename mismatches against the example predictions.
Files are read without modifying them. Duplicate byte hashes identify exact
copies only, not resized or recompressed copies. Inspect flagged problems before
making splits; copies must never cross training/evaluation boundaries.

The audit exits with status 1 for image read failures, status 2 for invalid
configuration/metadata, and status 0 otherwise. Submission filename mismatches
are diagnostics in the summary, not fatal training-data errors.

## Engineering conventions

- Keep paths and experiment settings in configuration; never embed machine paths in model code.
- Put reusable logic in `src/nndl/` and keep command-line entry points thin.
- Keep raw data unchanged and generated outputs outside source directories.
- Preserve official class IDs; derive superclass/subclass relationships from annotations.
- Commit `uv.lock`; use `uv sync --locked` to reproduce dependencies.
- Test failure cases and data integrity with tiny fixtures before running on real data.
- Save split manifests, seeds, configuration, and dependency versions with experiment results.

## Subclass novelty splits

After running the audit:

```sh
uv run --locked nndl-split --config configs/splits.toml
```

This first protocol holds out five subclasses per superclass for calibration and
five different subclasses for evaluation. The remaining 19 subclasses per
superclass are known. Within each known subclass, 10% of images go to calibration,
10% to evaluation, and the remainder to training. Fractions are rounded down,
with at least one image per held-out known-class partition. Small classes that
cannot support all three partitions are rejected.

Calibration data is for model selection, probability calibration, and threshold
tuning. Keep evaluation data untouched until those choices are fixed. All images
from an unknown subclass go to its assigned partition. The official unlabeled
test images are never used in these splits.

Settings and output filenames are in `configs/splits.toml`; paths resolve relative
to that file. Output manifests retain original labels and add `partition`,
`novelty`, `target_superclass_index`, and `target_subclass_index`. Only the target
subclass label becomes `87` (novel) for held-out classes. Train subclass heads on
the known class IDs only; any contiguous tensor-index mapping must be saved with
the model and translated back to official IDs at evaluation.

The metadata records class assignments, actual image counts, settings, Python
version, the input-manifest hash, and output-manifest hashes. Splits are stable
under input row reordering. Identical reruns are accepted; a different split
cannot silently replace existing outputs. Use a new output directory for a new
seed or protocol. Exact duplicate images are rejected before splitting.

This protocol measures novel subclasses within familiar superclasses.
The proportion of novel images in local splits is artificial; report it and
seen/novel metrics separately rather than assuming it matches the hidden test set.

## Training augmentation views

After generating both subclass splits, create the views from the project directory.

```sh
uv run --extra ml --locked nndl-augment --config configs/augmentation.toml
```

The command saves three PNGs per source training image: a horizontal flip, a
small crop resized back to the original size, and a mild brightness and contrast
change. The seed and source filename determine each variant so ResNet-18 and
CLIP can use the same pixels.

The Git-ignored output is `data/augmented/conservative_v1/`. Images shared by
both training splits are saved once. `split42.csv` and `split43.csv` list the
views allowed for that split, with links and hashes for the originals.
Calibration and evaluation use the raw images. Rerunning the command checks
the saved views and their indexes.

### Extract features for the saved views

```sh
uv run --extra ml --locked nndl-features --config configs/features_resnet18_augmented.toml
```

This caches one frozen ResNet-18 vector per unique view in
`artifacts/features/resnet18_augmented/`. The cache keys are the view paths
from the CSV indexes. Its metadata records the original audit hash, the
augmentation index hashes, and the encoder weights. To use CLIP, keep the
same image root and indexes and use the CLIP model, revision, and model cache
with a separate feature output directory.

### Train frozen ResNet-18 heads with augmentation

```sh
uv run --extra ml --locked nndl-train-heads --config configs/train_heads_resnet18_augmented.toml
uv run --extra ml --locked nndl-train-heads --config configs/train_heads_resnet18_augmented_split43.toml
```

The new heads use the same initialization seed, training settings, and batch
order as the original-only baseline. For each source image in each epoch,
a separate seeded sampler uses the original view with 50% probability.
Otherwise it chooses uniformly among the three saved variants. Both heads
use that same view. Calibration and evaluation use original-image features,
and both comparisons use the same equal-prior calibration procedure.

| Split | Training views | Familiar subclass accuracy | Novel subclass detection | Mean | Subclass cross-entropy |
|---|---|---:|---:|---:|---:|
| 42 | Original only | 78.39% | 67.08% | 72.73% | 0.6167 |
| 42 | Augmented | 79.95% | 65.93% | 72.94% | 0.6150 |
| 43 | Original only | 78.08% | 70.30% | 74.19% | 0.5756 |
| 43 | Augmented | 78.33% | 70.49% | 74.41% | 0.5736 |

The mix raised mean accuracy by about 0.2 percentage points on both splits.
Novel detection fell on split 42 and rose slightly on split 43. These are
small differences from one training seed on two overlapping class splits.
The local runs are saved in `artifacts/runs/resnet18_augmented_seed42/` and
`artifacts/runs/resnet18_augmented_split43/`.

## Superclass novelty folds

```sh
uv run --locked nndl-split --config configs/superclass_bird.toml
uv run --locked nndl-split --config configs/superclass_dog.toml
uv run --locked nndl-split --config configs/superclass_reptile.toml
```

Each fold keeps one entire superclass for evaluation only; both target labels
become novel for its images. The remaining two superclasses use the same
known/unknown subclass splitting rules as above. No held-out superclass image
may be used for training, model selection, threshold tuning, or probability
calibration. Original labels are retained for analysis.

With only three superclasses, there is no separate unknown superclass for
calibration while retaining two known superclasses. Prespecify the superclass
rejection rule using known-superclass calibration examples (for example, an
acceptance rate). Do not claim that this calibrates novel-superclass probabilities.
Subclass unknowns remain within familiar superclasses and cannot serve as true
unknown-superclass calibration data. Keep selection rules fixed across folds;
these folds share images and are not independent random repetitions.

## Shared evaluation

After a model produces predictions:

```sh
uv run --locked nndl-evaluate --config configs/evaluation.toml
```

The example configuration points to a future CLIP run; no predictions exist yet.
Change its paths for each run and fold. Local prediction JSON has explicit
ordered label lists and one record per target image:

```json
{
  "superclass_labels": ["0", "1", "3"],
  "subclass_labels": ["10", "20", "87"],
  "predictions": [
    {
      "path": "example.jpg",
      "superclass_probabilities": [0.7, 0.2, 0.1],
      "subclass_probabilities": [0.6, 0.3, 0.1]
    }
  ]
}
```

These abbreviated class lists illustrate a toy two-superclass/two-subclass model.
Actual lists must contain exactly that fold's training class IDs plus novel,
including the novel superclass label even in subclass-only experiments. Join
predictions by image path, never row position. Ties use the first label in the
saved label order. Probabilities must be finite, in [0, 1], and sum to one within
1e-6; the evaluator does not repair or normalize them.

Reports contain overall/seen/novel accuracy and cross-entropy at both levels,
separate results for seen, novel-subclass, and novel-superclass cases, hierarchy
violation counts, and input hashes. Accuracy is a fraction, cross-entropy uses
natural logarithms, and empty groups have null metrics. Target probabilities
below configured `epsilon` are clipped for finite cross-entropy; their count is
reported. A known subclass paired with a novel or incompatible superclass is a
hierarchy violation. This is a local format; the competition's probability
submission schema still needs confirmation.

## Frozen CLIP features

Install the optional model dependencies and run feature extraction:

```sh
uv sync --extra ml --locked
uv run --extra ml --locked nndl-features --config configs/features.toml --limit 8 --output-directory artifacts/features/clip_smoke
uv run --extra ml --locked nndl-features --config configs/features.toml
uv run --extra ml --locked python -m unittest discover -s tests -v
```

Use `--extra ml` in subsequent `uv run` commands to retain model dependencies.
Without that extra, audit/split/evaluation tools still work, and model integration
tests are skipped. The core tests do not require downloading model weights.

The shared `select_device()` function chooses CUDA, then MPS, then CPU at startup.
The chosen device is passed to the model and every batch; there are no hardcoded
CUDA calls. Set `device` explicitly in `configs/features.toml` only to override
automatic selection. The same code runs on the local Mac and on Colab with a
CUDA runtime. If a sandbox hides GPU access, the process may need broader
execution permissions; changing the selected device cannot grant GPU access.

The first run downloads the official checkpoint (approximately 605 MB) into
`checkpoints/huggingface/`. The immutable model revision, paths, batch size,
normalization, offline mode, and output filenames are configurable. The pinned
checkpoint provides PyTorch weights; these load with `weights_only=True`.
Preprocessing uses the checkpoint's CLIP image processor, including its resizing
and normalization settings, rather than substituting custom transforms.

Extraction performs inference only: weights are frozen, gradients are disabled,
and the model is in evaluation mode. Each image gets a projected, optionally
unit-normalized float32 feature vector. It is safe to cache all labeled-dataset
images once because this step does not fit parameters or use labels. Classifier
heads and prototypes must still be fitted using training split paths only.
Fine-tuned encoders require new features; this cache is for frozen encoders.

The NPZ contains `features` and an ordered `paths` array to identify matrix rows.
Metadata records the checkpoint revision, input and output hashes, processor
settings, library versions, actual device, and batch size. Current image hashes
are checked against the audit before extraction or reuse. Completed caches are
published together via a temporary directory; interrupted runs leave no completed
cache. Matching reruns reuse verified outputs; incompatible or corrupt caches
are rejected. `--limit` is for smoke tests and must use a separate output folder.

Implementation references: [CLIP documentation](https://huggingface.co/docs/transformers/v4.57.1/model_doc/clip),
[pinned checkpoint](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268),
and [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html).

## Frozen ResNet-18 features

After the data audit, generate the ResNet-18 cache from the project directory.

```sh
uv run --extra ml --locked nndl-features --config configs/features_resnet18.toml
```

The first run downloads the ImageNet-1K checkpoint to `checkpoints/torchvision/`.
The frozen encoder saves one normalized 512-value vector per audited training
image. The cache and its metadata live in the Git-ignored directory
`artifacts/features/resnet18/`. Both subclass splits (42 and 43) reuse this cache.

## Train the frozen-feature heads

```sh
uv sync --extra ml --locked
uv run --extra ml --locked nndl-train-heads --config configs/train_heads.toml
```

This first training runner supports the subclass-only split. It fits independent
linear superclass and subclass heads using training images only, with the weighted
sum of their cross-entropy losses and AdamW. Class IDs are mapped to contiguous
tensor indices internally; ordered official class IDs are saved with the model.
The encoder is never loaded or modified during this run.

The checkpoint with the smallest weighted known-class calibration loss is kept,
with early stopping after the configured patience. Superclass calibration uses
all calibration images, since their superclasses are familiar. Subclass head
selection uses only calibration images from known subclasses. Seeds, device,
optimizer settings, loss weights, epoch limit, filenames, and paths are
configurable. One device is selected at startup and used for heads, batches,
losses, and confidence calibration; saved tensors are moved to CPU for portability.

After selecting the heads, subclass novelty is calibrated from maximum-softmax
confidence using a monotone logistic model. Its two parameters are fitted on
known and novel calibration subclasses, using binary cross-entropy. Lower
confidence can only increase predicted novelty. Novel probability is appended
to the output, with the remaining mass distributed across known class probabilities.
Labels are chosen by argmax of this final distribution; this produces a monotone
confidence rejection rule rather than applying an unrelated hard threshold.
There is no manual adjustment using evaluation results.

Evaluation targets are first read after checkpoint selection and calibration
finish. The run compares two prespecified variants using the same selected heads:
closed-set predictions with zero novel mass, and calibrated subclass novelty.
The superclass novel probability is zero in both, because this experiment has
no novel superclasses. The runner rejects superclass-novelty folds; their
superclass-rejection rule still needs implementation.

Outputs under the configured run directory include `heads.pt`, training history,
calibration parameters, both sets of predictions and metrics, and run metadata.
Metadata records configuration, input and code hashes, label orders, feature
provenance, dependency versions, actual device, and selected epoch. Checkpoints
contain CPU tensors and plain metadata and can be loaded with
`torch.load(path, map_location="cpu", weights_only=True)`. They are for inference,
not resuming an interrupted optimizer. Outputs are published together only after
success; an existing run cannot silently be replaced. Change the output directory
for a new run.

This is a single-seed baseline. Novel probabilities reflect the calibration
set's novel prevalence, which may differ from evaluation or hidden-test prevalence.
Accuracy and cross-entropy must be considered alongside separate seen/novel
results. Seeded results are not guaranteed bitwise identical across devices.
Related APIs: [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
and [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html).

### First local run (seed 42)

The configured MPS run selected epoch 96 out of 100 using calibration loss.
Evaluation contains 384 known-subclass images and 1,045 novel-subclass images;
all 1,429 images have familiar superclasses.

| Metric | Closed-set heads | Calibrated subclass novelty |
|---|---:|---:|
| Superclass accuracy | 99.79% | 99.79% |
| Subclass accuracy, overall | 25.40% | 74.53% |
| Subclass accuracy, known | 94.53% | 62.50% |
| Subclass accuracy, novel | 0.00% | 78.95% |
| Subclass cross-entropy, overall | 20.2457 | 0.5488 |

The closed-set model assigns zero novel probability, so its cross-entropy on
novel targets is capped by the evaluator's epsilon of 1e-12; without clipping
it would be infinite. Overall accuracy is strongly influenced by this split's
73.13% novel-subclass prevalence. Novelty calibration improves novel detection
but sacrifices substantial known-class accuracy. These are local, single-seed
results and are not directly comparable with the competition leaderboard.
Raw predictions, metrics, checkpoint, history, and provenance are under
`artifacts/runs/clip_frozen_seed42/` and remain ignored by Git.

### Frozen ResNet-18 baseline

```sh
uv run --extra ml --locked nndl-train-heads --config configs/train_heads_resnet18.toml
uv run --extra ml --locked nndl-train-heads --config configs/train_heads_resnet18_split43.toml
```

Both MPS runs use the same class splits, head settings, training seed (42), and
empirical-prior calibration procedure as the frozen CLIP heads. "Before rejection"
uses the highest-scoring familiar subclass. The other columns use the fitted
novelty probabilities.

| Class split | Familiar accuracy before rejection | Familiar accuracy after rejection | Novel subclass detection | Subclass cross-entropy |
|---|---:|---:|---:|---:|
| 42 | 94.53% | 52.86% | 86.41% | 0.5291 |
| 43 | 95.07% | 0.00% | 100.00% | 0.5218 |

On split 43, the heads correctly classified 386 of 406 familiar images before
rejection. The fitted rule then assigned `novel` to all 1,453 evaluation images,
the same outcome as the frozen CLIP heads on this split.

The local run outputs are in `artifacts/runs/resnet18_frozen_seed42/` and
`artifacts/runs/resnet18_frozen_split43/`.

### Equal-prior calibration for frozen ResNet-18

The shared rejection runner takes both heads and prototypes as inputs. Build the
class-mean prototypes, then run the same sweep used for CLIP.

```sh
uv run --extra ml --locked nndl-prototypes --config configs/prototypes_resnet18.toml
uv run --extra ml --locked nndl-prototypes --config configs/prototypes_resnet18_split43.toml
uv run --extra ml --locked nndl-rejection --config configs/rejection_resnet18.toml
uv run --extra ml --locked nndl-rejection --config configs/rejection_resnet18_split43.toml
```

The table uses `heads/balanced_argmax` for both encoders. This policy gives
familiar and novel subclasses equal total weight on the calibration split and
uses the highest final probability as the prediction. The trained heads are
reused unchanged. Mean gives equal weight to familiar accuracy and novel detection.

| Split | Frozen encoder | Familiar subclass accuracy | Novel subclass detection | Mean | Subclass cross-entropy |
|---|---|---:|---:|---:|---:|
| 42 | CLIP | 80.73% | 62.11% | 71.42% | 0.6550 |
| 42 | ResNet-18 | 78.39% | 67.08% | 72.73% | 0.6167 |
| 43 | CLIP | 82.02% | 76.79% | 79.41% | 0.4982 |
| 43 | ResNet-18 | 78.08% | 70.30% | 74.19% | 0.5756 |

For ResNet-18, equal-prior calibration improves mean accuracy on both splits and
raises cross-entropy on both. It recovers 317 correct familiar predictions on
split 43, where the empirical-prior rule rejected every image. The encoder ranking
by mean accuracy flips between splits. These are exploratory comparisons on the
same previously inspected splits.

The local sweep outputs are in `artifacts/runs/resnet18_rejection_seed42/` and
`artifacts/runs/resnet18_rejection_split43/`.

## Hierarchical mean prototypes

```sh
uv run --extra ml --locked nndl-prototypes --config configs/prototypes.toml
```

This implements the proposal's simple training-feature averages, not a
reproduction of the learned prototype architectures in its related work.
Image vectors are normalized, averaged per superclass/subclass, and the means
are normalized again. Every mean uses training images only. Superclass means
weight each training image equally, rather than weighting subclasses equally.

Prediction first chooses the superclass with the highest cosine similarity,
then compares subclass prototypes only within that superclass. This hard routing
prevents incompatible superclass/subclass predictions, but a wrong superclass
can exclude the correct subclass. Cosine similarities become known-class
probabilities through softmax; separate temperatures are selected from the
configured grid using known-label validation cross-entropy. These are separate
level-wise distributions with hard routing, not a joint hierarchical probability model.

Novelty uses cosine distance from the nearest permitted subclass prototype.
The same monotone logistic calibration family used for the heads turns that
distance into novel probability and distributes the remaining mass over known
subclasses. This makes the novelty score, rather than a different calibration
family, the main distinction. Superclass rejection is still disabled in this
subclass-only experiment. Evaluation labels are first read after prototypes,
temperatures, and novelty calibration are fixed.

Paths, output filenames, device, batch size, temperature candidates, and
calibration settings are configurable. Outputs include a reloadable CPU
`prototypes.pt` checkpoint, temperature search, calibration, predictions, metrics,
and provenance. Run directories cannot be silently replaced. The confidence
baseline's existing artifacts remain unchanged.

### First comparison on the same split

Both methods use identical frozen features and identical training, validation,
and evaluation manifests (verified by hashes). Prototype temperatures selected
on validation were 0.01 at both levels.

| Metric | Linear heads + confidence novelty | Hierarchical prototypes + distance novelty |
|---|---:|---:|
| Superclass accuracy | 99.79% | 99.58% |
| Known-subclass accuracy before novelty rejection | 94.53% | 90.10% |
| Known-subclass accuracy after rejection | 62.50% | 8.59% |
| Novel-subclass accuracy | 78.95% | 99.90% |
| Overall subclass accuracy | 74.53% | 75.37% |
| Mean of known and novel subclass accuracies | 70.72% | 54.25% |
| Overall subclass cross-entropy | 0.5488 | 0.5712 |

The prototype detector rejects too many known images. Its slightly higher
overall accuracy reflects this split's 73.13% novel prevalence and does not
indicate a better known/novel balance. Always predicting novel would itself
achieve 73.13% overall accuracy on this split. Both methods' novelty mappings
were fitted on validation data with 76.50% novel prevalence. No settings were
adjusted after inspecting these evaluation results. This single-split finding
needs confirmation on further prespecified splits.

## Rejection policy experiments

```sh
uv run --extra ml --locked nndl-rejection --config configs/rejection.toml
```

This runner loads the saved heads and prototypes without retraining them. It
checks feature and split hashes against both source runs. For each source it
compares four prespecified policies:

- `original_argmax`: the original validation-fitted novelty probabilities.
- `balanced_argmax`: refit the novelty mapping with known and novel examples
  weighted to the configured prior (0.5 by default), then choose probability argmax.
- `keep_known`: a direct score cutoff retaining at least 95% of known validation
  images (configurable). Tied scores are kept together. This is acceptance, not
  correct classification; accepted images can still get the wrong subclass.
- `balanced_cutoff`: select the cutoff maximizing the mean of correctly classified
  known images and correctly rejected novel images. Ties prefer higher known
  accuracy, then higher known acceptance.

Cutoffs use `1 - max softmax` for heads and cosine distance to the nearest
permitted subclass prototype for prototypes. All cutoff search and probability
fitting use validation data only. The validation-selected source/policy is fixed
and saved before evaluation targets are read. The entire validation sweep is
saved, including the reject-all endpoint without nonfinite JSON numbers.

Hard-cutoff policies output explicit predicted class IDs alongside probability
vectors. Their accuracy uses the explicit decisions; their cross-entropy uses
the same balanced-prior probability vectors as `balanced_argmax`. Moving a
cutoff therefore does not change cross-entropy. This separates the rejection
decision from probability estimation instead of manufacturing probabilities to
force a particular argmax. Reports label both sources. To reproduce a hard-cutoff
report through `nndl-evaluate`, set `use_explicit_decisions = true` in its
configuration. The default remains probability argmax for existing experiments.
The official competition's treatment of decisions/probabilities still needs
confirmation before submission.

Equal-prior weighting is an operating assumption, not a claim that half of future
images will be novel. It improves the balance of group influence during fitting
but can worsen cross-entropy on the actual evaluation mixture. Threshold policies
share its probability estimates; only the decision changes. This experiment
reuses a previously inspected split and is exploratory. Confirm chosen rules on
additional prespecified class splits before claiming general improvements.

### Rejection comparison on seed 42

Validation selected `heads/balanced_cutoff` using mean known/novel accuracy,
with conservative tie-breaking. No evaluation result was used to choose that policy.

| Source and policy | Known subclass accuracy | Novel accuracy | Mean of both | Overall accuracy | Cross-entropy |
|---|---:|---:|---:|---:|---:|
| Heads, original | 62.50% | 78.95% | 70.72% | 74.53% | 0.5488 |
| Heads, equal-prior mapping | 80.73% | 62.11% | 71.42% | 67.11% | 0.6550 |
| Heads, 95% validation acceptance cutoff | 90.36% | 39.81% | 65.09% | 53.39% | 0.6550 |
| Heads, equal-group accuracy cutoff | 73.44% | 69.95% | 71.69% | 70.89% | 0.6550 |
| Prototypes, original | 8.59% | 99.90% | 54.25% | 75.37% | 0.5712 |
| Prototypes, equal-prior mapping | 61.46% | 89.95% | 75.71% | 82.30% | 0.6455 |
| Prototypes, 95% validation acceptance cutoff | 87.50% | 30.72% | 59.11% | 45.98% | 0.6455 |
| Prototypes, equal-group accuracy cutoff | 64.84% | 75.12% | 69.98% | 72.36% | 0.6455 |

The prototype equal-prior mapping shows the largest observed improvement in
known/novel balance on evaluation, but it was not the policy selected by
validation. The validation-selected heads cutoff improves that balance only
modestly (70.72% to 71.69%) while trading novel detection for known accuracy.
Every new probability mapping has worse evaluation cross-entropy than its
original mapping. There is no across-the-board winner. Full outputs are under
`artifacts/runs/rejection_seed42/`; previous runs remain unchanged.

### Repeat on class split 43

The second run changes the class split seed from 42 to 43. Training initialization
and shuffling seed remain 42, and all model, optimizer, temperature-grid,
calibration, rejection, and selection settings remain unchanged. Heads are
trained from scratch and prototypes are rebuilt using the new training images.
Frozen features are reused because no task-specific fitting occurred in the encoder.

```sh
uv run --extra ml --locked nndl-split --config configs/splits_seed43.toml
uv run --extra ml --locked nndl-train-heads --config configs/train_heads_split43.toml
uv run --extra ml --locked nndl-prototypes --config configs/prototypes_split43.toml
uv run --extra ml --locked nndl-rejection --config configs/rejection_split43.toml
```

Split 43 has 3,382 training images, 1,453 validation images (406 known, 1,047
novel), and 1,453 evaluation images with the same known/novel counts. There are
still 57 training subclasses and 15 distinct unknown subclasses each for
validation and evaluation. Only two of its novel evaluation subclasses overlap
the first split's novel evaluation subclasses. The datasets still share images
across runs, so these are overlapping resplits rather than independent test sets.

The linear heads selected epoch 98 using validation loss. Prototype temperatures
were again 0.01 at both levels. All rejection policies were fixed on this split's
validation set before reading its evaluation targets. Validation selected
`prototypes/balanced_argmax`; this is different from the first split's choice.

| Source and policy, split 43 | Known accuracy | Novel accuracy | Mean of both | Cross-entropy |
|---|---:|---:|---:|---:|
| Heads, original | 0.00% | 100.00% | 50.00% | 0.4756 |
| Heads, equal-prior mapping | 82.02% | 76.79% | 79.41% | 0.4982 |
| Heads, 95% validation acceptance cutoff | 93.60% | 44.41% | 69.00% | 0.4982 |
| Heads, equal-group accuracy cutoff | 70.69% | 87.39% | 79.04% | 0.4982 |
| Prototypes, original | 20.20% | 98.95% | 59.57% | 0.6116 |
| Prototypes, equal-prior mapping | 64.29% | 84.62% | 74.45% | 0.6838 |
| Prototypes, 95% validation acceptance cutoff | 88.18% | 27.98% | 58.08% | 0.6838 |
| Prototypes, equal-group accuracy cutoff | 58.87% | 72.40% | 65.63% | 0.6838 |

Equal-prior mappings improve the mean of known and novel accuracy for both
classifiers on both splits. Their two-split means are 75.41% for heads and
75.08% for prototypes, versus 60.36% and 56.91% for their original mappings.
Probability cross-entropy worsens on both splits. Validation-selected methods
and relative method rankings vary across splits; these two runs do not justify
declaring one classifier the winner. The second rejection run's full outputs are
under `artifacts/runs/rejection_split43/`; first-split artifacts remain unchanged.

## Superclass novelty experiments

```sh
uv run --extra ml --locked nndl-superclass --config configs/superclass_experiments.toml
```

This runs both methods in three folds, withholding bird, dog, or reptile entirely
from task-specific training and validation. Each method retains two known
superclasses and 38 known subclasses. Within those two superclasses, five
subclasses each are reserved for validation novelty and five different ones
for evaluation novelty. Held-out-superclass images have novel targets at both
levels and appear in evaluation only.

Heads are retrained from scratch using the existing head-training settings.
Prototypes are rebuilt from each fold's training features; their temperature
grid comes from the existing prototype configuration. The superclass experiment's
`inference.device` controls the single shared device; inference batch size is
also controlled there. Subclass probability mapping uses the configured
equal-prior calibration, and both methods route subclasses through the chosen
known superclass. Rejecting a superclass forces a novel subclass decision.

With only three superclasses, no distinct unknown superclass is available for
validation while retaining two known superclasses. The superclass rejection
cutoff therefore retains at least 95% of known validation examples, including
unknown subclasses from those familiar superclasses. No unknown-superclass
labels or images select the cutoff. Both methods' cutoffs are fixed before
that fold's evaluation targets are read.

Superclass probabilities use fixed sigmoid smoothing around this known-only
cutoff. Width is the known-validation score standard deviation times the
configured multiplier, bounded by a minimum width. These are heuristic novelty
scores, not probabilities calibrated on unknown superclasses. The subclass
novel mass includes superclass novel mass, so its cross-entropy also inherits
that probability uncertainty. Explicit hierarchical decisions determine accuracy;
the saved probability vectors determine cross-entropy. A counterpart with
superclass rejection disabled is saved for each method. Do not present the
heuristic CE values as evidence of verified unknown-superclass calibration.

The single experiment configuration controls fold configuration paths, methods,
source model configurations, inference, calibration, gate settings, and output
names. All output directories are immutable. Checkpoints, calibration, history,
predictions, metrics, and provenance are stored per `fold/method`; the root
contains the summary and experiment metadata.

### Results on the three folds

| Held-out superclass | Method | Known superclass accuracy | Novel superclass detection | Superclass CE |
|---|---|---:|---:|---:|
| Bird | Heads | 93.74% | 99.35% | 0.3252 |
| Bird | Prototypes | 93.65% | 99.84% | 0.1485 |
| Dog | Heads | 92.82% | 98.61% | 0.3858 |
| Dog | Prototypes | 87.49% | 99.95% | 0.1921 |
| Reptile | Heads | 97.03% | 95.92% | 0.2769 |
| Reptile | Prototypes | 90.49% | 91.89% | 0.3643 |

Unweighted means across the three folds: heads retain 94.53% known-superclass
accuracy and detect 97.96% novel superclasses; prototypes achieve 90.54% and
97.23%. These folds overlap and are not independent test sets. Both methods
have zero hard-decision hierarchy violations. Unknown-superclass detection is
stronger here than fine subclass rejection, which remains variable. Full
superclass/subclass accuracy and CE, seen/novel breakdowns, separate novelty
cases, and rejection-disabled comparisons are saved under
`artifacts/runs/superclass_seed42/`. No leaderboard claim follows from these
different local evaluation distributions.

### Frozen ResNet-18 on the same superclass folds

```sh
uv run --extra ml --locked nndl-superclass --config configs/superclass_experiments_resnet18.toml
```

Both methods use the same folds and rejection settings as CLIP. The coarse
cutoff is fitted separately for each encoder and fold to retain at least 95%
of familiar superclass examples in validation.

| Held-out superclass | Method | Known superclass accuracy | Novel superclass detection | Superclass CE |
|---|---|---:|---:|---:|
| Bird | Heads | 91.97% | 91.46% | 0.3668 |
| Bird | Prototypes | 88.33% | 76.86% | 0.4154 |
| Dog | Heads | 94.23% | 73.37% | 0.4257 |
| Dog | Prototypes | 94.12% | 96.02% | 0.2435 |
| Reptile | Heads | 99.41% | 12.83% | 1.4184 |
| Reptile | Prototypes | 97.62% | 45.62% | 0.6541 |

ResNet heads average 95.20% familiar superclass accuracy and 59.22% novel
superclass detection across the three folds. ResNet prototypes average 93.36%
and 72.84%. The largest gap from CLIP is in the reptile fold. ResNet heads
flagged 302 of 2,354 held-out reptiles as novel and assigned 1,981 to bird.
CLIP heads detected 95.92% of novel reptiles under the same fold protocol.
The averages give each fold equal weight. Full results are saved locally in
`artifacts/runs/superclass_resnet18_seed42/`.

## Requirements checkpoint (December 4)

Reviewed against `project_handout.pdf`, the competition instructions, and our
proposal. This is the predefined transfer-learning project: the course emphasizes
method comparisons and analysis, rather than leaderboard rank alone. The
competition also asks us to improve novelty performance relative to its baseline;
our local results do not establish that without the same test/evaluation setup.

| Course/competition requirement | Current state | Remaining work |
|---|---|---|
| Predict superclass and subclass, including novel at each level | Local subclass experiments and all three superclass novelty folds completed | Final selected model and all-class test inference/export |
| Compare more than one model/method version and analyze trade-offs | Linear heads, hierarchical prototypes, and rejection variants on two splits | Consolidate comparisons and representative errors |
| Accuracy and categorical cross-entropy at both levels; seen/novel breakdowns | All local cases reported, including superclass novelty | Improve/qualify unknown-superclass probability estimates; retain probability/decision distinction |
| Compare with the provided CLIP baseline | Baseline table inspected; supplied download contains a CNN demo | Obtain baseline implementation or clearly label a reimplementation; official scores are not directly comparable with local splits |
| Reproducible experiment code | Configurations, locked dependencies, cached-input checks, tests, and saved provenance | Final reproduction commands and selected-model inference/export |
| NeurIPS-format PDF, recommended 4–6 pages plus references | Proposal and documented local experiments | Write final methods/results/discussion, figures, references, team contributions |
| Algorithm box, model equations, or formal statement for full technical-quality marks | Methods implemented | Include model/rejection equations or an algorithm box in the report |
| Final submission | Deadline in handout: December 14, 2026, 2 p.m. | Confirm prediction schema/filename mismatch; package code and report for submission |

Separate proposal commitments still outstanding: ResNet-18 comparison, final
selection and retraining on all available training classes. The first frozen
versus partially fine-tuned CLIP comparison is now implemented (see below). Additional unfreezing and simulated-unknown training
were optional. Stop expanding the rejection search now; prioritize superclass
coverage (now evaluated locally), the encoder comparison, and the report. The
initial fine-tuning results remain exploratory. No claim of beating the course
baseline or completing all deliverables is warranted yet.

## Next milestones

1. Completed: inspect data layout and CNN demo; audit class counts and label mapping.
2. Completed: deterministic subclass splits and three superclass novelty folds.
3. Completed: shared local probability evaluation; official submission schema pending.
4. Completed first frozen CLIP linear-head run; obtain the supplied CLIP baseline for comparison.
5. Frozen CLIP confidence/prototype and superclass rejection comparisons completed.
   Final-block fine-tuning is implemented; next: ResNet-18 and consolidate encoder comparisons.
6. Repeat main comparisons, analyze failures, and prepare the report and reproducible code.

Do not select thresholds on final evaluation classes or use leaderboard results
as a substitute for local validation. Novel means absent from task-specific
training, not necessarily absent from pretraining.

## Decisions pending data inspection

- Obtain CLIP baseline source; clarify the example/test filename mismatch and probability submission schema.
- Training uses the local Mac GPU via automatic device selection; budget the encoder comparisons.
- Subclass split counts/fractions are provisional and configurable; freeze them before comparing methods.
- Superclass novelty probability limitation: known-only cutoffs are evaluated, but unknown-superclass posterior calibration remains unsupported by validation positives.
- How calibration transfers after retraining on all available classes.

The final deliverables are a 4–6 page NeurIPS-style PDF plus references,
reproducible code, and explicit team contributions. The handout gives the final
deadline as December 14, 2026 at 2 p.m.


## CLIP final-block fine-tuning

```sh
uv sync --extra ml --locked
uv run --extra ml --locked nndl-finetune --config configs/finetune_clip.toml
```

This starts from the existing, verified frozen-head checkpoint and pinned CLIP
weights. The final vision transformer block (7,087,872 parameters) and both
classifier heads are trainable; the other 11 blocks, layer norms outside the
block, and visual projection remain frozen. Features are unit-normalized as in
the original baseline. There is no random image augmentation in this first
comparison. It is a warm-start comparison, not training both models from scratch.

Paths and output names come from configuration; the baseline configuration supplies
split paths, label IDs, seed, automatic device selection, loss weights, and
calibration optimizer settings. The fine-tuning configuration sets the new output
directory, encoder/head learning rates, batch size, epoch limit, patience, and
assumed novel prior. Pretrained weights must already exist in the configured
Hugging Face cache; training performs no model downloads.

To avoid repeating frozen computation, prefix tokens are computed once per
partition and held in CPU memory (about 0.9 GiB across this split).
Only minibatches move to the selected CUDA/MPS/CPU device. This shortcut is valid
because prefix weights and preprocessing never change; a test checks equivalence
to the full encoder and verifies only the final block changes during optimization.
These tokens are temporary and never reused as a fine-tuned feature cache.

Checkpoint selection uses the same known-label validation loss as the frozen
baseline. Epoch zero is a candidate: if fine-tuning never improves validation loss,
the frozen model is retained. Both frozen and fine-tuned models fit their own
max-softmax novelty mapping using the same validation partition and configured
50% assumed novel prior. Neither threshold nor learning rate is chosen using
evaluation results. Evaluation labels are first loaded after checkpoint selection
and both mappings are fixed. These previously inspected splits remain exploratory.

The run saves a full CPU encoder checkpoint plus classifier heads, label order,
novelty parameters, training history, provenance, and frozen/fine-tuned evaluation
predictions and metrics. The closed-set fine-tuned report is also saved. Superclass
novelty is disabled in this subclass-only comparison. Outputs are published as a
new directory atomically; existing runs are never overwritten.


### First fine-tuning results (December 5)

Both experiments ran locally on MPS, with the same settings across splits.
All percentages below are evaluation results; model selection used validation
only. Each frozen counterpart is recalibrated using the identical 50% assumed
novel prior, matching the earlier balanced-argmax rejection baseline.

| Class split | Encoder | Familiar subclass accuracy | Unfamiliar subclass detection | Mean of those two | Subclass cross-entropy |
|---|---|---:|---:|---:|---:|
| 42 | Frozen | 80.73% | 62.11% | 71.42% | 0.6550 |
| 42 | Last block fine-tuned | 85.68% | 53.11% | 69.39% | 0.6582 |
| 43 | Frozen | 82.02% | 76.79% | 79.41% | 0.4982 |
| 43 | Last block fine-tuned | 88.42% | 61.89% | 75.16% | 0.5647 |

Validation selected fine-tuning epoch 1 on split 42 and epoch 3 on split 43;
patience stopped training after epochs 4 and 6, respectively. Fine-tuning improves
familiar-class recognition but worsens unfamiliar-class detection on both splits.
Mean known/novel accuracy across the two splits falls from 75.41% to 72.28%,
and subclass cross-entropy worsens on both. This first fine-tuning recipe does not
improve the overall trade-off, so it does not replace the frozen baseline.

Superclass accuracy remains 99.86% on both fine-tuned evaluations. Independent
heads produce one hierarchy violation on split 42 and zero on split 43 (frozen:
zero on both). Without novelty rejection, familiar subclass accuracy is 95.57%
and 95.32%, respectively; unknown subclass probability is then zero, so the large
closed-set cross-entropies use the evaluator's documented epsilon clamp.

The current checkpoint criterion optimizes known-label validation loss rather
than novelty detection. A useful next comparison is to predefine a validation
criterion that considers both recognition and rejection, keeping evaluation
labels out of checkpoint/threshold selection. Do not choose a recipe by these
already inspected evaluation scores. ResNet-18 remains a separate proposal task.

All six saved prediction/report pairs reproduce exactly. CPU checkpoint reloads
are checked against saved MPS predictions, and encoder changes are checked to be
confined to the final block. The offline tiny-model integration test covers the
whole run, including output protection and checkpoint loading; separate tests
verify prefix equivalence, parameter freezing, and restoring epoch zero when
validation does not improve. The full suite currently passes 57 tests.

Detailed ignored artifacts: `artifacts/runs/clip_last_block_seed42/` and
`artifacts/runs/clip_last_block_split43/`. The tracked configurations and this
table preserve the experiment recipe and aggregate results.


### Validation selection for recognition and rejection

The follow-up keeps the training settings and frozen starting checkpoints fixed,
but selects checkpoints by the mean of known subclass classification accuracy and
novel subclass rejection on validation. Each candidate, including frozen epoch
zero, gets its own max-softmax calibrator fit with the same configured 50% assumed
novel prior. Accuracy uses probability argmax, matching the saved prediction
format; this experiment does not introduce a separate hard cutoff.

```sh
uv run --extra ml --locked nndl-finetune --config configs/finetune_clip_balanced.toml
uv run --extra ml --locked nndl-finetune --config configs/finetune_clip_balanced_split43.toml
```

The optional `[selection]` section accepts `criterion = "balanced_accuracy"` or
`"known_loss"` (the default, preserving the initial configurations). Balanced
accuracy ties are broken by lower known-label validation loss; exact ties keep the
earlier checkpoint. Patience uses this same ordering. Evaluation split targets
are not loaded until selection and both final novelty calibrators are fixed.
History records each candidate's validation recognition, rejection, and loss.

Reusing validation to fit calibration and select a checkpoint can be optimistic;
these two previously inspected evaluation splits remain exploratory. This changes
only the CLIP fine-tuning runner and adds distinct run configurations/directories.
The frozen-feature and classifier pipeline used for the ResNet-18 baseline is
unchanged.


Both balanced-selection runs chose **epoch zero**, retaining frozen CLIP. The
validation scores below are the average of known subclass accuracy and novel
subclass detection, in percent; these are not evaluation scores.

| Class split | Frozen epoch 0 | Fine-tuned epoch 1 | Epoch 2 | Epoch 3 | Selected |
|---|---:|---:|---:|---:|---|
| 42 | 76.89 | 74.93 | 74.31 | 73.12 | Frozen |
| 43 | 69.27 | 68.46 | 67.93 | 66.86 | Frozen |

Patience stopped both runs after three non-improving epochs. Because epoch zero
was selected, final evaluation predictions exactly match their frozen counterparts:
known/novel accuracies 80.73%/62.11% on split 42 and 82.02%/76.79% on split 43.
Selection did not use those evaluation scores. The original loss-based comparison
and this selection experiment therefore support retaining the frozen model under
this particular training recipe. They do not show that every fine-tuning recipe
will fail or that this holds for other datasets.

All six new prediction/report pairs reproduce exactly. Loaded checkpoints retain
the original frozen encoder and head weights when epoch zero wins. The 59-test
suite covers the new selection rule, tie handling, accuracy weighting, invalid
configuration, and complete offline runs under both selection criteria. New run
artifacts live in `artifacts/runs/clip_last_block_balanced_seed42/` and
`artifacts/runs/clip_last_block_balanced_split43/`, separate from earlier runs.


### Conservative fine-tuning recipe

The next predefined comparison reduces both learning rates by a factor of ten:
encoder `1e-6`, heads `1e-4`. All other settings, including the frozen starting
checkpoints, class splits, 50% assumed novel prior, balanced validation selection,
10-epoch cap, and three-epoch patience, remain unchanged. This tests a smaller-step
recipe, not either learning rate in isolation. Evaluation labels are not used to
choose a checkpoint or tune a cutoff. Because previous evaluation results motivated
this follow-up, it remains exploratory even with validation-only selection.

```sh
uv run --extra ml --locked nndl-finetune --config configs/finetune_clip_conservative.toml
uv run --extra ml --locked nndl-finetune --config configs/finetune_clip_conservative_split43.toml
```

This uses the same tested runner and creates separate output directories. No
shared frozen-feature or ResNet baseline code changes are needed.


The smaller-step recipe retained epoch zero on split 42. On split 43 it selected
epoch 1: balanced validation accuracy rose only from 69.266% to 69.379%.

| Class split | Selected epoch | Familiar evaluation accuracy | Unfamiliar evaluation detection | Mean | Subclass cross-entropy |
|---|---:|---:|---:|---:|---:|
| 42, frozen comparator | 0 | 80.73% | 62.11% | 71.42% | 0.6550 |
| 42, conservative selection | 0 | 80.73% | 62.11% | 71.42% | 0.6550 |
| 43, frozen comparator | 0 | 82.02% | 76.79% | 79.41% | 0.4982 |
| 43, conservative selection | 1 | 84.24% | 74.21% | 79.22% | 0.5084 |

The second split's small validation gain did not translate into a better evaluation
balance or cross-entropy. It improved familiar accuracy by 2.22 percentage points
and reduced unfamiliar detection by 2.58 points. These are small, exploratory
differences with no uncertainty estimate; they do not establish a statistically
meaningful difference. This additional recipe provides no evidence to replace
frozen CLIP. Stop expanding the learning-rate search for now; preserve these
negative results for the report and prioritize the remaining encoder comparison,
official baseline/submission clarification, and final deliverables.

The six new reports are recomputed from saved predictions, selected epochs are
checked against validation history, and checkpoints are reloaded on CPU and
compared with saved MPS predictions. Only the final block may differ from the
pretrained encoder. This follow-up adds configurations and results; it does not
change the training runner or dependencies.


## ResNet-18 final-block fine-tuning

```sh
uv run --extra ml --locked nndl-finetune --config configs/finetune_resnet18_balanced.toml
uv run --extra ml --locked nndl-finetune --config configs/finetune_resnet18_balanced_split43.toml
```

The runs start from the verified frozen heads. They update the last ResNet
residual block and both heads while keeping BatchNorm running statistics fixed.
The prefix activations are cached in memory, and the reconstructed epoch-zero
features are checked against the frozen cache before training. The runs use the
same optimizer settings, epoch limit, patience, and balanced validation selection
as the first CLIP balanced-selection recipe. Both use equal-prior calibration.

| Split | Checkpoint | Familiar subclass accuracy | Novel subclass detection | Mean | Subclass cross-entropy |
|---|---|---:|---:|---:|---:|
| 42 | Frozen | 78.39% | 67.08% | 72.73% | 0.6167 |
| 42 | Selected epoch 2 | 83.07% | 61.82% | 72.45% | 0.6108 |
| 43 | Selected epoch 0 (frozen) | 78.08% | 70.30% | 74.19% | 0.5756 |

On split 42, mean validation accuracy rose from 76.09% to 76.25%. The selected
checkpoint improved familiar recognition and slightly lowered cross-entropy
on evaluation, while novel detection and mean accuracy fell. On split 43,
validation retained the frozen checkpoint. These two runs give mixed results
for final-block adaptation.

The local MPS runs are in `artifacts/runs/resnet18_last_block_balanced_seed42/`
and `artifacts/runs/resnet18_last_block_balanced_split43/`.

### ResNet-18 familiar-loss and smaller-step recipes

These runs match the other two CLIP fine-tuning recipes. Familiar-loss
selection changes the checkpoint rule at the original learning rates. The
smaller-step recipe keeps balanced selection and reduces both learning rates
tenfold. Each run starts from the same frozen ResNet-18 heads for its split.

```sh
uv run --extra ml --locked nndl-finetune --config configs/finetune_resnet18.toml
uv run --extra ml --locked nndl-finetune --config configs/finetune_resnet18_split43.toml
uv run --extra ml --locked nndl-finetune --config configs/finetune_resnet18_conservative.toml
uv run --extra ml --locked nndl-finetune --config configs/finetune_resnet18_conservative_split43.toml
```

| Split | Recipe | Selected epoch | Familiar accuracy | Novel detection | Mean | Subclass cross-entropy |
|---|---|---:|---:|---:|---:|---:|
| 42 | Familiar loss | 5 | 84.64% | 60.86% | 72.75% | 0.6034 |
| 43 | Familiar loss | 5 | 84.24% | 61.22% | 72.73% | 0.5896 |
| 42 | Smaller steps | 3 | 80.99% | 66.03% | 73.51% | 0.6101 |
| 43 | Smaller steps | 2 | 78.82% | 69.34% | 74.08% | 0.5771 |

Familiar-loss selection improves familiar accuracy and reduces novel
detection on both splits. Smaller steps improve the mean on split 42
(72.73% to 73.51%) and slightly reduce it on split 43 (74.19% to 74.08%).
The outputs are in the run directories specified in the four configs.

## Report and submission work

The report in `report/main.tex` covers the local study and the v4 and v5
leaderboard results. Both submissions used hard labels. Build the PDF
without data or model artifacts using the tracked tables.

```sh
make -C report pdf
```

Output: `output/pdf/report.pdf` (ignored). Requires a LaTeX installation with
`pdflatex`. `LATEX`, `OUTPUT_DIR`, `SOURCE`, and `JOBNAME` are configurable Make variables. To refresh
tables from local run artifacts:

```sh
make -C report tables
```

`report/experiments.toml` configures input metric/metadata paths, display labels,
split labels, and output filenames. The standard-library collector checks finite
metrics and counts, computes displayed averages, escapes LaTeX labels, and saves
SHA-256 provenance. Aggregate tables and provenance are tracked; predictions,
weights, raw images, and compiled PDFs remain excluded. Rebuild after refreshing.

The course-hosted style URL returned HTTP 401 on December 5. The report uses the
unmodified [official NeurIPS 2026 template archive](https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip)
with named authors and the Preprint footer suppressed in the report source;
its source and checksums are in `report/template_provenance.json`.
Confirm equivalence to the course-hosted style before final submission.

Open questions are the official CLIP baseline implementation, the
probability submission schema, and the 1,197 extra filenames in the example.

Suggested clarification to course staff (draft only; not sent):
"Our downloaded test archive contains 11,180 images, but the example predictions
list 12,377 filenames (1,197 are absent from the archive). Is there an updated
archive or authoritative filename list? For categorical cross-entropy, what are
the required probability columns and class ordering at each label level? Where
can we obtain the CLIP/B-32 baseline implementation and current leaderboard link?"


## Final CLIP augmentation comparison (December 7)

Pulled Emma's published ResNet work through commit `054aa02`. Her configurations
use the same subclass splits and equal-prior calibration settings. Her detailed
run artifacts remain Git-ignored on her machine; the pulled README/report contain
her aggregate results. We reuse her `conservative_v1` image generator without
changing its recipe: one horizontal flip, one small resized crop, and one mild
brightness/contrast view per eligible training source. The union contains 4,981
sources and 14,943 saved views, but each split's loader admits only that split's
training sources. A source can be training in one split and held out in the other;
its variants must never enter the latter split's training.

```sh
uv sync --extra ml --locked
uv run --extra ml --locked nndl-augment --config configs/augmentation.toml
uv run --extra ml --locked nndl-features --config configs/features_clip_augmented.toml
uv run --extra ml --locked nndl-train-heads --config configs/train_heads_clip_control.toml
uv run --extra ml --locked nndl-train-heads --config configs/train_heads_clip_control_split43.toml
uv run --extra ml --locked nndl-train-heads --config configs/train_heads_clip_augmented.toml
uv run --extra ml --locked nndl-train-heads --config configs/train_heads_clip_augmented_split43.toml
uv run --extra ml --locked nndl-finetune --config configs/finetune_clip_augmented.toml
uv run --extra ml --locked nndl-finetune --config configs/finetune_clip_augmented_split43.toml
```

Frozen-head controls and augmented runs share initialization, shuffle order,
optimizer, checkpoint criterion, and 50% assumed novel prior. The fresh controls
reproduce the earlier balanced-argmax baseline accuracies (CE differs by less than
`1e-6`). Every original training image contributes exactly one view per epoch:
50% original, otherwise uniformly one of the three saved variants. Sampling uses
its own seeded generator, leaving the shuffle sequence unchanged. Both heads use
the same sampled view. This matches Emma's frozen ResNet augmentation experiment.

The final-block comparison starts from the same original-only frozen heads as
`finetune_clip_balanced*.toml`, retaining its learning rates, patience, and balanced
validation criterion. It changes only training views, not the starting checkpoint.
For memory efficiency, only the selected transformed views are passed through the
frozen prefix each epoch; their activations replace the corresponding original
training activations. The original and augmented view sampler is shared with the
frozen-head runner. Calibration and evaluation continue to use original images.
No new probability cutoff or hyperparameter is chosen using evaluation scores.

The optional fine-tuning `[augmentation]` section has the same validated schema as
frozen training: `features_config`, `index`, and `probability`. Checks link view
indexes to the exact training manifest, original image hashes, encoder settings,
and saved-image hashes. Metadata records the augmentation index, recipe provenance,
sampling seed, and probability. Tiny-model integration tests exercise the full
augmented run, and view-sampling tests verify agreement with the frozen-head
sampler and protect original activations from modification.

| Split | Training setup | Familiar accuracy | Novel detection | Mean | Subclass CE |
|---|---|---:|---:|---:|---:|
| 42 | Frozen, original | 80.73% | 62.11% | 71.42% | 0.6550 |
| 42 | Frozen, augmented | 80.21% | 63.25% | 71.73% | 0.6487 |
| 42 | Augmented final block (selected frozen) | 80.73% | 62.11% | 71.42% | 0.6550 |
| 43 | Frozen, original | 82.02% | 76.79% | 79.41% | 0.4982 |
| 43 | Frozen, augmented | 81.28% | 76.41% | 78.84% | 0.4954 |
| 43 | Augmented final block (selected frozen) | 82.02% | 76.79% | 79.41% | 0.4982 |

Frozen-head augmentation changes balanced recognition/rejection accuracy by +0.31
percentage points on split 42 and -0.56 on split 43. Cross-entropy decreases
slightly on both. These are small, mixed exploratory effects, not a reliable
accuracy gain. Both augmented final-block runs select epoch zero using validation,
so their selected evaluation predictions exactly match the frozen counterparts.
This does not claim that every discarded fine-tuned candidate has the same scores.

The comparison remains one training seed on two overlapping, previously inspected
class splits. We stop the augmentation search after this predefined recipe. The
result complements Emma's similarly small frozen-ResNet effects and supports
reporting the method's modest benefit and limitations without claiming a winner.

The new configurations and results are separate from all previous runs. Report
augmentation rows are configured in `report/experiments.toml` and generated with
source checksums; the collector still accepts the original three-table schema.

All 66 tests pass. Fourteen new saved prediction/report pairs reproduce exactly.
Frozen-head checkpoints reload on CPU with probability differences below `1e-6`
from MPS on the checked examples. Both selected augmented final-block checkpoints
reload with encoder and head weights exactly equal to their frozen starting
models, and their selected prediction files equal the frozen comparison files.
These checks verify saved outputs; they are not uncertainty estimates.


## Report finalized (December 7)

The report now presents the completed local experiments as an analysis of familiar
recognition, novel rejection, and probability quality. Drafting notes were removed,
related work now covers all five proposal references plus ResNet, the conclusion
and contribution statement are complete, and repeated text was condensed. Tables
retain the main comparisons; duplicate final-block augmentation rows were removed
because both selected frozen epoch zero, which is stated explicitly in the text.
The title now reflects both encoders. Source: `report/main.tex`; build command:
`make -C report pdf`; deliverable: `output/pdf/report.pdf` (ignored by Git).

The report distinguishes local evaluation evidence and the completed all-class
refit/internal export from the still-unavailable official competition evaluation.
The final-refit section now documents completed training, internal inference,
proxy-calibration transfer, and the unresolved test-file/schema issue. Earlier run details and all experiment configurations remain
available above and in the repository.


## Final all-class model and test inference

The final configuration is frozen CLIP with two linear heads, no augmentation,
and the existing AdamW settings. This is a pragmatic simple choice supported by
the lack of consistent adaptation gains, not an untouched-validation winner or
a claim that one method dominates every split. All 6,288 original labeled images
train the heads, covering all three superclasses and all 87 mapped subclasses.
The fixed 97-epoch budget is the mean of the original frozen-head selected epochs
(96 and 98). There is no early stopping or final-model validation set after refit;
training loss is not evidence of generalization.

```sh
uv sync --extra ml --locked
uv run --extra ml --locked nndl-final train --config configs/final_train.toml
uv run --extra ml --locked nndl-features --config configs/features_test.toml
uv run --extra ml --locked nndl-final predict --config configs/final_predict.toml
```

The original audit, feature cache, split manifests, and frozen-head proxy runs must
already exist (earlier reproduction commands above). Each new output directory
must not exist. The pretrained encoder is unchanged; the final checkpoint bundles
CPU head weights, label order and names, hierarchy, encoder identity, calibration,
and training-image hashes. All paths, filenames, device, training settings, proxy
source configurations, prior, and coarse acceptance are configurable.

Calibration transfer is explicit:

- Only the saved proxy models' calibration partitions fit rejection rules; their
  evaluation partitions and test labels are not read for this step.
- The two proxies contribute 3,087 prediction occurrences, 2,297 from subclasses
  absent from their respective proxy training sets. Overlapping images can occur
  twice under different proxy models; this is not an independent sample count.
- Known superclass argmax routes subclass logits through its children, consistently
  for proxy calibration and final inference. A monotone novelty map uses routed
  `1 - max-softmax`, with the same assumed 50% novel prior as our balanced runs.
- A coarse score cutoff retains at least 95% of proxy familiar-superclass examples.
  Deployment uses `score / (score + cutoff)` for heuristic novel mass: zero at
  ideal known confidence and 50% at a positive cutoff. This avoids the initial
  sigmoid smoother's excessive novel mass at score zero. The inherited cutoff,
  fine calibration, training settings, and hard decisions are unchanged by that
  probability-mapping correction. Earlier diagnostic outputs are preserved under
  directories suffixed `_initial_smoother`.
- This is a transfer assumption: 57 known subclasses per proxy become 87 in the
  final classifier. Final-head confidence distributions change. Neither the
  transferred fine mapping nor coarse probabilities are validated as posterior
  probabilities for the final model. No accuracy or cross-entropy is claimed for
  its unlabeled test predictions.

Final artifacts (all ignored by Git):

- `artifacts/runs/final_clip_all_classes/`: `heads.pt`, `history.json`,
  `calibration.json`, and `run_metadata.json`.
- `artifacts/features/clip_test/`: features for all 11,180 downloaded test images.
- `artifacts/predictions/final_clip_all_classes/`: `predictions.json` (explicit
  probability label order and hard labels), `predictions.csv` (the sample's three
  hard-label columns), `coverage.json`, and checksummed inference metadata.

Hard decisions obey the hierarchy: rejecting a superclass forces the subclass to
novel; an accepted known subclass belongs to the accepted superclass. Probability
vectors are finite, nonnegative, and normalized at each level. Explicit hierarchical
hard labels can differ from full probability argmax; the export records that
policy and the number of disagreements. The distributions are separate level
predictions, not a validated joint posterior over the taxonomy.

The internal export covers exactly the 11,180 available test images. All are in
the supplied example list, but 1,197 other example filenames have no downloaded
image. They are listed in `coverage.json` and receive no fabricated prediction.
The example only specifies hard-label columns, so this remains an internal export,
not an asserted official submission file for probability scoring.

New tests exercise full offline proxy fitting, all-class refit and reload, test
inference, label coverage, normalized probabilities, hierarchy constraints,
missing-file reporting, output protection, and corrupted-checkpoint rejection.
The coarse probability anchor has a regression test. All 70 tests pass.

## V5 combined subclass rejection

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

| Leaderboard version | Superclass accuracy | Familiar subclass accuracy | Novel subclass detection | Overall subclass accuracy | Equal-weight subclass mean |
|---|---:|---:|---:|---:|---:|
| V4 confidence | 96.69% | 78.97% | 94.79% | 91.42% | 86.88% |
| V5 combined | 96.69% | 89.48% | 92.54% | 91.89% | 91.01% |

### Reproduce the v5 runs

Use the audited original images and the requirements above. Generate the
feature caches, splits, and CLIP heads if they are absent. The original
split-42 and split-43 CLIP heads are also required for the v4 controls.

```sh
uv sync --extra ml --locked
uv run --extra ml --locked nndl-features --config configs/features.toml
uv run --extra ml --locked nndl-features --config configs/features_dinov2.toml

for seed in 44 45 46 47; do
  uv run --extra ml --locked nndl-split --config "configs/splits_seed${seed}.toml"
  uv run --extra ml --locked nndl-train-heads --config "configs/train_heads_split${seed}.toml"
done

uv run --extra ml --locked python -m nndl.v5 evaluate \
  --heads configs/train_heads.toml configs/train_heads_split43.toml configs/train_heads_split44.toml \
  --weights 0 --confidence-cutoffs 0.92 0.9927 --output artifacts/runs/v5/distance_only.json
uv run --extra ml --locked python -m nndl.v5 evaluate \
  --heads configs/train_heads_split45.toml configs/train_heads_split46.toml \
  --weights 0 0.25 0.5 0.75 --output artifacts/runs/v5/development.json
uv run --extra ml --locked python -m nndl.v5 evaluate \
  --heads configs/train_heads_split47.toml --weights 0.25 0.5 \
  --output artifacts/runs/v5/holdout47.json
```

Reproduce v4's training budget and superclass decisions, then fit and
export v5 using two distinct new output directories. The superclass CSV's
subclass labels are ignored. Its confidence cutoff is supplied for the v3
exporter's own subclass column.

```sh
uv run --extra ml --locked python -m nndl.fusion \
  --heads configs/train_heads.toml configs/train_heads_split43.toml \
  --dino configs/features_dinov2.toml --output artifacts/runs/v5/v4_controls.json
uv run --extra ml --locked python -m nndl.final_model train --config configs/final_train.toml
uv run --extra ml --locked nndl-features --config configs/features_test.toml
uv run --extra ml --locked nndl-features --config configs/features_dinov2_test.toml
uv run --extra ml --locked python -m nndl.knn_export \
  --train configs/final_train.toml --predict configs/final_predict.toml \
  --k 20 --minimum 0.92 --output artifacts/runs/v5/v3_parents.csv
uv run --extra ml --locked python -m nndl.v5 fit \
  --heads configs/train_heads_split45.toml configs/train_heads_split46.toml \
  --v4-results artifacts/runs/v5/v4_controls.json --output artifacts/runs/v5/model
uv run --extra ml --locked python -m nndl.v5 export \
  --model artifacts/runs/v5/model --parents artifacts/runs/v5/v3_parents.csv \
  --output artifacts/predictions/v5
```

`fit` uses only the training and calibration partitions of the two proxies.
The pooled cutoff was 0.833965 and matched the 1,966 of 2,148 novel cases
detected by the confidence rules. The final subclass head trains on all
6,288 labeled images across 87 subclasses for 96 epochs. As in v4, the
calibration transfers from models with 57 known subclasses to the all-class
head. The exported `submission.csv` follows the v4 filename order and covers
the 11,180 available test images. Coverage metadata lists the 1,197 extra
filenames in the sample. The commands save checkpoints, calibration, metrics,
and predictions in Git-ignored directories.
