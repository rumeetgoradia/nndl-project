# Animal classification and novelty detection

Research question: does adapting a pretrained encoder improve known-class
classification at the expense of detecting novel classes, and do hierarchical
prototypes change that trade-off?

## Current state

The dataset is downloaded and extracted under `data/raw/`. The supplied notebook
is a CNN demo, not the CLIP baseline described in the proposal. No models have
been trained yet.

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

## Next milestones

1. Completed: inspect data layout and CNN demo; audit class counts and label mapping.
2. Completed: deterministic subclass splits and three superclass novelty folds.
3. Completed: shared local probability evaluation; official submission schema pending.
4. Reproduce the supplied CLIP baseline on local splits.
5. Compare frozen and final-block-tuned CLIP/ResNet-18, each with softmax
   rejection and hierarchical prototypes.
6. Repeat main comparisons, analyze failures, and prepare the report and reproducible code.

Do not select thresholds on final evaluation classes or use leaderboard results
as a substitute for local validation. Novel means absent from task-specific
training, not necessarily absent from pretraining.

## Decisions pending data inspection

- Obtain CLIP baseline source; clarify the example/test filename mismatch and probability submission schema.
- Training hardware and budget.
- Subclass split counts/fractions are provisional and configurable; freeze them before comparing methods.
- Superclass novelty protocol: only three superclasses are available; rotate
  the held-out superclass and document limitations of unknown-class calibration.
- How calibration transfers after retraining on all available classes.

The final deliverables are a 4–6 page NeurIPS-style PDF plus references,
reproducible code, and explicit team contributions. The handout gives the final
deadline as December 14, 2026 at 2 p.m.
