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

This protocol measures novel subclasses within familiar superclasses. A separate
leave-one-superclass-out protocol is still needed for novel superclass detection.
The proportion of novel images in local splits is artificial; report it and
seen/novel metrics separately rather than assuming it matches the hidden test set.

## Next milestones

1. Completed: inspect data layout and CNN demo; audit class counts and label mapping.
2. Subclass split implementation available; add a superclass novelty protocol next.
3. Implement shared metrics using the official label order and probability format.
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
