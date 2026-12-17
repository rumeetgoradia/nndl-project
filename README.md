# Hierarchical animal classification and novelty detection

A model trained on birds, dogs and reptiles needs to recognize two kinds of
unfamiliar animals. A dog from an unseen breed should still be labeled a dog.
A cat should be marked unfamiliar at both levels.

We trained on 6,288 images across 87 subclasses and evaluated on 11,180
unlabeled test images through the Columbia COMS 4776 course leaderboard.

| Model | Superclass accuracy | Familiar subclass accuracy | Novel subclass detection | Overall subclass accuracy |
|---|---:|---:|---:|---:|
| V1 · CLIP confidence | 87.05% | 76.74% | 78.37% | 78.02% |
| V3 · CLIP with nearest neighbors | 96.69% | 71.14% | 86.90% | 83.55% |
| V4 · CLIP + DINOv2 | 96.69% | 78.97% | 94.79% | 91.42% |
| V5 · Confidence + subclass similarity | 96.69% | 89.48% | 92.54% | 91.89% |

V5 recognized more familiar subclasses than V4, at the cost of accepting
more unfamiliar animals. V4 caught the largest share of novel subclasses.

## How the final model works

1. A linear classifier uses CLIP image features to predict bird, dog or
   reptile. If the 20th closest training image is too far away, the model
   marks both levels unfamiliar.
2. A second classifier combines features from two pretrained image encoders,
   CLIP and DINOv2. It chooses a subclass within the predicted group.
3. The model checks its confidence and compares the image with five training
   examples from the predicted subclass. It gives both signals equal weight
   when deciding whether to reject the prediction.

## Run locally

The tests use small fixtures and require no course data. Install
[uv](https://docs.astral.sh/uv/) and use Python 3.11 or newer.

```sh
uv sync --locked --extra ml
uv run --locked --extra ml python -m unittest discover -s tests
```

- [Reproduce the leaderboard models](docs/reproduction.md) covers data layout,
  training, calibration and CSV export.
- [Run the comparison experiments](docs/experiments.md) covers ResNet-18,
  prototypes, rejection rules, fine-tuning and augmentation.
- [Read the final report (PDF)](report/report.pdf) or view the [LaTeX source](report/main.tex).
  Run `make -C report pdf` with Make and pdfLaTeX to build `output/pdf/report.pdf`.

The shared training and evaluation code lives in [src/nndl](src/nndl).
[Leaderboard experiments](src/nndl/leaderboard) reuse those components.
[Configuration files](configs) specify paths, model revisions and training
settings. Data, weights and generated predictions stay local.

Rumeet Goradia and Emma Tong · Columbia University · Fall 2026
