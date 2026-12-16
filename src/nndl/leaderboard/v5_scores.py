"""Subclass novelty from confidence and class-relative neighbor distance."""

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn.functional import normalize

Scores = NDArray[np.float64]
Flags = NDArray[np.bool_]
Labels = NDArray[np.str_]
NEIGHBORS = 5


def class_relative_distance(
    reference: Tensor,
    reference_labels: Labels,
    queries: Tensor,
    predicted: Labels,
) -> Scores:
    reference = normalize(reference, dim=1)
    queries = normalize(queries, dim=1)
    scores = np.empty(len(predicted), dtype=np.float64)
    for label in np.unique(predicted):
        vectors = reference[np.flatnonzero(reference_labels == label).tolist()]
        if len(vectors) <= NEIGHBORS:
            raise ValueError(f"Too few training images for subclass {label}.")
        # Use other training images to estimate a typical within-class distance.
        distances = (1 - vectors @ vectors.T).clamp_min(0)
        distances.fill_diagonal_(torch.inf)
        typical = distances.topk(NEIGHBORS, largest=False).values.mean(dim=1)
        low, median, high = np.quantile(typical.cpu().numpy(), [0.25, 0.5, 0.75])
        spread = max(float(high - low), 1e-6)
        indices = np.flatnonzero(predicted == label)
        distances = (1 - queries[indices.tolist()] @ vectors.T).clamp_min(0)
        nearest = distances.topk(NEIGHBORS, largest=False).values.mean(dim=1)
        scores[indices] = (nearest.cpu().numpy().astype(np.float64) - median) / spread
    if not np.isfinite(scores).all():
        raise ValueError("Class-relative distances must be finite.")
    return scores


@dataclass(frozen=True)
class NoveltyScores:
    confidence: Scores
    distance: Scores

    @classmethod
    def concatenate(cls, scores: list["NoveltyScores"]) -> "NoveltyScores":
        return cls(
            np.concatenate([item.confidence for item in scores]),
            np.concatenate([item.distance for item in scores]),
        )

    def familiar_reference(self, familiar: Flags) -> "NoveltyScores":
        if not familiar.any():
            raise ValueError("Percentiles require familiar calibration images.")
        return NoveltyScores(np.sort(self.confidence[familiar]), np.sort(self.distance[familiar]))

    def mix(self, reference: "NoveltyScores", weight: float) -> Scores:
        confidence = np.searchsorted(reference.confidence, self.confidence, side="right") / len(
            reference.confidence
        )
        distance = np.searchsorted(reference.distance, self.distance, side="right") / len(reference.distance)
        return weight * confidence + (1 - weight) * distance


def matched_cutoff(scores: Scores, novel: Flags, parent_rejected: Flags, target: int) -> float:
    """Choose the highest cutoff that preserves calibration novel detections."""
    remaining = target - int((novel & parent_rejected).sum())
    if remaining <= 0:
        return float(scores.max())
    candidates = scores[novel & ~parent_rejected]
    if remaining > len(candidates):
        raise ValueError("Novel rejection target exceeds the available images.")
    # Include ties at the boundary under the strict greater-than rule.
    boundary = np.sort(candidates)[-remaining]
    return float(np.nextafter(boundary, -np.inf))
