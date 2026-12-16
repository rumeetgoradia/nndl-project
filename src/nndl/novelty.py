"""Monotone confidence calibration using held-out known and novel subclasses."""

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor


def fit_confidence_calibrator(
    probabilities: "Tensor",
    is_novel: "Tensor",
    steps: int,
    learning_rate: float,
    weight_decay: float,
    *,
    target_novel_prior: float | None = None,
) -> dict[str, Any]:
    """Fit P(novel) from 1-max-softmax; all tensor operations use the input device."""
    if probabilities.ndim != 2 or len(probabilities) != len(is_novel) or not len(probabilities):
        raise ValueError("Calibration probabilities and labels must have matching nonempty rows.")
    score = 1 - probabilities.detach().max(dim=1).values
    return fit_score_calibrator(
        score,
        is_novel,
        steps,
        learning_rate,
        weight_decay,
        method="monotone_logistic_max_softmax",
        target_novel_prior=target_novel_prior,
    )


def fit_score_calibrator(
    score,
    is_novel,
    steps,
    learning_rate,
    weight_decay,
    method="monotone_logistic_distance",
    target_novel_prior=None,
):
    """Shared calibration for scores where larger values indicate greater novelty."""
    import torch
    from torch.nn import functional as F

    if score.ndim != 1 or len(score) != len(is_novel) or not len(score) or not torch.isfinite(score).all():
        raise ValueError("Calibration scores must be a finite, nonempty vector matching the labels.")
    score = score.detach()
    is_novel = is_novel.to(device=score.device, dtype=torch.bool)
    if not torch.any(is_novel) or torch.all(is_novel):
        raise ValueError("Confidence calibration requires both known and novel examples.")
    mean, scale = score.mean(), score.std(unbiased=False).clamp_min(1e-6)
    standardized = ((score - mean) / scale).detach()
    targets = is_novel.to(device=score.device, dtype=torch.float32)
    prior = targets.mean().item()
    if target_novel_prior is not None and (
        type(target_novel_prior) not in (int, float)
        or not math.isfinite(target_novel_prior)
        or not 0 < target_novel_prior < 1
    ):
        raise ValueError("target_novel_prior must be between 0 and 1.")
    desired_prior = prior if target_novel_prior is None else target_novel_prior
    weights = (
        None
        if target_novel_prior is None
        else torch.where(is_novel, desired_prior / prior, (1 - desired_prior) / (1 - prior))
    )
    intercept = torch.nn.Parameter(
        torch.tensor(math.log(desired_prior / (1 - desired_prior)), device=score.device)
    )
    raw_slope = torch.nn.Parameter(torch.zeros((), device=score.device))
    optimizer = torch.optim.Adam([intercept, raw_slope], lr=learning_rate)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        slope = F.softplus(raw_slope)
        logits = intercept + slope * standardized
        loss = (
            F.binary_cross_entropy_with_logits(logits, targets, weight=weights)
            + weight_decay * slope.square()
        )
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite novelty calibration loss.")
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        slope = F.softplus(raw_slope)
        logits = intercept + slope * standardized
        final_loss = F.binary_cross_entropy_with_logits(logits, targets).item()
    result = {
        "method": method,
        "intercept": intercept.item(),
        "slope": slope.item(),
        "score_mean": mean.item(),
        "score_scale": scale.item(),
        "calibration_novel_fraction": prior,
        "binary_cross_entropy": final_loss,
        "steps": steps,
    }
    if target_novel_prior is not None:
        result.update(
            target_novel_prior=target_novel_prior,
            weighted_binary_cross_entropy=F.binary_cross_entropy_with_logits(
                logits, targets, weight=weights
            ).item(),
        )
    return result


def calibrated_probabilities(probabilities, calibration):
    """Append novel probability, distributing remaining mass across known labels."""
    import torch

    score = 1 - probabilities.max(dim=1).values
    novel = novelty_probability(score, calibration).unsqueeze(1)
    return torch.cat([(1 - novel) * probabilities, novel], dim=1)


def novelty_probability(score, calibration):
    import torch

    logits = (
        calibration["intercept"]
        + calibration["slope"] * (score - calibration["score_mean"]) / calibration["score_scale"]
    )
    return torch.sigmoid(logits)
