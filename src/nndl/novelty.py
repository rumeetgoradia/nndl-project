"""Monotone confidence calibration using held-out known and novel subclasses."""

import math


def fit_confidence_calibrator(probabilities, is_novel, steps, learning_rate, weight_decay):
    """Fit P(novel) from 1-max-softmax; all tensor operations use the input device."""
    import torch
    from torch.nn import functional as F

    if probabilities.ndim != 2 or len(probabilities) != len(is_novel) or not len(probabilities):
        raise ValueError("Calibration probabilities and labels must have matching nonempty rows.")
    if not torch.any(is_novel) or torch.all(is_novel):
        raise ValueError("Confidence calibration requires both known and novel examples.")
    score = 1 - probabilities.detach().max(dim=1).values
    mean, scale = score.mean(), score.std(unbiased=False).clamp_min(1e-6)
    standardized = ((score - mean) / scale).detach()
    targets = is_novel.to(device=probabilities.device, dtype=torch.float32)
    prior = targets.mean().item()
    intercept = torch.nn.Parameter(torch.tensor(math.log(prior / (1 - prior)), device=probabilities.device))
    raw_slope = torch.nn.Parameter(torch.zeros((), device=probabilities.device))
    optimizer = torch.optim.Adam([intercept, raw_slope], lr=learning_rate)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        slope = F.softplus(raw_slope)
        logits = intercept + slope * standardized
        loss = F.binary_cross_entropy_with_logits(logits, targets) + weight_decay * slope.square()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite novelty calibration loss.")
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        slope = F.softplus(raw_slope)
        logits = intercept + slope * standardized
        final_loss = F.binary_cross_entropy_with_logits(logits, targets).item()
    return {"method": "monotone_logistic_max_softmax", "intercept": intercept.item(), "slope": slope.item(),
            "score_mean": mean.item(), "score_scale": scale.item(), "calibration_novel_fraction": prior,
            "binary_cross_entropy": final_loss, "steps": steps}


def calibrated_probabilities(probabilities, calibration):
    """Append novel probability, distributing remaining mass across known labels."""
    import torch

    score = 1 - probabilities.max(dim=1).values
    logits = calibration["intercept"] + calibration["slope"] * (score - calibration["score_mean"]) / calibration["score_scale"]
    novel = torch.sigmoid(logits).unsqueeze(1)
    return torch.cat([(1 - novel) * probabilities, novel], dim=1)
