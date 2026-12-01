"""Shared runtime selection for local Macs, CPU machines, and CUDA notebooks."""


def select_device(requested: str = "auto"):
    """Select once at startup; callers pass the result to models and batches."""
    import torch

    if requested not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError("device must be auto, cuda, mps, or cpu.")
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    if requested == "auto":
        requested = next(name for name in ["cuda", "mps", "cpu"] if available[name])
    if not available[requested]:
        raise ValueError(f"Requested device {requested} is unavailable; choose auto or an available device.")
    return torch.device(requested)
