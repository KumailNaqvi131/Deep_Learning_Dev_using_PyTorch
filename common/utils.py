"""Small utilities: device selection, seeding, output folders."""

import random
from pathlib import Path

import numpy as np
import torch

# Folder layout -------------------------------------------------------------
BOOK_ROOT = Path(__file__).resolve().parents[1]   # .../Programming_PyTorch_for_Deep_Learning
DATA_ROOT = BOOK_ROOT / "data"                     # generated datasets live here


def outputs_dir(script_file: str) -> Path:
    """Return `<chapter folder>/outputs/`, creating it if needed.

    Usage inside a script:  OUT = outputs_dir(__file__)
    """
    out = Path(script_file).resolve().parent / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def get_device() -> torch.device:
    """Pick the best available device: NVIDIA GPU > Apple GPU > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Make runs repeatable (same random numbers every time)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    """Number of (trainable) parameters in a model."""
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad or not trainable_only)


def try_import_matplotlib():
    """Return matplotlib.pyplot if installed, else None (plots become optional)."""
    try:
        import matplotlib
        matplotlib.use("Agg")          # draw to files, no window needed
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("[info] matplotlib not installed -> skipping plot. "
              "Install with: pip install matplotlib")
        return None
