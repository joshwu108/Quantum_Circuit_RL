"""Deterministic seeding helpers."""
from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy's legacy global RNG (used by reservoir.FastPERBuffer) and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
