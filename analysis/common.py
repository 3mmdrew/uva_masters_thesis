"""Shared analysis constants and seeded RNG helper."""

import hashlib
from pathlib import Path

import numpy as np

ANALYSIS_SEED = 20261019
RESULTS = Path(__file__).parents[1] / "results"


def rng(key: str) -> np.random.Generator:
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return np.random.default_rng(int(digest, 16))
