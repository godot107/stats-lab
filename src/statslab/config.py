"""Seeds and paths shared by every lesson."""
from pathlib import Path

SEED = 20261017
ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "reports" / "results"
FIGURES = ROOT / "reports" / "figures"
DATA = ROOT / "data"


def rng(offset: int = 0):
    """A fresh generator; pass a per-simulation offset so runs are independent and reproducible."""
    import numpy as np

    return np.random.default_rng(SEED + offset)
