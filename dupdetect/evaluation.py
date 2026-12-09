"""Bootstrap splits and the evaluation measures of the assignment / CAiSE 2018."""
from __future__ import annotations

import numpy as np


def bootstrap_split(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw n indices with replacement; the distinct ones (~63%) train, the rest test."""
    rng = np.random.default_rng(seed)
    train = np.unique(rng.integers(0, n, n))
    test = np.setdiff1d(np.arange(n), train)
    return train, test


def harmonic(a: float, b: float) -> float:
    return 2 * a * b / (a + b) if a + b > 0 else 0.0


def clustering_metrics(tp: int, predicted: int, n_gold: int) -> dict:
    p = tp / predicted if predicted else 0.0
    r = tp / n_gold if n_gold else 0.0
    return dict(precision=p, recall=r, F1=harmonic(p, r), TP=tp, predicted=predicted)
