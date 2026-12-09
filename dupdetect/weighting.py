"""IDF-weighted minhashing: the LSH contribution of this project.

Every row e of the characteristic matrix (a model word) gets the weight

    w(e) = idf(e) ** eta,      idf(e) = ln((n_train + 1) / (df(e) + 1)) + 1,

with df(e) the number of TRAINING products containing e. The weighted Jaccard similarity

    Sim_w(C1, C2) = sum_{e in C1 & C2} w(e) / sum_{e in C1 | C2} w(e)

replaces the Jaccard similarity, and the weighted minhash below has collision probability exactly
Sim_w (exponential race; Chum et al. 2008, Moulton & Jiang 2018). eta = 0 gives w = 1, i.e. ordinary
minhashing (MSMP+). eta is chosen per bootstrap on the training split only (choose_eta).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import scipy.sparse as sp

_P31 = 2_147_483_647                                   # prime 2^31 - 1
ETA_GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
ETA_FRACTIONS: tuple[float, ...] = (0.001, 0.005, 0.01, 0.05)   # fractions of comparisons in the objective


def idf(M: sp.spmatrix, rows: np.ndarray) -> np.ndarray:
    """Smoothed inverse document frequency of every token, from the products in `rows` only.
    M: products x tokens (binary)."""
    df = np.asarray((M.tocsr()[rows] > 0).sum(0)).ravel()
    return np.log((len(rows) + 1) / (df + 1)) + 1.0


def weighted_jaccard(M: sp.spmatrix, w: np.ndarray, pi: np.ndarray, pj: np.ndarray) -> np.ndarray:
    """Exact Sim_w for the product pairs (pi, pj)."""
    Mb = M.tocsr().astype(np.float64)
    Mw = Mb @ sp.diags(w)
    inter = np.asarray(Mw[pi].multiply(Mb[pj]).sum(1)).ravel()
    size = np.asarray(Mw.sum(1)).ravel()
    union = size[pi] + size[pj] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def weighted_signatures(M: sp.spmatrix, w: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Signature matrix (n x products) of the weighted minhash, filled in one pass over the rows like
    lecture 4 (slide 38), with v_i(r) in place of h_i(r).

    Row r = 1, ..., R gets h_i(r) = (lambda_i * r + kappa_i) mod P (P = 2^31 - 1), the uniform number
    U_i(r) = (h_i(r) + 1/2) / P in (0, 1) and the value v_i(r) = -ln U_i(r) / w(r); M(i, c) is the smallest
    v_i(r) over the rows r in which column c has a 1, so Pr[M(i, c1) = M(i, c2)] = Sim_w(c1, c2). Rows with
    w(r) = 0 are ignored; a column without any positive-weight row gets -1 everywhere (never a candidate).
    """
    M = M.tocsr().copy()
    M.data = (w[M.indices] > 0).astype(np.uint8)
    M.eliminate_zeros()
    R = M.shape[1]
    rng = np.random.default_rng(seed)
    kappa = rng.integers(1, _P31, n, dtype=np.int64)
    lam = rng.integers(1, _P31, n, dtype=np.int64)
    row_number = np.arange(1, R + 1, dtype=np.int64)
    inv_w = np.where(w > 0, 1.0 / np.where(w > 0, w, 1.0), 0.0)
    sig = np.full((n, M.shape[0]), -1.0)
    has = np.diff(M.indptr) > 0
    starts = M.indptr[:-1][has]
    rows_with_1 = M.indices
    for lo in range(0, n, 64):
        hi = min(lo + 64, n)
        h = (lam[lo:hi, None] * row_number[None, :] + kappa[lo:hi, None]) % _P31     # once per row
        v = -np.log((h + 0.5) / _P31) * inv_w[None, :]
        sig[lo:hi, has] = np.minimum.reduceat(v[:, rows_with_1], starts, axis=1)
    return sig


def lsh_objective(M: sp.spmatrix, w: np.ndarray, pi: np.ndarray, pj: np.ndarray, is_gold: np.ndarray,
                  n_msm_pairs: int, n_gold: int, fractions: Sequence[float] = ETA_FRACTIONS) -> float:
    """Mean pair completeness at the given fractions of comparisons when the comparable TRAINING pairs
    (pi, pj) are ranked by exact Sim_w: how well the weights put duplicates first."""
    s = weighted_jaccard(M, w, pi, pj)
    cum = np.cumsum(is_gold[np.argsort(-s, kind="stable")])
    vals = [cum[min(max(1, int(f * n_msm_pairs)), len(cum)) - 1] / max(n_gold, 1) for f in fractions]
    return float(np.mean(vals))


def choose_eta(M: sp.spmatrix, train_rows: np.ndarray, pi: np.ndarray, pj: np.ndarray, is_gold: np.ndarray,
               n_msm_pairs: int, n_gold: int, grid: Sequence[float] = ETA_GRID):
    """eta with the best lsh_objective on the training split; returns (eta, weights, {eta: objective})."""
    base = idf(M, train_rows)
    scores = {float(eta): lsh_objective(M, base ** eta, pi, pj, is_gold, n_msm_pairs, n_gold) for eta in grid}
    eta = max(scores, key=lambda k: (scores[k], -k))        # ties: the smaller eta
    return eta, base ** eta, scores
