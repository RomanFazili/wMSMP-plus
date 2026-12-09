"""Minhashing and LSH banding, implemented from scratch (CAiSE 2018 Sect. 3.3)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

def next_prime(n: int) -> int:
    def is_prime(k):
        if k < 2:
            return False
        i = 2
        while i * i <= k:
            if k % i == 0:
                return False
            i += 1
        return True
    while not is_prime(n):
        n += 1
    return n


class MinHasher:
    """Minhash signatures as in lecture 4 (slides 36-40): every random permutation of the rows is simulated by
    a random hash function h_i(r) = (lambda_i * r + kappa_i) mod p of the row number r = 1, ..., R, with p a
    prime larger than the number of rows R (slide 37: the range must exceed the number of rows)."""

    def __init__(self, n_hashes: int, seed: int = 0):
        self.n_hashes = n_hashes
        self.seed = seed

    def signatures(self, M: sp.csr_matrix) -> np.ndarray:
        """Signature matrix M(i, c), n_hashes x n_products, filled in one pass over the rows (slide 38): every
        h_i(r) is computed once per row (slide 40) and M(i, c) keeps the smallest h_i(r) over the rows r in which
        column c has a 1. A product with no model words gets -1 everywhere (never a candidate).
        M: products x model words (the transpose of the characteristic matrix, stored sparsely, slide 24)."""
        R = M.shape[1]
        rng = np.random.default_rng(self.seed)
        p = next_prime(max(R, 2) + 1 + int(rng.integers(0, 1000)))       # random prime > number of rows
        kappa = rng.integers(1, p, self.n_hashes, dtype=np.int64)
        lam = rng.integers(1, p, self.n_hashes, dtype=np.int64)
        row_number = np.arange(1, R + 1, dtype=np.int64)                  # rows r = 1, ..., R as in the lecture
        M = M.tocsr()
        sig = np.full((self.n_hashes, M.shape[0]), -1, dtype=np.int64)
        has = np.diff(M.indptr) > 0
        if not has.any():
            return sig
        starts = M.indptr[:-1][has]
        rows_with_1 = M.indices                                           # for every 1: its row (model word)
        for lo in range(0, self.n_hashes, 64):                            # chunked to bound memory
            hi = min(lo + 64, self.n_hashes)
            h = (lam[lo:hi, None] * row_number[None, :] + kappa[lo:hi, None]) % p   # h_i(r), once per row
            sig[lo:hi, has] = np.minimum.reduceat(h[:, rows_with_1], starts, axis=1)
        return sig


def band_configuration(n: int, t: float) -> tuple[int, int]:
    """Lecture 4, slide 68: b bands of r rows with b * r = n (b = n // r, up to rounding) whose threshold
    (1/b)^(1/r) is closest to t. Also the rule of CAiSE 2018."""
    best = None
    for r in range(1, n + 1):
        b = n // r
        thr = (1.0 / b) ** (1.0 / r)
        if best is None or abs(thr - t) < best[0]:
            best = (abs(thr - t), b, r)
    return best[1], best[2]


def candidate_matrix(sig: np.ndarray, b: int, r: int) -> np.ndarray:
    """Dense boolean N x N matrix: True (upper triangle) if two products share a bucket in >= 1 band.
    Products without tokens are never candidates."""
    N = sig.shape[1]
    cand = np.zeros((N, N), dtype=bool)
    valid = np.flatnonzero(sig[0] >= 0)
    for band in range(b):
        block = np.ascontiguousarray(sig[band * r:(band + 1) * r, valid].T)       # products x r
        _, bucket = np.unique(block, axis=0, return_inverse=True)
        bucket = bucket.ravel()
        order = np.argsort(bucket, kind="stable")
        sb, members = bucket[order], valid[order]
        # pair each product with the following ones in the same bucket
        k = 1
        while k < len(sb):
            same = sb[k:] == sb[:-k]
            if not same.any():
                break
            i, j = members[:-k][same], members[k:][same]
            cand[np.minimum(i, j), np.maximum(i, j)] = True
            k += 1
    return cand
