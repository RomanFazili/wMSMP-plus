"""Building blocks of the pipeline used by run_full.py: clean -> model words -> (minhash -> LSH, in run_full.py)
-> MSM on the candidate pairs -> evaluate.

    prep = prepare(products, Variant("MSMP+", cleaner="units", representation="msmp+"), ExperimentConfig())
    split = Split(prep, test_rows, candidate_matrix, gold_pairs(products, test_rows))
    lsh_row(split)                               # PQ, PC, F1*, fraction_msm of the candidates
    split.evaluate(MSMParams(...))               # precision, recall, F1 of MSM on the candidates

Comparisons. A pair is *comparable* if it is from different shops and has no conflicting recognized brands
(similarity.brand_of). Only comparable candidate pairs are compared, so they are what PQ and the fraction of
comparisons count:
    comparisons     = LSH candidates that are comparable
    PQ, PC, F1*     = on those comparisons (PC over all gold pairs, same-shop pairs included)
    fraction_msm    = comparisons / MSM's comparable pairs        (SAC 2016 / CAiSE 2018)
"""
from __future__ import annotations

import itertools
import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .cleaning import CLEANERS, clean_products
from .clustering import single_linkage_merges, counts_per_eps
from .data import Product, gold_pairs
from .evaluation import harmonic, clustering_metrics
from .representations import REPRESENTATIONS, binary_matrix
from .similarity import PairFeatures, MSMParams, compute_pair_features, dissimilarity

@dataclass(frozen=True)
class Variant:
    name: str
    cleaner: str = "units"
    representation: str = "msmp+"


@dataclass
class MSMGrid:
    """MSM parameter grid. The defaults are the small grid (around SAC 2015 Table 3) used by --grid small,
    --estimate and the equivalence check; full() is the paper's grid."""
    alpha: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9)
    beta: Sequence[float] = (0.0,)
    gamma: Sequence[float] = (0.7, 0.8)
    mu: Sequence[float] = (0.6, 0.7)
    epsilon: Sequence[float] = tuple(np.round(np.arange(0, 1.0001, 0.05), 2))

    def vectors(self):
        return [MSMParams(a, b, g, m) for a, b, g, m in itertools.product(self.alpha, self.beta, self.gamma, self.mu)]

    @classmethod
    def small(cls):
        """--grid small: the 20 vectors above with epsilon in {0, 0.1, ..., 1}."""
        return cls(epsilon=tuple(np.round(np.arange(11) / 10, 1)))

    @classmethod
    def full(cls):
        g = tuple(np.round(np.arange(11) / 10, 1))
        return cls(alpha=g, beta=g, gamma=g, mu=g, epsilon=g)


@dataclass
class ExperimentConfig:
    hash_fraction: float = 0.5          # minhashes = 50% of the number of rows (CAiSE 2018 Sect. 3.3)
    cache_dir: str = "cache"
    verbose: bool = True


# ---------------------------------------------------------------- prepared variant
@dataclass
class Prepared:
    variant: Variant
    M: object                           # characteristic matrix, products x model words (scipy.sparse CSR)
    n_hashes: int                       # number of minhashes n
    pf: PairFeatures
    is_gold: np.ndarray                 # per pf pair


def prepare(products: Sequence[Product], var: Variant, cfg: ExperimentConfig) -> Prepared:
    cleaned = clean_products(products, CLEANERS[var.cleaner])
    M = binary_matrix(REPRESENTATIONS[var.representation](), cleaned)[0]
    n_hashes = max(1, int(round(cfg.hash_fraction * M.shape[1])))
    pf = pair_features_for(products, var.cleaner, cfg)
    gp = gold_pairs(products)
    N = len(products)
    is_gold = np.isin(pf.codes(N), gp[:, 0] * N + gp[:, 1])
    if cfg.verbose:
        print(f"[{var.name}] model words {M.shape[1]}, minhashes {n_hashes}; "
              f"comparable pairs {len(pf.pi)} (gold {int(is_gold.sum())})",
              flush=True)
    return Prepared(var, M, n_hashes, pf, is_gold)


def pair_features_for(products: Sequence[Product], cleaner: str, cfg: ExperimentConfig) -> PairFeatures:
    os.makedirs(cfg.cache_dir, exist_ok=True)
    path = os.path.join(cfg.cache_dir, f"pairs_{cleaner}.npz")
    if os.path.exists(path):
        return PairFeatures.load(path)
    if cfg.verbose:
        print(f"computing MSM pair features (cleaner={cleaner})", flush=True)
    pf = compute_pair_features(clean_products(products, CLEANERS[cleaner]), verbose=cfg.verbose)
    pf.save(path)
    return pf


# ---------------------------------------------------------------- one split
class Split:
    """The comparable pairs of one product subset, restricted to the LSH candidates."""

    def __init__(self, prep: Prepared, subset: np.ndarray, candidate: np.ndarray | None, gold: np.ndarray):
        pf = prep.pf
        local = np.full(len(pf.shop), -1); local[subset] = np.arange(len(subset))
        in_subset = (local[pf.pi] >= 0) & (local[pf.pj] >= 0)
        self.n_msm_pairs = int(in_subset.sum())                      # MSM's comparable pairs
        sel = in_subset if candidate is None else in_subset & candidate[pf.pi, pf.pj]
        self.n = len(subset)
        self.n_comparisons = int(sel.sum())
        self.n_found = int((sel & prep.is_gold).sum())
        self.u, self.v = local[pf.pi[sel]], local[pf.pj[sel]]
        self.finite = set((self.u.astype(np.int64) * self.n + self.v).tolist())
        self.f = {k: getattr(pf, k)[sel] for k in
                  ('avg', 'm', 'mw_perc', 'min_features', 'title_cos', 'title_clash', 'title_final')}
        self.f['min_features'] = self.f['min_features'].astype(np.float64)
        self.shop_bits = (1 << pf.shop[subset]).astype(np.int64)
        self.n_gold = len(gold)
        self.gold_adj = [[] for _ in range(self.n)]
        for a, b in gold:
            self.gold_adj[local[a]].append(local[b]); self.gold_adj[local[b]].append(local[a])

    def counts(self, params: MSMParams, epsilons: Sequence[float]):
        d = dissimilarity(self.f, params)
        au, av, ad = single_linkage_merges(self.u, self.v, d, self.n, self.finite, self.shop_bits, max(epsilons))
        return counts_per_eps(au, av, ad, self.n, self.gold_adj, epsilons)

    def evaluate(self, params: MSMParams) -> dict:
        tp, pred = self.counts(params, [params.epsilon])[0]
        return clustering_metrics(tp, pred, self.n_gold)


def lsh_row(split: Split) -> dict:
    pq = split.n_found / split.n_comparisons if split.n_comparisons else 0.0
    pc = split.n_found / split.n_gold if split.n_gold else 0.0
    return dict(comparisons=split.n_comparisons, duplicates_found=split.n_found,
                fraction_msm=split.n_comparisons / max(split.n_msm_pairs, 1),
                PQ=pq, PC=pc, F1_star=harmonic(pq, pc))
