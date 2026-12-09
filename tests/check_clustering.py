"""Constrained single linkage + one-pass eps counts vs a naive cluster-by-cluster walk."""
import numpy as np
from dupdetect.data import load_products
from dupdetect.experiment import Variant, ExperimentConfig, prepare, Split, MSMGrid
from dupdetect.evaluation import bootstrap_split
from dupdetect.data import gold_pairs
from dupdetect.lsh import MinHasher, band_configuration, candidate_matrix
from dupdetect.similarity import MSMParams, dissimilarity
from dupdetect.clustering import single_linkage_merges, counts_per_eps

def naive(u, v, d, n, finite, shop_bits, eps_list, gold_adj):
    order = np.argsort(d, kind="stable"); cl = {x: {x} for x in range(n)}; of = list(range(n)); res = {}
    eps_sorted = sorted(eps_list); k = 0
    def counts():
        tp = sum(1 for x in range(n) for y in gold_adj[x] if x < y and of[x] == of[y])
        pred = sum(len(c) * (len(c) - 1) // 2 for c in cl.values())
        return tp, pred
    for e in order:
        while k < len(eps_sorted) and d[e] > eps_sorted[k] + 1e-9:
            res[eps_sorted[k]] = counts(); k += 1
        if k == len(eps_sorted): break
        a, b = of[u[e]], of[v[e]]
        if a == b: continue
        if all((min(x, y) * n + max(x, y)) in finite for x in cl[a] for y in cl[b]):
            for x in cl[b]: of[x] = a
            cl[a] |= cl.pop(b)
    for e_ in eps_sorted[k:]: res[e_] = counts()
    return [res[e] for e in eps_list]

P = load_products(); cfg = ExperimentConfig(verbose=False)
prep = prepare(P, Variant("t", cleaner="units", representation="msmp+"), cfg)
train, test = bootstrap_split(len(P), 0)
sig = MinHasher(prep.n_hashes, 0).signatures(prep.M)
eps = list(MSMGrid().epsilon); ok = True
for t in (None, 0.3, 0.6):
    cand = None if t is None else candidate_matrix(sig, *band_configuration(prep.n_hashes, t))
    S = Split(prep, train, cand, gold_pairs(P, train))
    for prm in [MSMParams(0.6, 0, 0.7, 0.65), MSMParams(0.8, 0, 0.8, 0.6)]:
        d = dissimilarity(S.f, prm)
        fast = counts_per_eps(*single_linkage_merges(S.u, S.v, d, S.n, S.finite, S.shop_bits, max(eps)), S.n, S.gold_adj, eps)
        slow = naive(S.u, S.v, d, S.n, S.finite, S.shop_bits, eps, S.gold_adj)
        ok &= fast == slow
        print(f"t={t} {prm.alpha},{prm.gamma}: comparisons {S.n_comparisons}, identical: {fast == slow}, F1-best counts {max(fast, key=lambda c: c[0])}")
print("ALL IDENTICAL:", ok)
