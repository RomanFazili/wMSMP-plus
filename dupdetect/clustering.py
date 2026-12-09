"""MSM's adapted single-linkage clustering.

Cluster distance = smallest cross-pair dissimilarity, or infinity if ANY cross pair is infinite.
Infinite pairs are all pairs that are not given ("finite"): same shop, conflicting brands and pairs
LSH did not propose (SAC 2016 / CAiSE 2018). Clusters merge
while the distance is <= epsilon.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

TOL = 1e-9


def single_linkage_merges(u, v, d, n, finite: set, shop_bits, max_eps: float = 1.0):
    """Merges accepted by the constrained agglomerative walk up to distance max_eps.

    u, v, d : finite pairs (local ids, u < v) and their dissimilarities
    finite  : set of codes u*n+v of all finite pairs (any d), used for the "no infinite cross pair" test
    Exact Kruskal order, computed in rounds of mutual-minimum edges: an edge that is the smallest valid
    edge of both its clusters is the next edge Kruskal accepts, and an incompatibility never disappears
    as clusters grow. Because the walk is monotone, the clusters at any eps <= max_eps are the connected
    components of the accepted edges with d <= eps.
    """
    keep = d <= max_eps + TOL
    u, v, d = u[keep], v[keep], d[keep]
    o = np.argsort(d, kind="stable")
    u, v, d = u[o], v[o], d[o]
    label, shops = np.arange(n), shop_bits.copy()
    members = {}                                    # label -> member list (only for clusters of size > 1)
    acc_u, acc_v, acc_d = [], [], []
    while len(u):
        cu, cv = label[u], label[v]
        ok = (cu != cv) & ((shops[cu] & shops[cv]) == 0)          # cheap necessary condition
        u, v, d, cu, cv = u[ok], v[ok], d[ok], cu[ok], cv[ok]
        if len(u) == 0:
            break
        first = np.full(n, len(u))
        for c in (cu, cv):
            cl, pos = np.unique(c, return_index=True)
            first[cl] = np.minimum(first[cl], pos)
        idx = np.arange(len(u))
        mutual = np.flatnonzero((first[cu] == idx) & (first[cv] == idx))
        blocked = []
        for e in mutual:
            a, b = int(cu[e]), int(cv[e])
            A, B = members.get(a, [a]), members.get(b, [b])
            if all((x * n + y if x < y else y * n + x) in finite for x in A for y in B):
                members[a] = A + B
                members.pop(b, None)
                label[label == b] = a
                shops[a] |= shops[b]
                acc_u.append(int(u[e])); acc_v.append(int(v[e])); acc_d.append(float(d[e]))
            else:
                blocked.append((a, b))                # an infinite cross pair: never mergeable again
        if blocked:
            bl = np.array(blocked)
            lo, hi = np.minimum(cu, cv), np.maximum(cu, cv)
            key = lo.astype(np.int64) * n + hi
            bkey = np.minimum(bl[:, 0], bl[:, 1]).astype(np.int64) * n + np.maximum(bl[:, 0], bl[:, 1])
            drop = np.isin(key, bkey)
            u, v, d = u[~drop], v[~drop], d[~drop]
    return np.array(acc_u, dtype=int), np.array(acc_v, dtype=int), np.array(acc_d)


def counts_per_eps(au, av, ad, n, gold_adj: Sequence[Sequence[int]], epsilons: Sequence[float]):
    """(true positives, predicted pairs) at every eps, in one union-find pass over the accepted merges
    sorted by distance. Every pair inside a cluster is a predicted duplicate."""
    order = np.argsort(ad, kind="stable")
    parent = list(range(n)); size = [1] * n; members = {}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    eps_sorted = sorted(range(len(epsilons)), key=lambda k: epsilons[k])
    out = [(0, 0)] * len(epsilons)
    tp = pred = 0; k = 0
    for e in order:
        while k < len(eps_sorted) and ad[e] > epsilons[eps_sorted[k]] + TOL:
            out[eps_sorted[k]] = (tp, pred); k += 1
        if k == len(eps_sorted):
            break
        a, b = find(int(au[e])), find(int(av[e]))
        if size[a] < size[b]:
            a, b = b, a
        for x in members.get(b, [b]):
            tp += sum(1 for y in gold_adj[x] if find(y) == a)
        pred += size[a] * size[b]
        parent[b] = a; size[a] += size[b]
        members[a] = members.get(a, [a]) + members.pop(b, [b])
    for kk in eps_sorted[k:]:
        out[kk] = (tp, pred)
    return out
