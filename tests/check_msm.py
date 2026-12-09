"""Naive line-by-line SAC 2015 Alg. 1 + DSS 2012 Alg. 1 vs the vectorized pair features."""
import collections, math, random
from dupdetect.data import load_products
from dupdetect.cleaning import clean_products, CLEANERS
from dupdetect import similarity as S
from dupdetect.representations import value_model_words

def qsim(a, b):
    A, B = collections.Counter(S.qgrams(a)), collections.Counter(S.qgrams(b))
    n1, n2 = sum(A.values()), sum(B.values())
    return (n1 + n2 - sum(abs(A[g] - B[g]) for g in set(A) | set(B))) / (n1 + n2)

def lev(s, t):
    r = list(range(len(t) + 1))
    for i in range(1, len(s) + 1):
        p, r[0] = r[0], i
        for j in range(1, len(t) + 1):
            c = r[j]; r[j] = min(r[j] + 1, r[j - 1] + 1, p + (s[i - 1] != t[j - 1])); p = c
    return r[-1]
lvn = lambda x, y: lev(x, y) / max(len(x), len(y), 1)

def naive(p, q, gamma):
    sim = w = 0.0; m = 0; nmi, nmj = set(range(len(p.features))), set(range(len(q.features)))
    for a, (k1, v1) in enumerate(p.features):
        for b, (k2, v2) in enumerate(q.features):
            ks = qsim(k1, k2)
            if ks > gamma:
                sim += ks * qsim(v1, v2); m += 1; w += ks; nmi.discard(a); nmj.discard(b)
    C = set().union(*[value_model_words(p.features[a][1]) for a in nmi]) if nmi else set()
    D = set().union(*[value_model_words(q.features[b][1]) for b in nmj]) if nmj else set()
    A, B = S.title_words(p.title), S.title_words(q.title)
    cos = len(set(A) & set(B)) / math.sqrt(len(A) * len(B))
    fns = 0.1 * cos + 0.9 * sum((1 - lvn(x, y)) * (len(x) + len(y)) for x in A for y in B) / sum(len(x) + len(y) for x in A for y in B)
    mA, mB = [x for x in A if S.is_title_model_word(x)], [y for y in B if S.is_title_model_word(y)]
    nn = lambda x: ''.join(c for c in x if not c.isdigit()); nu = lambda x: ''.join(c for c in x if c.isdigit())
    clash = any(lvn(nn(x), nn(y)) < 0.5 and nu(x) != nu(y) for x in mA for y in mB)
    pr = [(x, y) for x in mA for y in mB if lvn(nn(x), nn(y)) < 0.5 and nu(x) == nu(y)]
    if pr:
        fns = 0.4 * sum((1 - lvn(x, y)) * (len(x) + len(y)) for x, y in pr) / sum(len(x) + len(y) for x, y in pr) + 0.6 * fns
    return (sim / w if w else 0, m, len(C & D) / len(C | D) if C | D else 0, min(len(p.features), len(q.features)), cos, clash, fns)

P = clean_products(load_products(), CLEANERS["units"])
pf = S.compute_pair_features(P)
random.seed(2); bad = 0
for k in random.sample(range(len(pf.pi)), 40):
    i, j = pf.pi[k], pf.pj[k]
    for g in (0, 3, 7, 10):
        nv = naive(P[i], P[j], g / 10)
        fv = (pf.avg[k, g], pf.m[k, g], pf.mw_perc[k, g], pf.min_features[k], pf.title_cos[k], pf.title_clash[k], pf.title_final[k])
        if not all(abs(float(x) - float(y)) < 1e-4 for x, y in zip(nv, fv)):
            bad += 1; print("MISMATCH", i, j, g, nv, fv)
print("comparable pairs", len(pf.pi), "| mismatches", bad, "of 160")
