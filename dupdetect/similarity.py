"""MSM pair similarity (van Bezu et al., SAC 2015, Algorithm 1) with the DSS 2012 title similarity.

Everything that does not depend on the parameters is computed once for every comparable pair
(different shop, no conflicting recognized brands) and stored in `PairFeatures`. A parameter
vector then only combines those arrays (`dissimilarity`). gamma must lie on GAMMA_GRID because the
key matching is precomputed for those thresholds.
"""
from __future__ import annotations

import collections
import re
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import scipy.sparse as sp

from .brands import BRANDS
from .data import Product
from .representations import TITLE_MW, value_model_words

GAMMA_GRID = np.round(np.arange(11) / 10.0, 10)   # key-similarity thresholds precomputed
Q = 3
TITLE_COS_WEIGHT, TITLE_MW_WEIGHT, APPROX_THRESHOLD = 0.10, 0.40, 0.5   # DSS 2012 / SAC 2015


# ---------------------------------------------------------------- brands
_BRAND_PATTERNS = [(b, re.compile(r'(?<![a-z0-9])' + re.escape(' '.join(b.split())) + r'(?![a-z0-9])'))
                   for b in BRANDS]


def brand_of(title: str) -> str | None:
    """Earliest brand from the list that occurs as a whole word in the title, else None."""
    t = ' '.join(title.lower().split())
    hits = [(m.start(), b) for b, pat in _BRAND_PATTERNS for m in [pat.search(t)] if m]
    return min(hits)[1] if hits else None


# ---------------------------------------------------------------- string similarity
def _qclean(s: str) -> str:
    """SAC 2015 Sect. 3.2: lowercase; remove commas, slashes and white space."""
    return re.sub(r'[\s,/]', '', s.lower())


def qgrams(s: str) -> list[str]:
    s = '#' * (Q - 1) + _qclean(s) + '#' * (Q - 1)
    return [s[i:i + Q] for i in range(len(s) - Q + 1)]


def qgram_similarity_matrix(strings: Sequence[str]) -> np.ndarray:
    """(n1 + n2 - qGramDistance) / (n1 + n2) for all string pairs (multiset Dice)."""
    feature_ids, rows, cols, counts = {}, [], [], []
    for r, s in enumerate(strings):
        grams = qgrams(s)
        counts.append(len(grams))
        seen = collections.Counter()
        for g in grams:
            seen[g] += 1      # k-th occurrence of a gram is its own feature -> dot product = sum min(c1, c2)
            rows.append(r); cols.append(feature_ids.setdefault((g, seen[g]), len(feature_ids)))
    X = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(strings), len(feature_ids)))
    common = (X @ X.T).toarray()
    n = np.asarray(counts, dtype=np.float64)
    return 2 * common / (n[:, None] + n[None, :])


def levenshtein_matrix(words: Sequence[str]) -> np.ndarray:
    """Normalized Levenshtein distance (divided by the longer length), vectorized over words."""
    W, L = len(words), max(len(w) for w in words)
    B = np.full((W, L), -1, dtype=np.int32)
    for k, w in enumerate(words):
        B[k, :len(w)] = [ord(c) for c in w]
    lengths = np.array([len(w) for w in words])
    j = np.arange(L + 1)
    out = np.zeros((W, W), dtype=np.float32)
    for a, w in enumerate(words):
        prev = np.tile(j, (W, 1))
        for i, ch in enumerate(w, 1):
            t = np.empty_like(prev)
            t[:, 0] = i
            t[:, 1:] = np.minimum(prev[:, 1:] + 1, prev[:, :-1] + (B != ord(ch)))
            prev = np.minimum.accumulate(t - j, axis=1) + j          # insertions
        longest = np.maximum(lengths, len(w))
        out[a] = prev[np.arange(W), lengths] / np.maximum(longest, 1)
    return out


# ---------------------------------------------------------------- title processing (DSS 2012)
def title_words(title: str) -> list[str]:
    t = title.lower()
    for ch in '&/-,()':
        t = t.replace(ch, ' ')
    words = []
    for w in t.split():
        if w not in ('and', 'or') and w not in words:
            words.append(w)
    return words


def is_title_model_word(word: str) -> bool:
    return TITLE_MW.fullmatch(word) is not None


# ---------------------------------------------------------------- precomputed pair features
@dataclass
class PairFeatures:
    pi: np.ndarray          # first product (global index), pi < pj
    pj: np.ndarray
    avg: np.ndarray         # [pairs, gamma] avgSim
    m: np.ndarray           # [pairs, gamma] number of matching key pairs
    mw_perc: np.ndarray     # [pairs, gamma] model-word percentage of unmatched keys
    min_features: np.ndarray
    title_cos: np.ndarray
    title_clash: np.ndarray
    title_final: np.ndarray  # finalNameSim (before the beta threshold)
    shop: np.ndarray         # per product
    brand: np.ndarray        # per product, -1 = not recognized

    def codes(self, n_products: int) -> np.ndarray:
        return self.pi.astype(np.int64) * n_products + self.pj

    def save(self, path):
        np.savez(path, **self.__dict__)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(**{k: z[k] for k in z.files})


def compute_pair_features(products: Sequence[Product], verbose: bool = False) -> PairFeatures:
    t0 = time.time()
    N = len(products)
    shops = sorted({p.shop for p in products})
    shop = np.array([shops.index(p.shop) for p in products])
    brand_names = [brand_of(p.title) for p in products]
    brands = sorted({b for b in brand_names if b})
    brand = np.array([brands.index(b) if b else -1 for b in brand_names])

    keys = sorted({k for p in products for k, _ in p.features})
    values = sorted({v for p in products for _, v in p.features})
    kid = {k: i for i, k in enumerate(keys)}
    vid = {v: i for i, v in enumerate(values)}
    KS = qgram_similarity_matrix(keys)                               # float64: thresholded
    VS = qgram_similarity_matrix(values).astype(np.float32)          # never thresholded
    mw_vocab: dict[str, int] = {}
    value_mw = [[mw_vocab.setdefault(w, len(mw_vocab)) for w in sorted(value_model_words(v))] for v in values]
    fkey = [np.array([kid[k] for k, _ in p.features], dtype=np.int64) for p in products]
    fval = [np.array([vid[v] for _, v in p.features], dtype=np.int64) for p in products]

    twords = [title_words(p.title) for p in products]
    words = sorted({w for ws in twords for w in ws})
    wid = {w: i for i, w in enumerate(words)}
    LW = levenshtein_matrix(words)
    wlen = np.array([len(w) for w in words], dtype=np.float64)
    nonnum = [re.sub(r'\d', '', w) if is_title_model_word(w) else None for w in words]
    numpart = [re.sub(r'\D', '', w) if is_title_model_word(w) else None for w in words]
    nn_list = sorted({x for x in nonnum if x is not None})
    nn_id = {x: i for i, x in enumerate(nn_list)}
    NL = levenshtein_matrix(nn_list) if nn_list else np.zeros((1, 1), np.float32)
    num_id = {x: i for i, x in enumerate(sorted({x for x in numpart if x is not None}))}
    w_nn = np.array([nn_id[x] if x is not None else -1 for x in nonnum])
    w_num = np.array([num_id[x] if x is not None else -1 for x in numpart])
    tid = [np.array([wid[w] for w in ws], dtype=np.int64) for ws in twords]
    if verbose:
        print(f"  string similarities: {len(keys)} keys, {len(values)} values, {len(words)} title words "
              f"({time.time() - t0:.0f}s)", flush=True)

    out = collections.defaultdict(list)
    for i in range(N):
        J = np.arange(i + 1, N)
        J = J[(shop[J] != shop[i]) & ~((brand[J] >= 0) & (brand[i] >= 0) & (brand[J] != brand[i]))]
        if len(J) == 0:
            continue
        kvp = _kvp_features(i, J, fkey, fval, KS, VS, value_mw)
        tit = _title_features(tid[i], [tid[j] for j in J], LW, wlen, w_nn, w_num, NL)
        out['pi'].append(np.full(len(J), i, dtype=np.int32)); out['pj'].append(J.astype(np.int32))
        for k, v in {**kvp, **tit}.items():
            out[k].append(v)
    pf = PairFeatures(**{k: np.concatenate(v) for k, v in out.items()}, shop=shop, brand=brand)
    if verbose:
        print(f"  pair features: {len(pf.pi)} comparable pairs ({time.time() - t0:.0f}s)", flush=True)
    return pf


def _kvp_features(i, J, fkey, fval, KS, VS, value_mw):
    """Algorithm 1 lines 9-32 for product i against all products J, at every gamma on GAMMA_GRID."""
    G = len(GAMMA_GRID)
    nJ = len(J)
    lens = np.array([len(fkey[j]) for j in J])
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    seg = np.repeat(np.arange(nJ), lens)
    kJ = np.concatenate([fkey[j] for j in J]); vJ = np.concatenate([fval[j] for j in J])
    ni = len(fkey[i])
    ks = KS[fkey[i]][:, kJ]                                   # key similarity, ni x (features of all J)
    bins = np.searchsorted(GAMMA_GRID, ks, side='left')       # number of gamma values strictly below ks
    vs = VS[fval[i]][:, vJ]
    flat = (seg[None, :] * (G + 1) + bins).ravel()
    def per_bin(weights):
        return np.bincount(flat, weights, nJ * (G + 1)).reshape(nJ, G + 1)
    # matched at gamma_g  <=>  bin > g ; sum bins g+1..G
    tail = lambda X: np.cumsum(X[:, ::-1], 1)[:, ::-1][:, 1:]
    sim, w, m = tail(per_bin((ks * vs).ravel())), tail(per_bin(ks.ravel())), tail(per_bin(None))
    avg = np.where(w > 0, sim / np.where(w > 0, w, 1), 0)

    # unmatched keys at gamma_g: bin(max key similarity) <= g
    bin_i = np.searchsorted(GAMMA_GRID, np.maximum.reduceat(ks, starts, axis=1), side='left')   # ni x nJ
    bin_j = np.searchsorted(GAMMA_GRID, ks.max(0), side='left')                                 # per J feature
    C = np.zeros((nJ, G + 1)); D = np.zeros((nJ, G + 1)); I = np.zeros((nJ, G + 1))
    entries = sorted(((a, w_) for a in range(ni) for w_ in value_mw[fval[i][a]]), key=lambda x: x[1])
    word_row = {}
    if entries:
        ea = np.array([a for a, _ in entries]); ew = np.array([w_ for _, w_ in entries])
        uw, ustart = np.unique(ew, return_index=True)
        Bi = np.minimum.reduceat(bin_i[ea], ustart, axis=0)    # earliest g at which word is unmatched
        word_row = {w_: r for r, w_ in enumerate(uw)}
        for r in range(len(uw)):
            C[np.arange(nJ), Bi[r]] += 1
    tl = [(t, w_) for t in range(len(vJ)) for w_ in value_mw[vJ[t]]]
    if tl:
        tt = np.array([t for t, _ in tl]); tw = np.array([w_ for _, w_ in tl])
        sg, bb = seg[tt], bin_j[tt]
        o = np.lexsort((bb, tw, sg))
        sg, tw, bb = sg[o], tw[o], bb[o]
        first = np.ones(len(sg), bool); first[1:] = (sg[1:] != sg[:-1]) | (tw[1:] != tw[:-1])
        sg, tw, bb = sg[first], tw[first], bb[first]
        np.add.at(D, (sg, bb), 1)
        if word_row:
            shared = np.array([w_ in word_row for w_ in tw])
            if shared.any():
                rr = np.array([word_row[w_] for w_ in tw[shared]])
                np.add.at(I, (sg[shared], np.maximum(Bi[rr, sg[shared]], bb[shared])), 1)
    Cg, Dg, Ig = (np.cumsum(X, 1)[:, :G] for X in (C, D, I))
    U = Cg + Dg - Ig
    mw_perc = np.where(U > 0, Ig / np.where(U > 0, U, 1), 0)
    return dict(avg=avg.astype(np.float32), m=m.astype(np.int16), mw_perc=mw_perc.astype(np.float32),
                min_features=np.minimum(ni, lens).astype(np.int16))


def _title_features(A, Bs, LW, wlen, w_nn, w_num, NL):
    """DSS 2012 Algorithm 1 for one title against many: cosine, number clash, finalNameSim."""
    nJ = len(Bs)
    lens = np.array([len(b) for b in Bs])
    seg = np.repeat(np.arange(nJ), lens)
    BJ = np.concatenate(Bs)
    common = np.bincount(seg, (A[:, None] == BJ[None, :]).sum(0), nJ)
    cos = common / np.sqrt(len(A) * lens)
    pair_len = wlen[A][:, None] + wlen[BJ][None, :]
    sim = 1 - LW[A][:, BJ]
    avg_lv = np.bincount(seg, (sim * pair_len).sum(0), nJ) / np.bincount(seg, pair_len.sum(0), nJ)
    final = TITLE_COS_WEIGHT * cos + (1 - TITLE_COS_WEIGHT) * avg_lv
    both_mw = (w_nn[A][:, None] >= 0) & (w_nn[BJ][None, :] >= 0)
    approx = both_mw & (NL[np.maximum(w_nn[A], 0)][:, np.maximum(w_nn[BJ], 0)] < APPROX_THRESHOLD)
    same_num = w_num[A][:, None] == w_num[BJ][None, :]
    clash = np.bincount(seg, (approx & ~same_num).sum(0), nJ) > 0
    match = approx & same_num
    mnum = np.bincount(seg, (sim * pair_len * match).sum(0), nJ)
    mden = np.bincount(seg, (pair_len * match).sum(0), nJ)
    has = mden > 0
    final = np.where(has, TITLE_MW_WEIGHT * mnum / np.where(has, mden, 1) + (1 - TITLE_MW_WEIGHT) * final, final)
    return dict(title_cos=cos, title_clash=clash, title_final=final)


# ---------------------------------------------------------------- combining
@dataclass(frozen=True)
class MSMParams:
    alpha: float   # title cosine threshold
    beta: float    # finalNameSim threshold
    gamma: float   # key-similarity threshold (must be on GAMMA_GRID)
    mu: float      # title weight
    epsilon: float = 0.5   # clustering threshold (used by the clustering step)


def title_similarity(cos, clash, final, alpha, beta):
    """TMWMSim: 1 if cosine > alpha; -1 on a number clash; finalNameSim if > beta; else -1."""
    ts = np.where(final > beta, final, -1.0)
    ts = np.where(clash, -1.0, ts)
    return np.where(cos > alpha, 1.0, ts)


def dissimilarity(f: dict, params: MSMParams) -> np.ndarray:
    """1 - hSim for the pairs in f (dict of PairFeatures arrays), Algorithm 1 lines 33-43."""
    g = int(np.argmin(np.abs(GAMMA_GRID - params.gamma)))
    assert abs(GAMMA_GRID[g] - params.gamma) < 1e-9, "gamma must lie on GAMMA_GRID"
    ts = title_similarity(f['title_cos'], f['title_clash'], f['title_final'], params.alpha, params.beta)
    ratio = f['m'][:, g] / f['min_features']
    a, w, mu = f['avg'][:, g], f['mw_perc'][:, g], params.mu
    theta1 = (1 - mu) * ratio
    h = np.where(ts == -1.0, ratio * a + (1 - ratio) * w, theta1 * a + (1 - mu - theta1) * w + mu * ts)
    return 1.0 - h
