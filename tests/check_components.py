"""Sanity checks of the framework against naive implementations. Run: python -m tests.check_components"""
import collections, itertools, random
import numpy as np
from dupdetect.data import load_products, summary
from dupdetect.cleaning import units, clean_products, CLEANERS
from dupdetect.representations import REPRESENTATIONS, binary_matrix, title_model_words, value_model_words
from dupdetect.lsh import MinHasher, band_configuration, candidate_matrix

P = load_products()
print("data:", summary(P))

for s in ['Samsung 46" Class LED 120Hz', '23 Inch', '55-inch', '60 Hertz', 'Width: 41.7 inches', '600Hz Sub-field']:
    print(f"  clean {s!r:32} -> {units(s)!r}")
print("  title MW:", sorted(title_model_words(units(P[2].title))))
print("  value MW of '20.8 lbs', '1366 x 768', '12.1lbs':", value_model_words('20.8 lbs'), value_model_words('1366 x 768'), value_model_words('12.1lbs'))

# minhash estimates Jaccard
C = clean_products(P, CLEANERS["units"])
M, vocab = binary_matrix(REPRESENTATIONS["msmp+"](), C)
sig = MinHasher(2000, seed=3).signatures(M)
rows = [set(M[i].indices) for i in range(M.shape[0])]
random.seed(0); err = []
for i, j in random.sample(list(itertools.combinations(range(len(P)), 2)), 300):
    jac = len(rows[i] & rows[j]) / len(rows[i] | rows[j]) if rows[i] | rows[j] else 0
    err.append(abs(np.mean(sig[:, i] == sig[:, j]) - jac))
print(f"minhash |est - Jaccard|: mean {np.mean(err):.3f}, max {np.max(err):.3f} (2000 hashes)")

# banding vs naive
sig = MinHasher(200, seed=1).signatures(M)
for t in (0.3, 0.6, 0.9):
    b, r = band_configuration(200, t)
    cand = candidate_matrix(sig, b, r)
    naive = np.zeros_like(cand)
    for band in range(b):
        buckets = collections.defaultdict(list)
        for p in range(sig.shape[1]):
            if sig[0, p] >= 0:
                buckets[tuple(sig[band * r:(band + 1) * r, p])].append(p)
        for mem in buckets.values():
            for x, y in itertools.combinations(mem, 2):
                naive[min(x, y), max(x, y)] = True
    print(f"banding t={t}: b={b} r={r} threshold={(1/b)**(1/r):.3f} candidates={cand.sum()} identical to naive: {(cand == naive).all()}")
