# wMSMP+: Scalable Product Duplicate Detection with IDF-Weighted LSH

This repository contains the code of the paper *wMSMP+: IDF-weighted locality-sensitive hashing for scalable
product duplicate detection*, written for the course Text Mining and Recommender Systems (FEM21037,
Erasmus University Rotterdam).

## What this project is about

Web shops describe the same products in different ways. To aggregate their offers, we must find out which
product descriptions refer to the same product (duplicate detection). Comparing every pair of products
is too slow, so we use Locality-Sensitive Hashing (LSH) to select a small set of candidate pairs. Only
these pairs are compared by the Multi-component Similarity Method (MSM).

Our starting point is MSMP+ (Hartveld et al., CAiSE 2018). It applies LSH with minhashing to the *model words*
of a product, i.e., tokens such as `un46f5000af`, `1080p` or `46inch`. MSMP+ treats every model word as
equally important. A specification shared by most televisions (`1080p`) therefore counts as much as a
model code that only offers of the same television share.

**wMSMP+** (IDF-weighted MSMP+) changes only the minhashing step:

- Every model word `e` gets the weight `w(e) = idf(e)^eta`. The inverse document frequency (IDF) is
  computed on the training products only.
- A weighted minhash replaces the ordinary minhash. Two signatures then agree with a probability equal
  to the IDF-weighted Jaccard similarity of the products.
- The exponent `eta` is chosen on the training products of each bootstrap. `eta = 0` gives back MSMP+.

All other steps of MSMP+ (data cleaning, model words, banding, MSM) are unchanged.

LSH (minhashing, the weighted minhash and banding) is implemented from scratch with numpy; no LSH library is
used. The `modelID` of a product is used only as the gold standard, to choose parameters on the training
products and to evaluate. It is never used to find duplicates.

## Data

`TVs-all-merged.json` holds 1,624 television offers from Amazon, Newegg, Best Buy and TheNerds. They
describe 1,262 televisions and contain 399 duplicate pairs. Download it from
<https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip>, unzip it, and place the JSON file in
`data/` inside this repository (or in a `data/` folder next to it). The data is not part of the repository.

## Requirements

Python 3.10 or newer with numpy, scipy, pandas and matplotlib. The code was tested with Python 3.13,
numpy 2.5, scipy 1.18, pandas 3.0 and matplotlib 3.11.

```bash
pip install numpy scipy pandas matplotlib
```

## How to use the code

All commands are run from the root of the repository.

```bash
# quick test: small MSM grid, 1 bootstrap, 2 processes (about 1-2 minutes)
python run_full.py --grid small --bootstraps 1 --processes 2

# estimate how long the full run takes on this machine (about 1 minute)
python run_full.py --estimate

# the full run of the paper: MSM, MSMP, MSMP+ and wMSMP+ on 10 bootstraps with the full MSM grid
python run_full.py --methods msm msmp+ idf msmp

# merge the finished jobs into one table and draw an overview figure
python run_full.py --plot

# the figures of the paper (pair completeness, pair quality, F1* and F1 of MSM)
python scripts/plot_paper_figs.py
```

On Windows, `run_final.bat` (double-click) runs the last three commands in a row and writes a log to
`results/run_final_log.txt`. It first moves earlier results to `results/archive/`, so it always starts a
fresh run.

The full run takes from under an hour to a few hours, depending on the number of cores; `--estimate`
gives a projection for your machine. Every (method, bootstrap) job is saved as soon as it is finished.
If the run is interrupted, running the same `run_full.py` command again skips the finished jobs.

Options of `run_full.py`:

| option | meaning | default |
|---|---|---|
| `--methods` | any of `msm` (MSM on all pairs), `msmp`, `msmp+`, `idf` (wMSMP+) | `msm msmp+ idf` |
| `--bootstraps K` | number of bootstraps | 10 |
| `--first SEED` | random seed of the first bootstrap (seeds `SEED`, `SEED+1`, ...) | 100 |
| `--grid` | `full` (all MSM parameters in {0, 0.1, ..., 1}) or `small` (for tests) | `full` |
| `--processes P` | number of parallel worker processes | all cores |
| `--plot` | only merge finished jobs and draw the overview figure | |
| `--estimate` | time a mini-run and project the duration of the full run | |
| `--auto HOURS` | estimate first, and start the full run only if it takes less than `HOURS` | |

The tests compare the fast, vectorised implementations with simple, naive ones:

```bash
python -m tests.check_components   # minhashing and banding
python -m tests.check_msm          # MSM similarity
python -m tests.check_clustering   # clustering
```

## Method in short

1. **Data cleaning** (`cleaning.py`): lower-case all text and normalise the notations of units, e.g.
   `23 Inch` and `23"` both become `23inch` (as in MSMP+). MSMP uses no cleaning.
2. **Model words** (`representations.py`): model words from the title, title model words that also occur in
   the values, and decimal numbers from the values (MSMP+). MSMP uses only the title model words. The
   products and their model words form a sparse characteristic matrix.
3. **Minhashing** (`lsh.py`, `weighting.py`): `n` minhashes, with `n` half the number of model words. Each
   random order of the rows is simulated by a hash function `h_i(r) = (lambda_i * r + kappa_i) mod p`, and
   the signature matrix is filled in one pass over the rows. wMSMP+ uses the IDF-weighted minhash.
4. **Banding** (`lsh.py`): `b` bands of `r` rows with `b * r = n` and threshold `(1/b)^(1/r)` as close as
   possible to a target `t`. Products with an identical band become a candidate pair. Only pairs from
   different Web shops without conflicting brands are compared.
5. **Duplicate detection** (`similarity.py`, `clustering.py`): MSM computes the similarity of each candidate
   pair from its key–value pairs and titles, and single-linkage clustering merges the duplicates. The MSM
   parameters are chosen per threshold `t` by the F1-measure on the training products.
6. **Evaluation** (`evaluation.py`, `experiment.py`): bootstraps are drawn with replacement, which keeps about
   63% of the products for training; the rest is the test set. Results are averaged over the test sets.
   - The LSH step is measured by pair quality (duplicates found / comparisons), pair completeness
     (duplicates found / all duplicates) and their harmonic mean F1*.
   - The final result is measured by the F1-measure of MSM.
   - All measures are reported against the fraction of comparisons (comparisons made / comparable pairs).

## Structure of the code

```
run_full.py               the experiment: one job per (method, bootstrap), run in parallel and resumable
run_final.bat             Windows: the full run of the paper, then all figures
dupdetect/
  data.py                 loading the products and the gold duplicate pairs
  cleaning.py             data cleaning (the 'units' and 'none' cleaners)
  representations.py      model words and the characteristic matrix
  lsh.py                  minhashing, band configuration (b * r = n) and candidate pairs
  weighting.py            IDF weights, weighted minhashing and the choice of eta
  brands.py               list of television brands
  similarity.py           MSM similarity of a pair (vectorised) and brand comparison
  clustering.py           single-linkage clustering of MSM
  evaluation.py           bootstrap split, precision, recall and F1
  experiment.py           methods, MSM parameter grid, preparation and the LSH measures of a split
scripts/
  plot_full_run.py        overview figure and table of a run
  plot_paper_figs.py      the figures of the paper
tests/                    checks against naive implementations
```

To keep the full run feasible, the code uses the following:

- The pairwise MSM features are computed once and cached in `cache/`.
- MSM is vectorised over all pairs.
- Parameter settings that give identical dissimilarities are evaluated only once.
- Thresholds with the same band setting share one result.
- The jobs run in parallel processes.

## Output

| file | content |
|---|---|
| `results/full_run/<method>_b<k>.csv` | per threshold `t`: PQ, PC, F1*, the fraction of comparisons, precision, recall and F1 of MSM, and the chosen parameters (and `eta`) |
| `results/full_run/grid_<method>_b<k>.npz` | the training results of every MSM parameter setting |
| `results/full_run/run_settings.json` | seeds, grids, thresholds and software versions of the run |
| `results/full_run.csv` | all jobs merged; input of both plot scripts |
| `results/full_run_table.csv`, `results/full_run_figs.png` | summary table and overview figure (`--plot`) |
| `../figures/{pc,pq,f1star,msm_f1}.pdf` | the figures of the paper, with the fraction of comparisons on a log scale (`*_linear.pdf`: linear scale) |

`scripts/plot_paper_figs.py` writes the figures to a `figures/` folder next to the repository, where the
LaTeX source of the paper is kept.

## References

- van Bezu et al.: Multi-component similarity method for Web product duplicate detection. SAC 2015 (MSM).
- van Dam et al.: Duplicate detection in Web shops using LSH to reduce the number of computations. SAC 2016 (MSMP).
- Hartveld et al.: An LSH-based model-words-driven product duplicate detection method. CAiSE 2018 (MSMP+).
- Leskovec, Rajaraman, Ullman: Mining of Massive Datasets, 3rd ed., 2020 (LSH, Chapter 3).
- Chum, Philbin, Zisserman: Near duplicate image detection: min-hash and tf-idf weighting. BMVC 2008 (weighted minhash).
