"""Final run of the paper: MSM, MSMP, MSMP+ and wMSMP+ (IDF-weighted LSH), all followed by MSM with its FULL grid.

    python run_full.py --methods msm msmp+ idf msmp    # the paper's run (run_final.bat): seeds 100-109, all cores
    python run_full.py                         # same without MSMP (default methods: msm msmp+ idf)
    python run_full.py --grid small --bootstraps 1 --processes 2     # quick test (~1 min)
    python run_full.py --plot                  # merge finished jobs and draw the figures only
    python run_full.py --estimate              # ~1 minute: time a mini-run here and project the full run
    python run_full.py --auto 8                # estimate, then start the full run only if it takes < 8 h

Everything except the LSH step is the exact 2018 pipeline: CAiSE cleaning ("units"), MSMP+ model words,
the paper's brand list, minhash signatures of n = 50% of the rows, MSM on the candidate pairs.

Jobs (one CSV each in results/full_run/, so an interrupted run resumes where it stopped):
    msm_b<k>.csv     plain MSM on all comparable pairs (fraction 1); shared by MSMP+ and wMSMP+
    msmp+_b<k>.csv   binary minhash (CAiSE 2018), every threshold t
    msmp_b<k>.csv    MSMP (SAC 2016): title model words, no cleaning, every t + its own MSM on all pairs
                     (not in the default methods; run_final.bat includes it)
    idf_b<k>.csv     wMSMP+: IDF-weighted minhash, eta chosen on the training split, every threshold t
    grid_<method>_b<k>.npz   training counts of every MSM parameter vector and epsilon (grid_search_trace)
    run_settings.json        seeds, grids, thresholds and versions of the run
For every (method, t): MSM's (alpha, beta, gamma, mu, epsilon) are chosen by F1 on the training products'
candidate pairs and applied once to the test products' candidate pairs.

Hyperparameter grids (all chosen on the training split of each bootstrap):
    alpha, beta, gamma, mu, epsilon in {0, 0.1, ..., 1}       (SAC 2015 grid; 11^4 vectors x 11 epsilons)
    eta in dupdetect.weighting.ETA_GRID = {0, 0.5, ..., 3, 4, 5, 6, 8}   (eta = 0 is plain minhashing)
    thresholds t in {0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.04} + {0.05, 0.10, ..., 0.95} (the low ones are
    needed by the weighted LSH, whose similarities between different TVs are tiny); band setting per t:
    b * r = n with (1/b)^(1/r) closest to t (lecture 4 slide 68, = CAiSE 2018). Thresholds with the same (b, r)
    share one result. A setting whose candidates exceed MAX_FRACTION of MSM's comparable pairs is skipped
    (decided from the candidate count, no labels): it is almost plain MSM, which is run anyway.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per worker process
    os.environ.setdefault(_v, "1")

import argparse
import glob
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict

import numpy as np
import pandas as pd

from dupdetect.data import load_products, gold_pairs
from dupdetect.evaluation import bootstrap_split, clustering_metrics
from dupdetect.clustering import counts_per_eps, single_linkage_merges
from dupdetect.experiment import ExperimentConfig, MSMGrid, Split, Variant, lsh_row, prepare, pair_features_for
from dupdetect.similarity import MSMParams, dissimilarity
from dupdetect.lsh import MinHasher, band_configuration, candidate_matrix
from dupdetect.weighting import ETA_GRID, choose_eta, weighted_signatures

VARIANT = Variant("MSMP+", cleaner="units", representation="msmp+")      # the 2018 setup, no extra rules
MSMP_VARIANT = Variant("MSMP", cleaner="none", representation="title-mw")  # SAC 2016: title model words, no cleaning
VARIANT_OF = {"msm": VARIANT, "msmp+": VARIANT, "idf": VARIANT, "msmp": MSMP_VARIANT}
OUT = os.path.join("results", "full_run")
SMALL_VECTORS = 20                       # MSMGrid.small(): 5 alpha x 1 beta x 2 gamma x 2 mu
FULL_VECTORS = 13_300                    # 11^4 = 14,641, minus ~1,320 skipped duplicates (mu = 0)
LOW_T = (0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.04)
THRESHOLDS = LOW_T + tuple(np.round(np.arange(0.05, 1.0, 0.05), 2))
MAX_FRACTION = 0.8
_W: dict = {}                                                             # per-worker state


def _init(grid_name: str):
    products = load_products()
    cfg = ExperimentConfig(verbose=False)
    _W.update(products=products, preps={}, cfg=cfg,
              grid=MSMGrid.full() if grid_name == "full" else MSMGrid.small())


def grid_search_trace(sp: Split, grid: MSMGrid):
    """Best MSMParams by F1 on the split sp, keeping the training result of EVERY parameter vector and epsilon:
    tp[v, k], pred[v, k] = correctly / all predicted duplicate pairs for vector v and grid.epsilon[k].
    Vectors with exactly the same dissimilarities as an earlier one (e.g. every alpha and beta when mu = 0) give
    the same clustering, so they reuse its counts instead of clustering again (the clustering is ~95% of the cost)."""
    vecs = grid.vectors()
    tp = np.zeros((len(vecs), len(grid.epsilon)), np.uint16); pred = np.zeros_like(tp)   # counts < 65536 (clusters <= 4 products)
    seen, best, best_m = {}, None, None
    for v, vec in enumerate(vecs):
        d = dissimilarity(sp.f, vec)
        key = hash(d.tobytes())
        if key in seen:
            tp[v], pred[v] = tp[seen[key]], pred[seen[key]]
            continue
        seen[key] = v
        au, av, ad = single_linkage_merges(sp.u, sp.v, d, sp.n, sp.finite, sp.shop_bits, max(grid.epsilon))
        for k, (eps, (t_, p_)) in enumerate(zip(grid.epsilon, counts_per_eps(au, av, ad, sp.n, sp.gold_adj, grid.epsilon))):
            tp[v, k], pred[v, k] = t_, p_
            m = clustering_metrics(t_, p_, sp.n_gold)
            if best_m is None or m["F1"] > best_m["F1"] + 1e-12:
                best, best_m = MSMParams(vec.alpha, vec.beta, vec.gamma, vec.mu, eps), m
    return best, best_m, tp, pred


def _prep(method: str):
    """Prepared data of the method's variant, built once per worker (MSMP has its own cleaning and features)."""
    var = VARIANT_OF[method]
    if var.name not in _W["preps"]:
        _W["preps"][var.name] = prepare(_W["products"], var, _W["cfg"])
    return _W["preps"][var.name]


def _msm_row(prep, train, test, cand, gtr, gte, grid, trace: dict, key: str) -> dict:
    t0 = time.perf_counter()
    sp_tr, sp_te = Split(prep, train, cand, gtr), Split(prep, test, cand, gte)
    row = lsh_row(sp_te)
    params, train_m, tp, pred = grid_search_trace(sp_tr, grid)
    trace[f"tp_{key}"], trace[f"pred_{key}"] = tp, pred
    trace[f"ngold_{key}"] = np.array(sp_tr.n_gold)
    row.update({f"msm_{k}": v for k, v in sp_te.evaluate(params).items()})
    row.update(train_F1=train_m["F1"], **{f"param_{k}": v for k, v in asdict(params).items()},
               train_comparisons=sp_tr.n_comparisons, seconds_msm=time.perf_counter() - t0)
    return row


def job(method: str, boot: int, out: str = OUT) -> str:
    P, prep, grid = _W["products"], _prep(method), _W["grid"]
    t_start = time.perf_counter()
    train, test = bootstrap_split(len(P), seed=boot)
    gtr, gte = gold_pairs(P, train), gold_pairs(P, test)
    common = dict(method=method, bootstrap=boot, n_train=len(train), n_test=len(test), gold_test=len(gte))
    rows, eta, trace = [], None, {}
    if method == "msm":                                    # plain MSM, all comparable pairs (fraction 1)
        rows.append(dict(common, t=0.0, bands=0, rows=0, grid_key="all",
                         **_msm_row(prep, train, test, None, gtr, gte, grid, trace, "all")))
    else:
        M = prep.M                         # products x model words (characteristic matrix)
        n = prep.n_hashes
        t0 = time.perf_counter()
        scores = {}
        if method in ("msmp+", "msmp"):
            sig = MinHasher(n, seed=boot).signatures(M)
        else:                                               # IDF-weighted minhash, eta from the training split
            pf = prep.pf
            ins = np.zeros(len(P), bool); ins[train] = True
            in_tr = ins[pf.pi] & ins[pf.pj]
            eta, w, scores = choose_eta(M, train, pf.pi[in_tr], pf.pj[in_tr], prep.is_gold[in_tr],
                                        int(in_tr.sum()), len(gtr), ETA_GRID)
            sig = weighted_signatures(M, w, n, seed=boot)
        t_sig = time.perf_counter() - t0
        done = {}
        for t in THRESHOLDS:
            br = band_configuration(n, t)
            if br in done and done[br] is None:
                continue
            if br not in done:
                t0 = time.perf_counter()
                cand = candidate_matrix(sig, *br)
                t_band = time.perf_counter() - t0
                if Split(prep, test, cand, gte).n_comparisons > MAX_FRACTION * Split(prep, test, None, gte).n_msm_pairs:
                    done[br] = None                         # ~ plain MSM; skipped (count only, no labels)
                    continue
                key = f"b{br[0]}_r{br[1]}"
                done[br] = dict(bands=br[0], rows=br[1], seconds_banding=t_band, grid_key=key,
                                **_msm_row(prep, train, test, cand, gtr, gte, grid, trace, key))
            rows.append(dict(common, t=t, eta=eta, n_hashes=n, seconds_signatures=t_sig, **done[br],
                             **{f"eta_obj_{k:g}": v for k, v in scores.items()}))
        if method == "msmp":                            # MSMP's own MSM (no cleaning) on all pairs = its fraction 1
            rows.append(dict(common, t=0.0, bands=0, rows=0, grid_key="all",
                             **_msm_row(prep, train, test, None, gtr, gte, grid, trace, "all")))
    vecs = grid.vectors()                                   # the whole training grid of this job (see grid_search_trace)
    np.savez_compressed(os.path.join(out, f"grid_{method}_b{boot}.npz"),
                        vectors=np.array([[v.alpha, v.beta, v.gamma, v.mu] for v in vecs], np.float32),
                        epsilon=np.array(grid.epsilon, np.float32), **trace)
    path = os.path.join(out, f"{method}_b{boot}.csv")
    pd.DataFrame(rows).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)                         # the CSV is written last: it marks the job complete
    return f"{method} b{boot}: {time.perf_counter() - t_start:.0f}s" + (f" (eta {eta:g})" if eta is not None else "")


def merge() -> pd.DataFrame:
    files = sorted(f for f in glob.glob(os.path.join(OUT, "*_b*.csv")) if not os.path.basename(f).startswith("grid_"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(os.path.join("results", "full_run.csv"), index=False)
    return df


def build_caches(methods):
    """MSM pair features of every cleaner the methods need, built once here before the workers start."""
    products = load_products()
    for c in sorted({VARIANT_OF[m].cleaner for m in methods}):
        pair_features_for(products, c, ExperimentConfig())


def physical_cores() -> int:
    """Physical cores (Windows: from CIM; elsewhere: logical / 2 as a cautious guess)."""
    logical = os.cpu_count() or 1
    if os.name == "nt":
        try:
            import subprocess
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"],
                                 capture_output=True, text=True, timeout=30).stdout.strip()
            return max(1, int(out))
        except Exception:
            pass
    return max(1, logical // 2)


def keep_awake():
    """Ask Windows not to sleep while this process runs (no settings are changed; ends with the process)."""
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        except Exception:
            pass


def estimate(a):
    """Clustering dominates and scales with the number of MSM parameter vectors: time the small grid on one
    bootstrap (all three jobs), scale to the full grid and a.bootstraps bootstraps, divide by the cores."""
    import shutil, tempfile
    tmp = tempfile.mkdtemp(prefix="full_run_estimate_")
    os.makedirs("results", exist_ok=True)
    build_caches(a.methods)
    print("timing a mini-run (small MSM grid, 1 bootstrap, 3 jobs) ...", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"), initializer=_init,
                             initargs=("small",)) as ex:
        for m in a.methods:
            print("  " + ex.submit(job, m, 999, tmp).result(), flush=True)
    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(tmp, "*.csv"))])
    shutil.rmtree(tmp, ignore_errors=True)
    msm_s = df.drop_duplicates(["method", "bands", "rows"]).seconds_msm.sum()
    other_s = max(time.time() - t0 - msm_s, 0) / 2           # rough: loading + signatures + banding per bootstrap
    cpu_h = a.bootstraps * (msm_s * FULL_VECTORS / SMALL_VECTORS + other_s) / 3600
    logical, physical = os.cpu_count() or 1, physical_cores()
    workers = min(a.processes, 3 * a.bootstraps)
    speedup = min(workers, physical) + 0.25 * max(0, min(workers, logical) - physical)   # hyper-threads ~ +25%
    hours = cpu_h / max(speedup, 1)
    print(f"\nclustering in the mini-run: {msm_s:.1f}s for {SMALL_VECTORS} parameter vectors")
    print(f"full run ({a.bootstraps} bootstraps, ~{FULL_VECTORS:,} vectors): ~{cpu_h:.1f} CPU-hours")
    print(f"cores: {physical} physical, {logical} logical; {workers} worker processes -> projected wall time "
          f"~{hours:.1f} h (laptops can be slower when they get hot)")
    with open(os.path.join("results", "full_run_estimate.txt"), "w") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M')}: mini-run clustering {msm_s:.1f}s; {cpu_h:.2f} CPU-hours; "
                 f"{physical} physical / {logical} logical cores; {workers} workers; projected {hours:.2f} h\n")
    return hours


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstraps", type=int, default=10)
    ap.add_argument("--first", type=int, default=100, help="first bootstrap seed (fresh seeds for the final run)")
    ap.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--grid", choices=["full", "small"], default="full")
    ap.add_argument("--methods", nargs="+", default=["msm", "msmp+", "idf"])
    ap.add_argument("--plot", action="store_true", help="only merge finished jobs and draw the figures")
    ap.add_argument("--auto", type=float, default=None, metavar="HOURS",
                    help="estimate first; start the full run only if the projected wall time is below HOURS")
    ap.add_argument("--estimate", action="store_true", help="time a mini-run (small grid, 1 bootstrap) and "
                    "project the duration of the full run on this computer")
    a = ap.parse_args()
    if a.estimate or a.auto is not None:
        hours = estimate(a)
        if a.auto is None:
            return
        if hours > a.auto:
            print(f"\nprojected {hours:.1f} h > {a.auto:g} h: the full run was NOT started. Options: fewer bootstraps "
                  f"(--bootstraps 5) or two nights (--first 100 --bootstraps 5, then --first 105 --bootstraps 5).")
            return
        print(f"\nprojected {hours:.1f} h <= {a.auto:g} h: starting the full run", flush=True)
    keep_awake()
    os.makedirs(OUT, exist_ok=True)
    if a.plot:
        merge(); os.system(f'"{sys.executable}" scripts/plot_full_run.py'); return

    build_caches(a.methods)
    boots = range(a.first, a.first + a.bootstraps)
    jobs = [(m, b) for m in a.methods for b in boots if not os.path.exists(os.path.join(OUT, f"{m}_b{b}.csv"))]
    jobs.sort(key=lambda j: {"msm": 0, "msmp+": 1, "msmp": 1, "idf": 2}[j[0]])   # largest jobs first
    print(f"{len(jobs)} jobs to run ({a.bootstraps * len(a.methods) - len(jobs)} already done), "
          f"{a.processes} processes, grid {a.grid}, band rule b * r = n (lecture 4)", flush=True)
    if not jobs:
        merge(); return
    import json, platform
    with open(os.path.join(OUT, "run_settings.json"), "w") as fh:
        json.dump(dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), seeds=list(boots), methods=a.methods,
                       grid=a.grid, msm_grid={k: list(map(float, v)) for k, v in
                                              (MSMGrid.full() if a.grid == "full" else MSMGrid.small()).__dict__.items()},
                       eta_grid=list(ETA_GRID), thresholds=list(THRESHOLDS), band_rule="lecture",
                       max_fraction=MAX_FRACTION, processes=a.processes, python=sys.version,
                       numpy=np.__version__, platform=platform.platform()), fh, indent=1)
    t0 = time.time()
    ctx = mp.get_context("spawn")                           # same behaviour on Windows, macOS and Linux
    with ProcessPoolExecutor(max_workers=min(a.processes, len(jobs)), mp_context=ctx, initializer=_init,
                             initargs=(a.grid,)) as ex:
        futures = [ex.submit(job, m, b) for m, b in jobs]
        for k, fut in enumerate(as_completed(futures), 1):
            el = time.time() - t0
            eta_s = el / k * (len(jobs) - k)
            print(f"[{k}/{len(jobs)}] {fut.result()} | elapsed {el / 60:.1f} min, "
                  f"rough time left {eta_s / 60:.0f} min", flush=True)
    merge()
    print(f"done in {(time.time() - t0) / 60:.1f} min -> results/full_run.csv; figures: python run_full.py --plot")


if __name__ == "__main__":
    main()
