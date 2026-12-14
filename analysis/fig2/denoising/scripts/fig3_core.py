#!/usr/bin/env python3
"""Shared helpers for the rebuilt Fig. 3 denoising analysis.

All inputs are the *current* processed objects and universes under
``analysis/denoising_preprocess``.  No result cache from the old ``tmp/`` or
``results/tracks`` trees is read; only the baseline implementation modules are
imported from the old code base (as reference implementations).

Conventions (identical to the original Fig. 3):
  * BurstKin real/null score: mu = r * b (normalised, no library factor),
    residualised against log1p(library_size) with a cubic B-spline basis
    (6 interior knots), then Pearson-correlated across cells.
  * Metric: median absolute Pearson r over the upper triangle.
  * Baselines: raw log1p(counts); MAGIC/DCA/ALRA/SAVER log1p(denoised counts),
    all residualised with the same spline and correlated the same way.

Fig. 2 f-h are invariant to the Fig. 1/Fig. 3 graph, UMAP and cluster labels:
this module only reads counts, NB2D ``r``/``b``, ``library_size`` and gene
sets.  The 2026-11-17 replay therefore reused the trained strict-null models
and recomputed the real/null residual and correlation matrices.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
FIG3 = HERE.parent                    # analysis/fig2/denoising
ANALYSIS = FIG3.parents[1]            # analysis/ (holds denoising_preprocess)
PKG = ANALYSIS.parent                 # repository root
RAW_ROOT = PKG

PROCESSED = ANALYSIS / "denoising_preprocess/results/processed"
UNIVERSE = ANALYSIS / "denoising_preprocess/results/universe"

RESULTS = FIG3 / "results"
TABLES = RESULTS / "tables"
MATRICES = RESULTS / "matrices"
FIGURES = FIG3 / "figures"
LOGS = FIG3 / "logs"

BURSTKIN_SRC = RAW_ROOT / "burstkin/src"
DENOISE_METHODS_DIR = HERE
for _p in (str(BURSTKIN_SRC), str(DENOISE_METHODS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Dataset / method metadata (method order follows the old build_cache.py,
# with scZN removed as agreed)
# ---------------------------------------------------------------------------
DATASETS = ["nasc_seq2", "e14", "pbmc", "pancreas"]
DATASET_FILES = {
    "nasc_seq2": "nasc",
    "e14": "e14",
    "pbmc": "pbmc",
    "pancreas": "pancreas",
}
DATASET_LABELS = {
    "nasc_seq2": "NASC-seq2",
    "e14": "E14 mESC",
    "pbmc": "PBMC",
    "pancreas": "Pancreas",
}
METHODS = ["BurstKin", "raw", "MAGIC", "DCA", "ALRA", "SAVER"]
BASELINE_METHODS = ["raw", "MAGIC", "DCA", "ALRA", "SAVER"]
METHOD_COLORS = {
    "BurstKin": "#d62728",
    "raw": "#7f7f7f",
    "MAGIC": "#ff7f0e",
    "DCA": "#2ca02c",
    "ALRA": "#1f77b4",
    "SAVER": "#9467bd",
}
METHOD_LABELS = {"BurstKin": "BurstKin"}
ORDER_B = ["BurstKin", "SAVER", "ALRA", "DCA", "raw", "MAGIC"]

# Panel c: representative pairs (mouse title-case symbols) and the methods
# shown.  The same four genes are added to the NASC baseline gene set so their
# per-cell residual values are on exactly the same footing as the summary.
GENE_PAIR_METHODS = ["raw", "BurstKin", "MAGIC", "SAVER"]
GENE_PAIRS = [
    {"gene1": "Cisd2", "gene2": "Gsr", "label": "real co-expression"},
    {"gene1": "Rer1", "gene2": "Trappc4", "label": "no real co-expression"},
]
EXTRA_PANEL_GENES = ["Cisd2", "Gsr", "Rer1", "Trappc4"]

SEED = 111
DCA_KW = dict(n_epochs=80, lr=1e-3, batch_size=128, latent=16, seed=SEED)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def ensure_dirs():
    for d in (TABLES, MATRICES, FIGURES, LOGS,
              MATRICES / "real", MATRICES / "null"):
        Path(d).mkdir(parents=True, exist_ok=True)


def make_logger(name: str):
    """Timestamped logger that also appends to ``logs/<name>.log``."""
    ensure_dirs()
    path = LOGS / f"{name}.log"

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(path, "a") as fh:
            fh.write(line + "\n")

    return log


def atomic_save_npy(path, arr):
    """Write a .npy via a system /tmp staging file, then move into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path("/tmp") / f"{path.name}.{os.getpid()}.npy"
    np.save(tmp, arr)
    shutil.move(str(tmp), str(path))


def atomic_save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path("/tmp") / f"{path.name}.{os.getpid()}.npz"
    np.savez(tmp, **arrays)
    shutil.move(str(tmp), str(path))


def atomic_write_h5ad(adata, path):
    """Write an h5ad via a system /tmp staging file, then move into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path("/tmp") / f"{path.name}.{os.getpid()}.h5ad"
    adata.write_h5ad(tmp, compression="gzip")
    shutil.move(str(tmp), str(path))


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)


# ---------------------------------------------------------------------------
# Gene sets
# ---------------------------------------------------------------------------
def universe_table(ds: str) -> pd.DataFrame:
    return pd.read_csv(UNIVERSE / f"{DATASET_FILES[ds]}_universe.csv")


def universe_genes(ds: str):
    return universe_table(ds)["gene"].astype(str).tolist()


def baseline_genes(ds: str):
    """Universe for every dataset; NASC additionally carries the panel-c genes."""
    genes = universe_genes(ds)
    if ds == "nasc_seq2":
        genes = genes + [g for g in EXTRA_PANEL_GENES if g not in set(genes)]
    return genes


def gene_positions(adata, genes):
    pos = {str(g): i for i, g in enumerate(adata.var_names)}
    missing = [g for g in genes if g not in pos]
    if missing:
        raise KeyError(f"genes absent from AnnData: {missing[:10]}")
    return np.asarray([pos[g] for g in genes], dtype=int)


# ---------------------------------------------------------------------------
# Depth residualisation and correlation (identical to the old Fig. 3 code)
# ---------------------------------------------------------------------------
def spline_basis(x, n_interior=6, degree=3):
    x = np.asarray(x, float)
    xmin, xmax = x.min(), x.max()
    if xmax - xmin < 1e-9:
        return np.ones((len(x), 1))
    qs = np.linspace(0, 1, n_interior + 2)[1:-1]
    t = np.concatenate([[xmin] * (degree + 1), np.quantile(x, qs),
                        [xmax] * (degree + 1)])
    if hasattr(BSpline, "design_matrix"):
        return BSpline.design_matrix(x, t, degree).toarray()
    n_c = len(t) - degree - 1
    X = np.zeros((len(x), n_c))
    for i in range(n_c):
        c = np.zeros(n_c)
        c[i] = 1.0
        X[:, i] = BSpline(t, c, degree)(x)
    return X


def resid(Y, libv, kind="spline"):
    x = np.log1p(np.asarray(libv, float))
    Xm = np.column_stack([x, np.ones(len(x))] if kind == "linear"
                         else [spline_basis(x), np.ones(len(x))])
    B, _, _, _ = np.linalg.lstsq(Xm, Y, rcond=None)
    return Y - Xm @ B


def pearson(M):
    Mc = np.asarray(M, dtype=np.float64)
    Mc = Mc - Mc.mean(0, keepdims=True)
    cov = (Mc.T @ Mc) / (Mc.shape[0] - 1)
    sd = np.sqrt(np.diag(cov))
    sd[sd == 0] = 1
    return cov / np.outer(sd, sd)


def med_abs(C):
    iu = np.triu_indices(C.shape[0], k=1)
    return float(np.median(np.abs(C[iu])))


# ---------------------------------------------------------------------------
# Baseline denoisers
# ---------------------------------------------------------------------------
def denoise_baseline(method, X, seed=SEED):
    """Return a denoised counts-scale matrix for ``method`` (cells x genes)."""
    if method == "raw":
        return X.copy()
    if method == "MAGIC":
        from magic import MAGIC
        return np.asarray(
            MAGIC(solver="exact", random_state=seed).fit_transform(X),
            dtype=np.float64)
    from denoise_methods import dca_denoise, alra_denoise, saver_denoise
    if method == "DCA":
        kw = dict(DCA_KW)
        kw["seed"] = seed
        return dca_denoise(X, **kw)
    if method == "ALRA":
        return alra_denoise(X, seed=seed)
    if method == "SAVER":
        return saver_denoise(X, ncores=32, seed=seed)
    raise ValueError(f"unknown baseline method {method!r}")


def residual_matrix(method, X_counts, lib, cache_dir, tag,
                    seed=SEED, force=False, log=print):
    """Depth-residualised log-expression for one baseline, with on-disk cache."""
    cache = Path(cache_dir) / f"R_{method}_{tag}.npy"
    if cache.exists() and not force:
        log(f"  [{method} {tag}] cached residual -> {cache.name}")
        return np.load(cache)
    t0 = time.time()
    log(f"  [{method} {tag}] denoising..."
        if method != "raw" else f"  [{method} {tag}] raw log1p")
    M = denoise_baseline(method, X_counts, seed=seed)
    R = resid(np.log1p(M), lib, kind="spline")
    del M
    atomic_save_npy(cache, R.astype(np.float32))
    log(f"  [{method} {tag}] residual done in {time.time() - t0:.0f}s")
    return R


def burstkin_residual(adata, genes, lib, tag, cache_dir, force=False, log=print):
    """mu = r * b for ``genes`` from the AnnData layers, then spline residual."""
    cache = Path(cache_dir) / f"R_BurstKin_{tag}.npy"
    if cache.exists() and not force:
        log(f"  [BurstKin {tag}] cached residual -> {cache.name}")
        return np.load(cache)
    gi = gene_positions(adata, genes)
    r = np.asarray(adata.layers["r"])[:, gi].astype(np.float64)
    b = np.asarray(adata.layers["b"])[:, gi].astype(np.float64)
    mu = r * b
    R = resid(np.log1p(mu), lib, kind="spline")
    atomic_save_npy(cache, R.astype(np.float32))
    log(f"  [BurstKin {tag}] mu=r*b residual done ({R.shape[0]}x{R.shape[1]})")
    return R


def corr_and_score(R, n_universe, universe_genes, outdir, method, tag,
                   force=False):
    """Pearson matrix on the universe columns and its median |r|."""
    Cpath = Path(outdir) / f"C_{method}_{tag}.npy"
    if Cpath.exists() and not force:
        C = np.load(Cpath)
        return C, med_abs(C)
    C = pearson(R[:, :n_universe])
    atomic_save_npy(Cpath, C.astype(np.float32))
    return C, med_abs(C)
