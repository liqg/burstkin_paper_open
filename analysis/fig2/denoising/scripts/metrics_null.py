#!/usr/bin/env python3
"""Strict-null denoising metrics for one Fig. 3 dataset.

BurstKin: mu = r_null * b_null from the retrained NB2D model.
Baselines: raw/MAGIC/DCA/ALRA/SAVER rerun on the *same* null counts.
Depth residualisation, gene sets and the median-|r| metric are identical to the
real side.

Outputs
  results/matrices/null/<ds>/R_<method>_null.npy, C_<method>_null.npy
  results/tables/null_<ds>.csv
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("NUMBA_NUM_THREADS", "32")

import numpy as np
import pandas as pd

import fig3_core as C


def run_dataset(ds: str, force: bool = False):
    log = C.make_logger(f"metrics_null_{ds}")
    t_all = time.time()
    outdir = C.MATRICES / "null" / ds
    log(f"=== null metrics: {ds} ===")

    from anndata import read_h5ad
    a = read_h5ad(outdir / "null_counts.h5ad")
    lib = np.asarray(a.obs["library_size"], dtype=np.float64)
    genes = C.baseline_genes(ds)
    univ = C.universe_genes(ds)
    n_univ = len(univ)
    assert genes[:n_univ] == univ

    # --- BurstKin null: mu = r*b from retrained NB2D ------------------------
    cache = outdir / "R_BurstKin_null.npy"
    if cache.exists() and not force:
        log(f"  [BurstKin null] cached residual -> {cache.name}")
        R_burst = np.load(cache)
    else:
        r = np.load(outdir / "r.npy").astype(np.float64)
        b = np.load(outdir / "b.npy").astype(np.float64)
        gi = C.gene_positions(a, genes)
        mu = r[:, gi] * b[:, gi]
        R_burst = C.resid(np.log1p(mu), lib, kind="spline")
        C.atomic_save_npy(cache, R_burst.astype(np.float32))
        log("  [BurstKin null] mu=r_null*b_null residual done")

    R = {"BurstKin": R_burst}
    gi = C.gene_positions(a, genes)
    X = a.X[:, gi].toarray().astype(np.float64)
    for method in C.BASELINE_METHODS:
        R[method] = C.residual_matrix(method, X, lib, outdir, "null",
                                     force=force, log=log)
    del X

    rows = []
    for method in C.METHODS:
        _Cm, score = C.corr_and_score(R[method], n_univ, univ, outdir,
                                      method, "null", force=force)
        rows.append(dict(dataset=ds, method=method, null=score,
                         n_genes=n_univ))
        log(f"  {method}: null median |r| = {score:.4f}")

    pd.DataFrame(rows).to_csv(C.TABLES / f"null_{ds}.csv", index=False)
    log(f"wrote results/tables/null_{ds}.csv")
    log(f"=== null {ds} done in {time.time() - t_all:.0f}s ===")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=C.DATASETS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    C.ensure_dirs()
    run_dataset(args.dataset, force=args.force)


if __name__ == "__main__":
    main()
