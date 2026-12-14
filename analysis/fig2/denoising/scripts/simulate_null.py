#!/usr/bin/env python3
"""Strict-null count simulation for one Fig. 3 dataset.

For every filtered gene independently:
  1. draw one permutation of cells and apply it to both r and b (r/b pairing
     within a cell is preserved);
  2. mu_p = r_p * b_p * library_size / T with T = median(real library size);
  3. X_null ~ NegativeBinomial(n = r_p, p = r_p / (r_p + mu_p)), i.e. mean mu_p
     and variance mu_p + mu_p^2 / r_p (the NB2D sampling distribution).

Seed 111, as in the original strict null.  The full filtered gene set is
simulated because the NB2D model is retrained from scratch on it.

Output
  results/matrices/null/<ds>/null_counts.h5ad   (X = null counts, real lib)
  results/matrices/null/<ds>/null_sim.json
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
from scipy import sparse

import fig3_core as C


def simulate(ds: str, force: bool = False):
    log = C.make_logger(f"simulate_null_{ds}")
    outdir = C.MATRICES / "null" / ds
    outpath = outdir / "null_counts.h5ad"
    if outpath.exists() and not force:
        log(f"[{ds}] null counts already exist -> {outpath}")
        return
    t0 = time.time()
    from anndata import AnnData, read_h5ad

    a = read_h5ad(C.PROCESSED / f"{C.DATASET_FILES[ds]}.h5ad")
    lib = np.asarray(a.obs["library_size"], dtype=np.float64)
    target = float(np.median(lib))
    r = np.asarray(a.layers["r"], dtype=np.float64)
    b = np.asarray(a.layers["b"], dtype=np.float64)
    nc, ng = r.shape
    log(f"[{ds}] strict null: {nc} cells x {ng} genes, T={target:.2f}, seed={C.SEED}")

    rng = np.random.default_rng(C.SEED)
    X = np.zeros((nc, ng), dtype=np.float32)
    depth = lib / target
    for g in range(ng):
        perm = rng.permutation(nc)
        rp = r[perm, g]
        bp = b[perm, g]
        mu = rp * bp * depth
        prob = rp / (rp + mu)
        # numerical guards: degenerate genes cannot occur here, but never let
        # a rounding artefact turn into p=0/NaN.
        prob = np.clip(prob, 1e-12, 1.0)
        X[:, g] = rng.negative_binomial(rp, prob)
        if (g + 1) % 2000 == 0:
            log(f"  simulated {g + 1}/{ng} genes ({time.time() - t0:.0f}s)")

    Xs = sparse.csr_matrix(X)
    del X
    adata = AnnData(X=Xs)
    adata.obs_names = a.obs_names.astype(str).copy()
    adata.var_names = a.var_names.astype(str).copy()
    adata.obs["library_size"] = lib
    adata.uns["burstkin_target_sum"] = target
    adata.uns["null_seed"] = C.SEED
    adata.uns["null_design"] = "strict per-gene r/b permutation + NB2D negative binomial"
    C.atomic_write_h5ad(adata, outpath)

    obs_sum = np.asarray(adata.X.sum(1)).ravel()
    info = dict(
        dataset=ds, n_cells=int(nc), n_genes=int(ng), target_sum=target,
        seed=C.SEED, nnz=int(adata.X.nnz),
        zero_fraction=float(1.0 - adata.X.nnz / (nc * ng)),
        total_mean=float(adata.X.sum() / nc),
        rowsum_corr_with_real_lib=float(np.corrcoef(obs_sum, lib)[0, 1]),
        seconds=float(time.time() - t0),
    )
    C.save_json(info, outdir / "null_sim.json")
    log(f"[{ds}] null sim done in {info['seconds']:.0f}s "
        f"(nnz={info['nnz']}, zero_frac={info['zero_fraction']:.3f}, "
        f"rowsum-vs-lib r={info['rowsum_corr_with_real_lib']:.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=C.DATASETS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    C.ensure_dirs()
    simulate(args.dataset, force=args.force)


if __name__ == "__main__":
    main()
