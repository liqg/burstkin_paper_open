#!/usr/bin/env python3
"""Verify that the processed denoising h5ad objects can rebuild the
production training layers without touching the saved ``r`` / ``b`` layers.

Checks, per dataset:
  1. ``obs['library_size']`` equals the row sums of ``layers['counts']``.
  2. ``X`` equals ``log1p(counts / library_size * median(library_size))``.
  3. ``var['expr_cell_pcnt']`` equals the non-zero fraction of ``X``.
  4. The reconstruction formula for ``layers['neighbor_means']`` used here
     matches the production ``compute_neighbor_means`` (which operates on the
     log-normalised ``X`` and therefore on depth-normalised counts, not raw
     counts).
  5. Report the stored universe (genes, cells, HVG, counts sparsity).

All code is English only.
"""
from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = (ROOT.parents[1] / "denoising_preprocess" / "results" / "processed")
DATASETS = ("nasc", "e14")


def _sample_indices(n, k, seed=0):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=min(k, n), replace=False))


def check_dataset(name: str) -> dict:
    path = PROCESSED / f"{name}.h5ad"
    adata = ad.read_h5ad(path)
    print(f"[{name}] loaded {path} shape={adata.shape}", flush=True)
    counts = adata.layers["counts"]
    if sp.issparse(counts):
        counts = counts.tocsr()
    lib = np.asarray(adata.obs["library_size"], dtype=np.float64)
    target = float(adata.uns["burstkin_target_sum"])
    target_recomputed = float(np.median(lib))

    # 1. library size vs counts
    row_sums = np.asarray(counts.sum(axis=1)).ravel()
    lib_max_abs = float(np.max(np.abs(row_sums - lib)))

    # 2. X vs log1p(counts / lib * target)
    X = adata.X
    X_dense = X.toarray() if sp.issparse(X) else np.asarray(X)
    rows = _sample_indices(adata.n_obs, 200)
    cols = _sample_indices(adata.n_vars, 500)
    reconstruction = np.log1p(
        counts[rows][:, cols].toarray() / lib[rows, None] * target)
    x_max_abs = float(np.max(np.abs(X_dense[np.ix_(rows, cols)] - reconstruction)))
    x_dtype = str(X_dense.dtype)

    # 3. expression prevalence
    expr_pcnt_saved = np.asarray(adata.var["expr_cell_pcnt"], dtype=np.float64)
    expr_pcnt_recomputed = np.asarray((X > 0).sum(axis=0)).ravel() / adata.n_obs
    pcnt_max_abs = float(np.max(np.abs(expr_pcnt_saved - expr_pcnt_recomputed)))

    # 4. neighbor means reconstruction formula, one cell with a small gene slice
    idx = np.asarray(adata.uns["neighbor_indices"])
    n_nm = int(adata.uns.get("neighbor_means_neighbors", 30))
    scale = counts.multiply((target / lib)[:, None]).tocsr()
    cell = 0
    genes = _sample_indices(adata.n_vars, 400)
    neighbors = idx[cell, :n_nm]
    nm_formula = np.log1p(np.asarray(
        scale[neighbors][:, genes].mean(axis=0)).ravel())
    # Production code path: adata.X -> expm1 -> mean -> log1p.
    xxx = np.expm1(X_dense[neighbors][:, genes])
    nm_prod = np.log1p(xxx.mean(axis=0))
    nm_max_abs = float(np.max(np.abs(nm_formula - nm_prod)))

    summary = {
        "dataset": name,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_hvg": int(np.asarray(adata.var["highly_variable"]).sum()),
        "target_sum": target,
        "target_sum_median_lib": target_recomputed,
        "target_match": bool(np.isclose(target, target_recomputed)),
        "library_max_abs_diff": lib_max_abs,
        "x_max_abs_diff_sample": x_max_abs,
        "x_dtype": x_dtype,
        "expr_pcnt_max_abs_diff": pcnt_max_abs,
        "neighbor_means_formula_max_abs_diff": nm_max_abs,
        "neighbor_means_neighbors": n_nm,
        "counts_nnz": int(counts.nnz),
        "counts_density": float(counts.nnz / (adata.n_obs * adata.n_vars)),
        "feature_n_neighbors": int(np.asarray(adata.uns["neighbor_indices"]).shape[1]),
        "raw_hvg_file": str(ROOT.parents[1] / "denoising_preprocess" /
                            "results" / "universe" / f"{name}_hvg2000.csv"),
        "training_genes_min_pcnt_0.02": int(
            (np.asarray(adata.var["expr_cell_pcnt"]) > 0.02).sum()),
    }
    print(json.dumps(summary, indent=2), flush=True)
    del adata, counts, X_dense, scale
    return summary


def main() -> None:
    out = [check_dataset(name) for name in DATASETS]
    out_path = ROOT / "results" / "data_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[write] {out_path}", flush=True)


if __name__ == "__main__":
    main()
