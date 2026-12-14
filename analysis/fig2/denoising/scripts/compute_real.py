#!/usr/bin/env python3
"""Real-data denoising metrics for the four Fig. 3 datasets.

For each dataset:
  * BurstKin: mu = r * b from the processed NB2D layers (universe columns);
  * baselines: raw / MAGIC / DCA / ALRA / SAVER on the raw counts of the same
    gene set, log1p, then the same spline depth residualisation;
  * Pearson correlation on the universe columns and median |r|.

NASC also carries ``Cisd2/Gsr/Rer1/Trappc4`` in the baseline gene set so that
panel c has per-cell residual values for all four methods on one footing.

Outputs
  results/matrices/real/<ds>/R_<method>_real.npy (float32)
  results/matrices/real/<ds>/C_<method>_real.npy (float32)
  results/tables/real_<ds>.csv
  results/tables/gene_pairs.csv (NASC only)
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
    log = C.make_logger(f"compute_real_{ds}")
    t_all = time.time()
    log(f"=== real metrics: {ds} ===")

    from anndata import read_h5ad
    a = read_h5ad(C.PROCESSED / f"{C.DATASET_FILES[ds]}.h5ad")
    genes = C.baseline_genes(ds)
    univ = C.universe_genes(ds)
    n_univ = len(univ)
    assert genes[:n_univ] == univ

    lib = np.asarray(a.obs["library_size"], dtype=np.float64)
    outdir = C.MATRICES / "real" / ds
    outdir.mkdir(parents=True, exist_ok=True)

    R = {}
    R["BurstKin"] = C.burstkin_residual(a, genes, lib, "real", outdir,
                                        force=force, log=log)

    gi = C.gene_positions(a, genes)
    X = a.layers["counts"][:, gi].toarray().astype(np.float64)
    for method in C.BASELINE_METHODS:
        R[method] = C.residual_matrix(method, X, lib, outdir, "real",
                                     force=force, log=log)
    del X

    rows = []
    scores = {}
    for method in C.METHODS:
        Cm, score = C.corr_and_score(R[method], n_univ, univ, outdir,
                                     method, "real", force=force)
        scores[method] = score
        rows.append(dict(dataset=ds, method=method, real=score,
                         n_genes=n_univ))
        log(f"  {method}: median |r| = {score:.4f}")

    pd.DataFrame(rows).to_csv(C.TABLES / f"real_{ds}.csv", index=False)
    log(f"wrote results/tables/real_{ds}.csv")

    # --- panel c (NASC): per-cell residual values for the four genes --------
    if ds == "nasc_seq2":
        col = {g: genes.index(g) for g in C.EXTRA_PANEL_GENES}
        pair_rows = []
        pair_r = []
        for pair in C.GENE_PAIRS:
            g1, g2 = pair["gene1"], pair["gene2"]
            for method in C.GENE_PAIR_METHODS:
                x = R[method][:, col[g1]].astype(np.float64)
                y = R[method][:, col[g2]].astype(np.float64)
                x = x - x.mean()
                y = y - y.mean()
                r = float(np.corrcoef(x, y)[0, 1])
                pair_r.append(dict(dataset=ds, gene1=g1, gene2=g2,
                                   method=method, r=r))
                pair_rows.append(pd.DataFrame({
                    "dataset": ds, "gene1": g1, "gene2": g2,
                    "method": method, "cell": a.obs_names.astype(str),
                    "x": x, "y": y,
                }))
                log(f"  panel c {g1}-{g2} {method}: r = {r:+.4f}")
        pairs = pd.concat(pair_rows, ignore_index=True)
        pairs.to_csv(C.TABLES / "gene_pairs.csv", index=False)
        pd.DataFrame(pair_r).to_csv(C.TABLES / "gene_pairs_r.csv", index=False)
        log("wrote results/tables/gene_pairs.csv")

    log(f"=== real {ds} done in {time.time() - t_all:.0f}s ===")
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=C.DATASETS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    C.ensure_dirs()
    run_dataset(args.dataset, force=args.force)


if __name__ == "__main__":
    main()
