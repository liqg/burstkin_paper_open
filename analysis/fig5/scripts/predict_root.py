#!/usr/bin/env python3
"""Rerun the latest root BurstKin pipeline and save prediction parameters.

The official-protocol field npz stores V/Ms/Mu/graph but not the NB2D r/b
parameters, so controls/ablation cannot be recomputed from it.  This script
reruns the same frozen pipeline and writes a matching field + pred object
under analysis/fig5/results/.  It does not overwrite edge_protocol.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

BASE = Path(__file__).resolve().parents[3]
PAPER = BASE
PLANT = BASE / "data/root"
PRE = PLANT / "cache/snrna_pre.h5ad"
ANN = PLANT / "cache/cell_annotation.csv"
OUT = PAPER / "analysis/fig5/results"
OUT.mkdir(parents=True, exist_ok=True)
TAG = "latest_nb2d_exact30_seed0"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    import burstkin
    a = ad.read_h5ad(PRE)
    ann = pd.read_csv(ANN, index_col=0)
    if not np.array_equal(np.asarray(a.obs_names, dtype=str),
                          np.asarray(ann.index, dtype=str)):
        raise AssertionError("cell_annotation.csv not aligned")
    a.obs["clusters"] = pd.Categorical(ann["cell_type"].astype(str))
    log(f"pre object {a.shape}; clusters={a.obs['clusters'].nunique()}")

    t0 = time.time()
    a = burstkin.run_velocity_pipeline(
        a, model_name="NB2D", method="exact", n_top_genes=2000,
        n_pca=50, feature_n_neighbors=200, velocity_n_neighbors=30,
        max_epochs=600, min_pcnt=0.02, moment_norm="per_layer",
        min_shared_counts=20, min_r2=0.01, min_gamma=0.01,
        max_genes=4000, libsize_correction=False, seed=0,
        deterministic=True, n_threads=16,
    )
    log(f"pipeline done in {time.time()-t0:.1f}s")

    sel = np.asarray(a.var["velocity_genes"], dtype=bool)
    genes = np.asarray(a.var_names, dtype=str)[sel]
    cells = np.asarray(a.obs_names, dtype=str)
    V = sp.csr_matrix(a.layers["velocity"])[:, sel].toarray()
    Ms = sp.csr_matrix(a.layers["Ms"])[:, sel].toarray()
    Mu = sp.csr_matrix(a.layers["Mu"])[:, sel].toarray()
    r_all = np.asarray(a.layers["r"])
    b_all = np.asarray(a.layers["b"])
    if r_all.shape[1] == a.n_vars:
        r = r_all[:, sel]
        b = b_all[:, sel]
        pred_genes = np.asarray(a.var_names, dtype=str)
    elif r_all.shape[1] == int(sel.sum()):
        r = r_all
        b = b_all
        pred_genes = genes
    else:
        raise ValueError(f"unexpected r shape {r_all.shape}; n_vars={a.n_vars}, selected={sel.sum()}")
    G = sp.csr_matrix(a.uns["velocity_graph"]).tocsr()
    knn = np.asarray(a.uns["neighbors"]["indices"], dtype=np.int64)
    clusters = np.asarray(a.obs["clusters"].astype(str))
    x_umap = np.asarray(a.obsm["X_umap"], dtype=np.float32)
    v_umap = np.asarray(a.obsm["velocity_umap"], dtype=np.float32)
    lib = np.asarray(a.obs["library_size"], dtype=np.float64)
    ts = float(np.median(lib))
    ratio = np.asarray(Mu, dtype=np.float64).sum(0) / (
        np.asarray(Mu, dtype=np.float64) + np.asarray(Ms, dtype=np.float64)
        + 1e-10).sum(0)

    field = OUT / f"{TAG}_field.npz"
    np.savez_compressed(
        field, V=V.astype(np.float32), Ms=Ms.astype(np.float32),
        Mu=Mu.astype(np.float32), genes=genes, cells=cells,
        clusters=clusters, x_umap=x_umap, velocity_umap=v_umap, knn30=knn,
        graph_data=G.data.astype(np.float32),
        graph_indices=G.indices.astype(np.int32),
        graph_indptr=G.indptr.astype(np.int64),
        graph_shape=np.asarray(G.shape, dtype=np.int64),
    )
    pred = OUT / f"{TAG}_pred.npz"
    np.savez_compressed(
        pred, genes=np.asarray(pred_genes, dtype=str),
        r=np.asarray(r, dtype=np.float32),
        b=np.asarray(b, dtype=np.float32),
        cells=cells, target_sum=np.asarray([ts], dtype=np.float64),
        library_size=lib, genes_selected=genes,
    )
    meta = dict(tag=TAG, input=str(PRE), n_cells=len(cells),
                n_genes=int(sel.sum()), n_vars=int(a.n_vars),
                target_sum=ts, runtime_s=round(time.time()-t0, 1))
    (OUT / f"{TAG}_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"wrote {field} and {pred}; selected={sel.sum()}")


if __name__ == "__main__":
    main()
