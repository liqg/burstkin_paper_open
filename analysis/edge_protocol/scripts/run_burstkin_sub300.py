#!/usr/bin/env python3
"""BurstKin NB2D exact30 on the gastrulation sub300 atlas.

Uses the canonical sub300 pre object and exactly the frozen official-protocol
pipeline settings (same call as the five-dataset run).

Outputs
-------
results/<tag>_field.npz     velocity / Ms / Mu / genes / graph / labels
tables/t1_<tag>.csv         T1 direction table (old evaluation)
tables/paga54_<tag>.csv     PAGA54 direction table (old evaluation)
tables/metrics_<tag>.json   summary metrics
logs/<tag>.log              run log

Usage: python run_burstkin_sub300.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

BASE = Path(__file__).resolve().parents[3]
PAPER = BASE
PRE = (Path(os.environ.get("BURSTKIN_DATA", BASE / "data")) /
       "gastrulation_sub300/gastrulation_sub300_pre.h5ad")
OUT = PAPER / "analysis/edge_protocol"
RES, TAB, LOG = OUT / "results", OUT / "tables", OUT / "logs"
for d in (RES, TAB, LOG):
    d.mkdir(parents=True, exist_ok=True)

TAG = "sub300_burstkin_nb2d_exact30_seed0"
PAGA = (Path(os.environ.get("BURSTKIN_DATA", BASE / "data")) /
        "sub300/paga54_all_method_orientations.csv")
SEED = 0

_fh = open(LOG / f"{TAG}.log", "a", buffering=1)


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    _fh.write(line + "\n")


def main():
    import burstkin

    log(f"command: {sys.argv}")
    log(f"burstkin {burstkin.__version__}")
    a = ad.read_h5ad(PRE)
    log(f"pre object {a.shape}; clusters={a.obs['clusters'].nunique()}; "
        f"layers={sorted(a.layers.keys())}")

    t0 = time.time()
    a = burstkin.run_velocity_pipeline(
        a,
        model_name="NB2D",
        method="exact",
        n_top_genes=2000,
        n_pca=50,
        feature_n_neighbors=200,
        velocity_n_neighbors=30,
        max_epochs=600,
        min_pcnt=0.02,
        moment_norm="per_layer",
        min_shared_counts=20,
        min_r2=0.01,
        min_gamma=0.01,
        max_genes=4000,
        libsize_correction=False,
        seed=SEED,
        deterministic=True,
        n_threads=16,
    )
    runtime = time.time() - t0
    meta = dict(a.uns.get("burstkin_pipeline", {}))
    meta.update(a.uns.get("burstkin_velocity", {}))
    meta.update(pipeline_runtime_s=round(runtime, 1))
    log(f"pipeline done in {runtime / 60:.1f} min; "
        f"n_genes={a.n_vars} selected={int(np.sum(a.var['velocity_genes']))}")

    sel = np.asarray(a.var["velocity_genes"], dtype=bool)
    genes = np.asarray(a.var_names, dtype=str)[sel]
    cells = np.asarray(a.obs_names, dtype=str)
    V = sp.csr_matrix(a.layers["velocity"])[:, sel].toarray()
    Ms = sp.csr_matrix(a.layers["Ms"])[:, sel].toarray()
    Mu = sp.csr_matrix(a.layers["Mu"])[:, sel].toarray()
    G = sp.csr_matrix(a.uns["velocity_graph"]).tocsr()
    knn = np.asarray(a.uns["neighbors"]["indices"], dtype=np.int64)
    if knn.shape[1] != 30:
        raise ValueError(f"expected exact30, got {knn.shape}")
    clusters = np.asarray(a.obs["clusters"].astype(str))
    stage = np.asarray(a.obs["stage"].astype(str))
    x_umap = np.asarray(a.obsm["X_umap"], dtype=np.float32)
    v_umap = np.asarray(a.obsm["velocity_umap"], dtype=np.float32)

    field = RES / f"{TAG}_field.npz"
    np.savez_compressed(
        field,
        V=V.astype(np.float32), Ms=Ms.astype(np.float32),
        Mu=Mu.astype(np.float32), genes=genes, cells=cells,
        clusters=clusters, stage=stage, x_umap=x_umap,
        velocity_umap=v_umap, knn30=knn,
        graph_data=G.data.astype(np.float32),
        graph_indices=G.indices.astype(np.int32),
        graph_indptr=G.indptr.astype(np.int64),
        graph_shape=np.asarray(G.shape, dtype=np.int64),
    )
    log(f"wrote {field} ({field.stat().st_size / 1e9:.2f} GB)")

    # ---- old evaluation: T1 + PAGA54 on this field --------------------
    sys.path.insert(0, str(PAPER / "analysis/"
                                "gastrulation_sub300_unified_hvg2000/scripts"))
    import eval_lib as E

    cats = list(pd.Categorical(clusters).categories)
    codes = pd.Categorical(clusters, categories=cats).codes
    n_cats = len(cats)
    counts = np.bincount(codes, minlength=n_cats).astype(np.float64)
    frac = counts / counts.sum()
    Cmat = sp.csr_matrix((np.ones(len(codes), dtype=np.float32),
                          (np.arange(len(codes)), codes)),
                         shape=(len(codes), n_cats))
    rowsum = np.asarray(G.sum(axis=1)).ravel()
    rs = np.where(rowsum > 0, rowsum, 1.0)
    M = np.asarray((Cmat.T @ G.multiply(1.0 / rs[:, None]) @ Cmat)
                   .todense(), dtype=np.float64)
    row = M.sum(axis=1, keepdims=True)
    M = np.divide(M, row, out=np.zeros_like(M), where=row > 0)

    stages = list(pd.Categorical(stage).categories)
    st_codes = pd.Categorical(stage, categories=stages).codes
    stage_auc, _ = E.stage_auc_sub300(codes, st_codes, n_cats, len(stages))
    paga_edges = E.paga54_edges(PAGA)
    out, p54, t1, e6, _, _ = E.evaluate_M(
        M, cats, frac, stage_auc, paga_edges)

    t1.to_csv(TAB / f"t1_{TAG}.csv", index=False)
    p54.to_csv(TAB / f"paga54_{TAG}.csv", index=False)
    (TAB / f"metrics_{TAG}.json").write_text(
        json.dumps(out, indent=2, default=float))
    meta.update({k: v for k, v in out.items() if not isinstance(v, dict)})
    (TAB / f"meta_{TAG}.json").write_text(
        json.dumps(meta, indent=2, default=float))
    log("evaluation: " + json.dumps(
        {k: out[k] for k in ("T1_correct", "T1_reverse", "T1_undirected",
                             "early6_correct", "edges54_directed",
                             "edges54_undirected")}, default=float))
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("FAILED:\n" + traceback.format_exc())
        raise
