#!/usr/bin/env python3
"""BurstKin NB2D exact30 on the Arabidopsis root root object.

Input: canonical root pre object (`snrna_pre.h5ad`) plus the refined
annotation (`cell_annotation.csv`, 11 cell types).  Pipeline settings are the
frozen official-protocol call.

Outputs
-------
results/<tag>_field.npz
tables/edges_<tag>.csv
tables/metrics_<tag>.json
logs/<tag>.log

Usage: python run_burstkin_root.py
"""
from __future__ import annotations

import ast
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

BASE = Path(__file__).resolve().parents[3]
PLANT = BASE / "data/root"
PRE = PLANT / "cache/snrna_pre.h5ad"
ANN = PLANT / "cache/cell_annotation.csv"
ENGINE = Path(os.environ.get("BK_ENGINE",
                             BASE / "analysis/fig5/root_velo/scripts/"
                             "mem_engine.py"))
OUT = BASE / "analysis/edge_protocol"
RES, TAB, LOG = OUT / "results", OUT / "tables", OUT / "logs"
for d in (RES, TAB, LOG):
    d.mkdir(parents=True, exist_ok=True)

TAG = "root_burstkin_nb2d_exact30_seed0"
SEED = 0

_fh = open(LOG / f"{TAG}.log", "a", buffering=1)


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    _fh.write(line + "\n")


def tier_edges():
    src = ENGINE.read_text()

    def grab(name):
        m = re.search(name + r"\s*=\s*(\[.*?\])\n", src, re.S)
        return ast.literal_eval(m.group(1))

    return grab("TIER1"), grab("TIER2")


def main():
    import burstkin

    log(f"command: {sys.argv}")
    log(f"burstkin {burstkin.__version__}")

    a = ad.read_h5ad(PRE)
    ann = pd.read_csv(ANN, index_col=0)
    if not np.array_equal(np.asarray(a.obs_names, dtype=str),
                          np.asarray(ann.index, dtype=str)):
        raise AssertionError("cell_annotation.csv is not aligned to the object")
    a.obs["clusters"] = pd.Categorical(ann["cell_type"].astype(str))
    log(f"pre object {a.shape}; clusters={a.obs['clusters'].nunique()}; "
        f"spliced+unspliced={float(a.layers['spliced'].sum()) + float(a.layers['unspliced'].sum()):.0f}")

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
    log(f"pipeline done in {runtime / 60:.1f} min; n_genes={a.n_vars} "
        f"selected={int(np.sum(a.var['velocity_genes']))}")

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
    x_umap = np.asarray(a.obsm["X_umap"], dtype=np.float32)
    v_umap = np.asarray(a.obsm["velocity_umap"], dtype=np.float32)

    field = RES / f"{TAG}_field.npz"
    np.savez_compressed(
        field,
        V=V.astype(np.float32), Ms=Ms.astype(np.float32),
        Mu=Mu.astype(np.float32), genes=genes, cells=cells,
        clusters=clusters, x_umap=x_umap, velocity_umap=v_umap, knn30=knn,
        graph_data=G.data.astype(np.float32),
        graph_indices=G.indices.astype(np.int32),
        graph_indptr=G.indptr.astype(np.int64),
        graph_shape=np.asarray(G.shape, dtype=np.int64),
    )
    log(f"wrote {field} ({field.stat().st_size / 1e6:.1f} MB)")

    # ---- preliminary evaluation on the pre-registered lineage edges ----
    t1, t2 = tier_edges()
    edges = pd.DataFrame(
        [dict(edge_id=i, source=u, target=v, tier=1)
         for i, (u, v) in enumerate(t1, 1)]
        + [dict(edge_id=len(t1) + i, source=u, target=v, tier=2)
           for i, (u, v) in enumerate(t2, 1)])
    tr = burstkin.cluster_transitions(
        a, cluster_key="clusters",
        edges=edges[["edge_id", "source", "target"]])
    tr.edges.insert(0, "tier", edges["tier"].values)
    tr.edges.to_csv(TAB / f"edges_{TAG}.csv", index=False)
    pairs = list(zip(edges["source"].astype(str), edges["target"].astype(str)))
    scores, mean_cbd = burstkin.cross_boundary_correctness(
        a, "clusters", "velocity", pairs)
    n_eval = int(sum(np.isfinite(v) for v in scores.values()))
    out = dict(tr.summary)
    out.update(meta)
    out.update(mean_cbd=float(mean_cbd),
               n_edges_cbdir_evaluable=n_eval,
               edges=pairs)
    (TAB / f"metrics_{TAG}.json").write_text(
        json.dumps(out, indent=2, default=float))
    log("evaluation: " + json.dumps(
        {k: tr.summary[k] for k in
         ("auc", "correct", "reverse", "undirected", "missing")},
        default=float) + f"; CBDir={mean_cbd:.4f} ({n_eval}/{len(pairs)})")
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("FAILED:\n" + traceback.format_exc())
        raise
