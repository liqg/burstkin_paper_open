#!/usr/bin/env python3
"""Evaluate the saved cell2fate outputs with the burstkin metrics.

Runs in the uv Python 3.11 environment (cell2fate itself runs in .venv-c2f).
The cell2fate run saves its velocity field, fitted spliced mean (Ms), latent
module representation, 30-NN connectivities/kNN and UMAP.  Here
``burstkin.velocity_graph`` converts the field into the evaluation graph on
cell2fate's own representation, ``burstkin.velocity_embedding`` projects it,
and the standard AUC/strict/CBDir functions are applied.

Usage: evaluate_cell2fate.py [--smoke] [dataset ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import common_eval as C  # noqa: E402

OUT = HERE.parent
RES = OUT / "results"
METHOD = "cell2fate"


def run_one(ds):
    import anndata as ad
    import burstkin
    z = np.load(RES / f"{ds}_cell2fate_raw.npz", allow_pickle=True)
    meta = json.loads((RES / f"{ds}_cell2fate_raw.json").read_text())
    genes = np.asarray(z["genes"]).astype(str)
    cells = np.asarray(z["cells"]).astype(str)
    clusters = np.asarray(z["clusters"]).astype(str)
    V = sp.csr_matrix((z["velocity_data"], z["velocity_indices"],
                       z["velocity_indptr"]),
                      shape=tuple(z["velocity_shape"])).astype(np.float32)
    Ms = np.asarray(z["ms"], dtype=np.float32)
    conn = sp.csr_matrix((z["conn_data"], z["conn_indices"],
                          z["conn_indptr"]), shape=tuple(z["conn_shape"]))
    x_umap = np.asarray(z["x_umap"], dtype=np.float32)
    knn = np.asarray(z["knn30"], dtype=np.int64)
    a = ad.AnnData(X=sp.csr_matrix((len(cells), len(genes)),
                                   dtype=np.float32))
    a.obs_names = cells
    a.var_names = genes
    a.obs["clusters"] = pd.Categorical(clusters)
    a.obsm["X_umap"] = x_umap
    a.obsp["connectivities"] = conn
    a.layers["velocity"] = V
    a.layers["Ms"] = Ms
    a.var["velocity_genes"] = np.ones(len(genes), dtype=bool)
    a.uns["neighbors"] = {"indices": knn}
    graph = burstkin.velocity_graph(a, graph_key="connectivities",
                                    two_hop=True)
    vemb = burstkin.velocity_embedding(a, basis="umap")
    tbl, tsum, cb_mean, _, _ = C.evaluate(a, ds, graph)
    row = dict(
        dataset=ds, scope="per_dataset", n_edges=len(tbl),
        auc=tsum["auc"], correct=tsum["correct"], reverse=tsum["reverse"],
        undirected=tsum["undirected"], missing=tsum["missing"],
        cbdir=cb_mean, n_cbdir_edges=int(np.isfinite(
            tbl["cbdir"].to_numpy()).sum()),
        n_cells=int(len(cells)), n_genes_input=meta["n_genes_input"],
        n_genes_filtered=int(len(genes)),
        n_velocity_genes=int(len(genes)),
        graph_source="cell2fate latent-module 30-NN connectivities; "
                     "burstkin.velocity_graph on fitted spliced mean",
        umap_source="UMAP from z-scored cell2fate module activations "
                    "(10 modules, 30-NN, seed 0)",
        seed=meta["seed"], runtime_s=meta["runtime_s"],
        deviations="cell2fate has no native UMAP or velocity graph: "
                   "evaluation uses its official module-activation latent "
                   "representation; no velocity-gene gate (all 2000 model "
                   "genes); all cells kept (official helper subsamples 300 "
                   "per cluster)" + (
                       "; lr lowered to 0.005 after non-finite output"
                       if meta["lr"] != 0.01 else ""))
    C.save_field(METHOD, ds, genes, V, np.ones(len(genes), dtype=bool),
                 cells, clusters, x_umap, vemb, knn, graph=graph,
                 meta=row, outdir=OUT)
    C.log(f"[{ds}] cell2fate: AUC={tsum['auc']:.4f} "
          f"CBDir={cb_mean:+.4f} genes={len(genes)} "
          f"({meta['runtime_s']:.0f}s training)")
    return tbl, row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    C.tee(OUT / "logs" / "evaluate_cell2fate.log")
    todo = args.datasets or (["pancreas"] if args.smoke else C.DATASETS)
    C.log("command: evaluate_cell2fate.py " + " ".join(todo))
    tables, rows = [], []
    for ds in todo:
        tbl, row = run_one(ds)
        tables.append(tbl)
        rows.append(row)
    if len(rows) == len(C.DATASETS):
        C.summarize(METHOD, tables, rows, outdir=OUT)
    else:
        tabdir = OUT / "tables"
        tabdir.mkdir(parents=True, exist_ok=True)
        for t, r in zip(tables, rows):
            t.to_csv(tabdir / f"edges_{r['dataset']}_{METHOD}.csv",
                     index=False)
        pd.DataFrame(rows).to_csv(
            tabdir / f"partial_{'_'.join(todo)}_{METHOD}.csv", index=False)


if __name__ == "__main__":
    main()
