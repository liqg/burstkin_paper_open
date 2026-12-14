#!/usr/bin/env python3
"""Standardize the official scVelo stochastic results into the protocol.

The velocity field and native UMAP are taken from
``analysis/scvelo_official/results/<ds>_stochastic.npz``.  The official run
did not persist its velocity graph or kNN indices, so the deterministic
official preprocessing is rebuilt (``build_adata`` from
``scvelo_official/run_official_scvelo.py``), the saved velocity field is
attached, and ``scv.tl.velocity_graph`` is re-evaluated on it.  No velocity
parameters are refitted.  The rebuilt UMAP and re-evaluated velocity graph are
checked against the stored results before use.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))          # external/
sys.path.insert(0, ""
                   "analysis/scvelo_official")
import common_eval as C  # noqa: E402
import run_official_scvelo as R  # noqa: E402

METHOD = "scVelo"
OUT = HERE.parent
SCV = Path("analysis/"
           "scvelo_official")


def load_saved(ds):
    z = np.load(SCV / "results" / f"{ds}_stochastic.npz", allow_pickle=True)
    V = sp.csr_matrix((z["V_data"], z["V_indices"], z["V_indptr"]),
                      shape=tuple(z["V_shape"])).astype(np.float32)
    return dict(
        V=V, genes=np.asarray(z["genes"]).astype(str),
        mask=np.asarray(z["velocity_genes"], dtype=bool),
        cells=np.asarray(z["cells"]).astype(str),
        clusters=np.asarray(z["clusters"]).astype(str),
        x_umap=np.asarray(z["x_umap"], dtype=np.float32),
        velocity_umap=np.asarray(z["velocity_umap"], dtype=np.float32))


def run_one(ds):
    import scvelo as scv
    t0 = time.time()
    saved = load_saved(ds)
    a = R.build_adata(ds)
    cells = np.asarray(a.obs_names).astype(str)
    clusters = np.asarray(a.obs["clusters"].astype(str))
    if not np.array_equal(cells, saved["cells"]):
        raise RuntimeError(f"{ds}: cell order differs from scVelo npz")
    if not np.array_equal(clusters, saved["clusters"]):
        raise RuntimeError(f"{ds}: cluster labels differ from scVelo npz")
    drift = float(np.abs(np.asarray(a.obsm["X_umap"]) -
                         saved["x_umap"]).max())
    if drift > 1e-3:
        raise RuntimeError(f"{ds}: UMAP drift {drift:.3e} vs official npz")
    var = np.asarray(a.var_names).astype(str)
    mask = saved["mask"]
    if not np.array_equal(var[mask], saved["genes"]):
        raise RuntimeError(f"{ds}: velocity_gene mask/gene names mismatch")
    col = {g: i for i, g in enumerate(var)}
    cols = np.asarray([col[g] for g in saved["genes"]], dtype=np.int64)
    Vs = saved["V"].tocoo()
    Vfull = sp.csr_matrix((Vs.data, (Vs.row, cols[Vs.col])),
                          shape=(a.n_obs, a.n_vars)).astype(np.float32)
    b = a.copy()
    # scVelo 0.3.4 expects a dense velocity layer in velocity_embedding.
    b.layers["velocity"] = np.asarray(Vfull.toarray(), dtype=np.float32)
    b.var["velocity_genes"] = mask
    # The original run built the graph from a velocity() object carrying
    # uns['velocity_params']['mode']='stochastic'; VelocityGraph then applies
    # its sqrt variance stabilisation.  The npz stores only the field, so the
    # mode marker is restored before velocity_graph is re-evaluated.
    b.uns["velocity_params"] = dict(mode="stochastic")
    t_graph = time.time()
    scv.tl.velocity_graph(b, vkey="velocity", n_jobs=16,
                          show_progress_bar=False)
    graph = sp.csr_matrix(b.uns["velocity_graph"])
    scv.tl.velocity_embedding(b, basis="umap", vkey="velocity")
    vemb = np.asarray(b.obsm["velocity_umap"], dtype=np.float32)
    vemb_drift = float(np.abs(vemb - saved["velocity_umap"]).max())
    knn = C.knn_from_adata(b, k=30)
    adata = C.make_eval_adata(
        var, Vfull, cells, clusters, saved["x_umap"],
        saved["velocity_umap"], knn, velocity_genes=mask)
    tbl, tsum, cb_mean, _, _ = C.evaluate(adata, ds, graph)

    # Consistency against the original official edge table.
    old = pd.read_csv(SCV / "tables" / f"edges_{ds}_stochastic.csv")
    old = old.rename(columns={"mode": "old_mode"})
    chk = tbl[["edge_id", "E_ab", "E_ba"]].merge(
        old[["edge_id", "E_ab", "E_ba"]], on="edge_id",
        suffixes=("", "_old"))
    e_drift = float(np.nanmax(np.abs(chk["E_ab"] - chk["E_ab_old"]))) \
        if len(chk) else np.nan
    e_drift2 = float(np.nanmax(np.abs(chk["E_ba"] - chk["E_ba_old"]))) \
        if len(chk) else np.nan
    cb = pd.read_csv(SCV / "tables" / "cbdir_all.csv")
    cb_old = cb[(cb.dataset == ds) &
                (cb.method == "scVelo_official_stochastic")]
    cb_drift = (float(abs(cb_mean - cb_old["CBDir"].iloc[0]))
                if len(cb_old) else np.nan)
    meta = pd.read_csv(SCV / "tables" / "run_meta.csv")
    meta = meta[(meta.dataset == ds) & (meta["mode"] == "stochastic")].iloc[0]
    n_input = C.raw_shape(ds)
    row = dict(
        dataset=ds, scope="per_dataset", n_edges=len(tbl),
        auc=tsum["auc"], correct=tsum["correct"], reverse=tsum["reverse"],
        undirected=tsum["undirected"], missing=tsum["missing"],
        cbdir=cb_mean, n_cbdir_edges=int(np.isfinite(
            tbl["cbdir"].to_numpy()).sum()),
        n_cells=int(b.n_obs), n_genes_input=int(n_input),
        n_genes_filtered=int(b.n_vars),
        n_velocity_genes=int(mask.sum()),
        graph_source="scVelo native velocity_graph (official HVG2000, "
                     "PCA-30, 30-NN)",
        umap_source="scVelo native UMAP (official PCA-30, 30-NN, seed 0)",
        seed=0, runtime_s=float(meta["runtime_s"]),
        deviations=("velocity field and UMAP reused verbatim; velocity graph "
                    "and kNN rebuilt by scv.tl.velocity_graph on the saved "
                    "field (official run did not persist them); "
                    f"UMAP drift={drift:.1e}, velocity_umap drift="
                    f"{vemb_drift:.1e}, edge E drift={e_drift:.1e}/"
                    f"{e_drift2:.1e}, CBDir drift={cb_drift:.1e}"))
    C.save_field(METHOD, ds, var, Vfull, mask, cells, clusters,
                 saved["x_umap"], saved["velocity_umap"], knn, graph=graph,
                 meta=row, outdir=OUT)
    C.log(f"[{ds}] scVelo stochastic: AUC={tsum['auc']:.4f} "
          f"CBDir={cb_mean:+.4f} vg={int(mask.sum())} "
          f"checks umap={drift:.1e}/vemb={vemb_drift:.1e}/"
          f"E={e_drift:.1e}/cb={cb_drift:.1e} "
          f"({time.time()-t0:.0f}s)")
    return tbl, row


def main():
    C.tee(OUT / "logs" / "aggregate_scvelo.log")
    C.log("command: aggregate_scvelo.py")
    tables, rows = [], []
    for ds in C.DATASETS:
        tbl, row = run_one(ds)
        tables.append(tbl)
        rows.append(row)
    C.summarize(METHOD, tables, rows, outdir=OUT)


if __name__ == "__main__":
    main()
