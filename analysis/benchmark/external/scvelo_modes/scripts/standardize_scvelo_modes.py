#!/usr/bin/env python3
"""Standardize the official scVelo deterministic and dynamical results.

The official run (``scvelo_official/run_official_scvelo.py``) fitted the
velocity fields and saved them, but did not persist the velocity graph or the
kNN indices.  No model is refitted here.  For every dataset x mode the official
preprocessing is rebuilt with ``run_official_scvelo.build_adata``, the saved
velocity field is attached, and ``scv.tl.velocity_graph`` / ``velocity_embedding``
are re-evaluated on it.  The saved field is restored under
``uns['velocity_params']['mode']`` so that the sqrt variance stabilisation is
applied exactly as in the official run (True for stochastic only; False for
deterministic and dynamical).

Every rebuilt quantity is checked against the official artefacts before it is
used:

    cell order / cluster labels / velocity-gene mask   exact
    rebuilt UMAP vs saved x_umap                       < TOL_UMAP
    recomputed velocity_umap vs saved                  < TOL_VEMB
    velocity-graph nnz vs run_meta.csv                 exact
    edge E vs tables/edges_<ds>_<mode>.csv             < TOL_EDGE
    CBDir vs tables/cbdir_all.csv                      < TOL_CBDIR

Any check above tolerance aborts the job with a RuntimeError; nothing is
silently accepted.

Usage (one process per dataset, both modes; runs are CPU only):

    python standardize_scvelo_modes.py --datasets pancreas
    python standardize_scvelo_modes.py --summarize-only

Outputs (per dataset x mode):
    results/<ds>_<mode>.npz|.json            requested mode-named alias
    results/<ds>_scVelo_<mode>.npz|.json     canonical save_field output
    tables/edges_<ds>_<mode>.csv             requested mode-named alias
    tables/edges_<ds>_scVelo_<mode>.csv      canonical per-dataset edge table
    tables/summary_scVelo_<mode>.csv         per-dataset + pooled/macro
    logs/                                    run log
"""
from __future__ import annotations

import argparse
import json
import shutil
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

OUT = HERE.parent
SCV = Path("analysis/"
           "scvelo_official")
MODES = ["deterministic", "dynamical"]
METHOD = {"deterministic": "scVelo_deterministic",
          "dynamical": "scVelo_dynamical"}

# Numeric drift acceptance levels.  The official stochastic standardization
# observed UMAP/velocity_umap drift 0, edge-E drift <= 1.8e-15 and CBDir drift
# <= 6.6e-9; the same levels are used here.
TOL_UMAP = 1e-3
TOL_VEMB = 1e-3
TOL_EDGE = 1e-6
TOL_CBDIR = 1e-6


def load_saved(ds, mode):
    z = np.load(SCV / "results" / f"{ds}_{mode}.npz", allow_pickle=True)
    V = sp.csr_matrix((z["V_data"], z["V_indices"], z["V_indptr"]),
                      shape=tuple(z["V_shape"])).astype(np.float32)
    return dict(
        V=V, genes=np.asarray(z["genes"]).astype(str),
        mask=np.asarray(z["velocity_genes"], dtype=bool),
        cells=np.asarray(z["cells"]).astype(str),
        clusters=np.asarray(z["clusters"]).astype(str),
        x_umap=np.asarray(z["x_umap"], dtype=np.float32),
        velocity_umap=np.asarray(z["velocity_umap"], dtype=np.float32))


def official_meta(ds, mode):
    meta = pd.read_csv(SCV / "tables" / "run_meta.csv")
    return meta[(meta.dataset == ds) & (meta["mode"] == mode)].iloc[0]


def run_one(ds, mode, a, n_jobs=16):
    import scvelo as scv
    t0 = time.time()
    method = METHOD[mode]
    saved = load_saved(ds, mode)

    # ---- rebuilt official preprocessing checks -------------------------
    cells = np.asarray(a.obs_names).astype(str)
    clusters = np.asarray(a.obs["clusters"].astype(str))
    if not np.array_equal(cells, saved["cells"]):
        raise RuntimeError(f"{ds}/{mode}: cell order differs from scVelo npz")
    if not np.array_equal(clusters, saved["clusters"]):
        raise RuntimeError(f"{ds}/{mode}: cluster labels differ from scVelo npz")
    drift = float(np.abs(np.asarray(a.obsm["X_umap"]) - saved["x_umap"]).max())
    if drift > TOL_UMAP:
        raise RuntimeError(
            f"{ds}/{mode}: UMAP drift {drift:.3e} > {TOL_UMAP:.0e}")
    var = np.asarray(a.var_names).astype(str)
    mask = saved["mask"]
    if mask.shape[0] != a.n_vars:
        raise RuntimeError(
            f"{ds}/{mode}: velocity-gene mask length {mask.shape[0]} != "
            f"n_vars {a.n_vars}")
    if not np.array_equal(var[mask], saved["genes"]):
        raise RuntimeError(f"{ds}/{mode}: velocity_gene mask/gene names mismatch")
    if saved["V"].shape != (a.n_obs, int(mask.sum())):
        raise RuntimeError(
            f"{ds}/{mode}: saved velocity shape {saved['V'].shape} does not "
            f"match (n_obs, n_velocity_genes)")

    # ---- attach saved field, restore the official mode marker ----------
    col = {g: i for i, g in enumerate(var)}
    cols = np.asarray([col[g] for g in saved["genes"]], dtype=np.int64)
    Vs = saved["V"].tocoo()
    Vfull = sp.csr_matrix((Vs.data, (Vs.row, cols[Vs.col])),
                          shape=(a.n_obs, a.n_vars)).astype(np.float32)
    b = a.copy()
    # scVelo 0.3.4 expects a dense velocity layer in velocity_embedding.
    b.layers["velocity"] = np.asarray(Vfull.toarray(), dtype=np.float32)
    b.var["velocity_genes"] = mask
    # VelocityGraph reads uns['velocity_params']['mode'] to decide whether to
    # apply sqrt variance stabilisation (stochastic=True; det/dyn=False).
    # The npz stores only the field, so the marker is restored here.
    b.uns["velocity_params"] = dict(mode=mode)

    t_graph = time.time()
    scv.tl.velocity_graph(b, vkey="velocity", n_jobs=n_jobs,
                          show_progress_bar=False)
    graph = sp.csr_matrix(b.uns["velocity_graph"])
    scv.tl.velocity_embedding(b, basis="umap", vkey="velocity")
    vemb = np.asarray(b.obsm["velocity_umap"], dtype=np.float32)
    vemb_drift = float(np.abs(vemb - saved["velocity_umap"]).max())
    if vemb_drift > TOL_VEMB:
        raise RuntimeError(
            f"{ds}/{mode}: velocity_umap drift {vemb_drift:.3e} > "
            f"{TOL_VEMB:.0e}")
    meta_official = official_meta(ds, mode)
    nnz_official = int(meta_official["velocity_graph_nnz"])
    if graph.nnz != nnz_official:
        raise RuntimeError(
            f"{ds}/{mode}: velocity-graph nnz {graph.nnz} != official "
            f"{nnz_official}")
    graph_s = time.time() - t_graph

    knn = C.knn_from_adata(b, k=30)
    adata = C.make_eval_adata(
        var, Vfull, cells, clusters, saved["x_umap"],
        saved["velocity_umap"], knn, velocity_genes=mask)
    tbl, tsum, cb_mean, _, _ = C.evaluate(adata, ds, graph)

    # ---- consistency against the original official artefacts -----------
    old = pd.read_csv(SCV / "tables" / f"edges_{ds}_{mode}.csv")
    old = old.rename(columns={"mode": "old_mode"})
    chk = tbl[["edge_id", "E_ab", "E_ba"]].merge(
        old[["edge_id", "E_ab", "E_ba"]], on="edge_id",
        suffixes=("", "_old"))
    e_drift = float(np.nanmax(np.abs(chk["E_ab"] - chk["E_ab_old"]))) \
        if len(chk) else np.nan
    e_drift2 = float(np.nanmax(np.abs(chk["E_ba"] - chk["E_ba_old"]))) \
        if len(chk) else np.nan
    if not np.isfinite(e_drift) or e_drift > TOL_EDGE or e_drift2 > TOL_EDGE:
        raise RuntimeError(
            f"{ds}/{mode}: edge E drift {e_drift:.3e}/{e_drift2:.3e} > "
            f"{TOL_EDGE:.0e}")
    cb = pd.read_csv(SCV / "tables" / "cbdir_all.csv")
    cb_old = cb[(cb.dataset == ds) &
                (cb.method == f"scVelo_official_{mode}")]
    if not len(cb_old):
        raise RuntimeError(f"{ds}/{mode}: no official CBDir reference row")
    cb_drift = float(abs(cb_mean - cb_old["CBDir"].iloc[0]))
    if cb_drift > TOL_CBDIR:
        raise RuntimeError(
            f"{ds}/{mode}: CBDir drift {cb_drift:.3e} > {TOL_CBDIR:.0e}")

    n_input = C.raw_shape(ds)
    row = dict(
        dataset=ds, scope="per_dataset", n_edges=int(len(tbl)),
        auc=float(tsum["auc"]), correct=int(tsum["correct"]),
        reverse=int(tsum["reverse"]),
        undirected=int(tsum["undirected"]),
        missing=int(tsum["missing"]),
        cbdir=float(cb_mean),
        n_cbdir_edges=int(np.isfinite(tbl["cbdir"].to_numpy()).sum()),
        n_cells=int(b.n_obs), n_genes_input=int(n_input),
        n_genes_filtered=int(b.n_vars),
        n_velocity_genes=int(mask.sum()),
        graph_source=(f"scVelo native velocity_graph (official HVG2000, "
                      f"PCA-30, 30-NN; mode={mode}, sqrt_transform="
                      f"{mode == 'stochastic'})"),
        umap_source="scVelo native UMAP (official PCA-30, 30-NN, seed 0)",
        seed=0, runtime_s=float(meta_official["runtime_s"]),
        graph_runtime_s=float(graph_s),
        graph_nnz=int(graph.nnz),
        graph_nnz_official=nnz_official,
        umap_drift=drift,
        velocity_umap_drift=vemb_drift,
        edge_E_drift_ab=e_drift,
        edge_E_drift_ba=e_drift2,
        cbdir_drift=cb_drift,
        deviations=(
            "velocity field and UMAP reused verbatim; velocity graph and kNN "
            "rebuilt by scv.tl.velocity_graph on the saved field with "
            f"uns['velocity_params']={{'mode': '{mode}'}} (official run did "
            "not persist them); "
            f"UMAP drift={drift:.1e}, velocity_umap drift={vemb_drift:.1e}, "
            f"graph nnz={graph.nnz} (official {nnz_official}), "
            f"edge E drift={e_drift:.1e}/{e_drift2:.1e}, "
            f"CBDir drift={cb_drift:.1e}"))

    C.save_field(method, ds, var, Vfull, mask, cells, clusters,
                 saved["x_umap"], saved["velocity_umap"], knn, graph=graph,
                 meta=row, outdir=OUT)
    # Mode-named aliases requested by the protocol task (identical content).
    for suffix in (".npz", ".json"):
        shutil.copy2(OUT / "results" / f"{ds}_{method}{suffix}",
                     OUT / "results" / f"{ds}_{mode}{suffix}")
    tbl.to_csv(OUT / "tables" / f"edges_{ds}_{method}.csv", index=False)
    tbl.to_csv(OUT / "tables" / f"edges_{ds}_{mode}.csv", index=False)

    C.log(f"[{ds}] scVelo {mode}: AUC={tsum['auc']:.4f} "
          f"CBDir={cb_mean:+.4f} vg={int(mask.sum())} "
          f"checks umap={drift:.1e}/vemb={vemb_drift:.1e}/"
          f"nnz={graph.nnz}/E={e_drift:.1e}/{e_drift2:.1e}/"
          f"cb={cb_drift:.1e} graph={graph_s:.0f}s "
          f"total={time.time()-t0:.0f}s")
    return tbl, row


def summarize_all():
    for mode in MODES:
        method = METHOD[mode]
        tables, rows = [], []
        for ds in C.DATASETS:
            tbl = pd.read_csv(OUT / "tables" / f"edges_{ds}_{method}.csv")
            with open(OUT / "results" / f"{ds}_{method}.json",
                      encoding="utf-8") as fh:
                rows.append(json.load(fh))
            tables.append(tbl)
        C.summarize(method, tables, rows, outdir=OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(C.DATASETS))
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if args.summarize_only:
        C.tee(OUT / "logs" / "summarize_scvelo_modes.log")
        summarize_all()
        C.log("summary done")
        return

    tag = "_".join(args.datasets)
    C.tee(OUT / "logs" / f"standardize_{tag}.log")
    C.log(f"command: standardize_scvelo_modes.py --datasets {tag} "
          f"--modes {' '.join(args.modes)}")
    for ds in args.datasets:
        a = R.build_adata(ds)
        for mode in args.modes:
            run_one(ds, mode, a, n_jobs=args.n_jobs)
        del a
    C.log("dataset runs done")


if __name__ == "__main__":
    main()
