#!/usr/bin/env python3
"""Official velocyto residual model, evaluated on the BurstKin exact-30 graph.

Velocity estimation is the official velocyto 0.17.17 flow on all genes:

    VelocytoLoom -> normalize(which='both') -> perform_PCA(50)
    -> knn_imputation(k=30, n_pca_dims=50) -> fit_gammas()
    -> filter_genes_good_fit(minR=0.1, min_gamma=0.01)
    -> predict_U() -> calculate_velocity(kind='residual')

Evaluation deviation (confirmed in ANALYSIS_PLAN section 5): the evaluation
graph/UMAP is the BurstKin common exact-30 object.  ``burstkin.build_graph``
is run on the raw data (no training, no burst parameter inference),
``burstkin.run_moments`` supplies the common Ms, and
``burstkin.velocity_graph`` converts velocyto's velocity field into the
evaluation graph.  AUC/strict and CBDir then use the standard burstkin
functions.

Usage: run_velocyto.py [dataset ...]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))          # external/
import common_eval as C  # noqa: E402

OUT = HERE.parent
COMMON = OUT / "common"
LOOM_DIR = Path("/tmp/benchmark_velocyto_loom")
MIN_R = 0.1
MIN_GAMMA = 0.01
N_PCS = 50
KNN = 30


def install_numpy_aliases():
    for alias, value in [("NAN", np.nan), ("NINF", -np.inf), ("PINF", np.inf),
                         ("float", float), ("int", int), ("bool", bool),
                         ("object", object)]:
        if not hasattr(np, alias):
            setattr(np, alias, value)


def write_loom(path, S, U, cells, genes, block=500):
    import h5py
    n_cells, n_genes = S.shape
    Sc, Uc = S.tocsc(), U.tocsc()
    dt = h5py.special_dtype(vlen=str)
    with h5py.File(path, "w") as f:
        ag = f.create_group("attrs")
        ag.create_dataset("LOOM_SPEC_VERSION", data="3.0.0", dtype=dt)
        ag.create_dataset("CreationDate", data=time.strftime("%Y-%m-%d"),
                          dtype=dt)
        dm = f.create_dataset("matrix", shape=(n_genes, n_cells),
                              dtype=np.float32)
        lg = f.create_group("layers")
        dsl = lg.create_dataset("spliced", shape=(n_genes, n_cells),
                                dtype=np.float32)
        dsu = lg.create_dataset("unspliced", shape=(n_genes, n_cells),
                                dtype=np.float32)
        dsa = lg.create_dataset("ambiguous", shape=(n_genes, n_cells),
                                dtype=np.float32)
        f.create_dataset("row_attrs/Gene",
                         data=np.asarray(genes, dtype=object), dtype=dt)
        f.create_dataset("col_attrs/CellID",
                         data=np.asarray(cells, dtype=object), dtype=dt)
        for g0 in range(0, n_genes, block):
            g1 = min(g0 + block, n_genes)
            sb = np.asarray(Sc[:, g0:g1].todense(), dtype=np.float32).T
            ub = np.asarray(Uc[:, g0:g1].todense(), dtype=np.float32).T
            dm[g0:g1, :] = sb
            dsl[g0:g1, :] = sb
            dsu[g0:g1, :] = ub
            dsa[g0:g1, :] = 0.0
        f.flush()


def build_common(ds):
    import anndata as ad
    import burstkin
    raw = ad.read_h5ad(C.RAW[ds])
    key = C.CLUSTER_KEY[ds]
    common = ad.AnnData(
        X=sp.csr_matrix((raw.n_obs, raw.n_vars), dtype=np.float32),
        obs=raw.obs.copy(), var=raw.var.copy())
    common.obs_names = raw.obs_names.astype(str)
    common.var_names = raw.var_names.astype(str)
    common.layers["spliced"] = sp.csr_matrix(raw.layers["spliced"])
    common.layers["unspliced"] = sp.csr_matrix(raw.layers["unspliced"])
    common.obs["clusters"] = raw.obs[key].astype(str).values
    burstkin.build_graph(
        common, method="exact", n_top_genes=2000, n_pca=N_PCS,
        feature_n_neighbors=200, velocity_n_neighbors=KNN,
        compute_umap=True, random_state=0)
    burstkin.run_moments(common, n_pcs=N_PCS, n_neighbors=KNN)
    return common


def run_one(ds):
    import anndata as ad
    import burstkin
    import velocyto
    import loompy
    from velocyto import VelocytoLoom

    t_all = time.time()
    raw = ad.read_h5ad(C.RAW[ds])
    S = sp.csr_matrix(raw.layers["spliced"]).astype(np.float32)
    U = sp.csr_matrix(raw.layers["unspliced"]).astype(np.float32)
    cells = np.asarray(raw.obs_names).astype(str)
    genes = np.asarray(raw.var_names).astype(str)
    clusters = np.asarray(raw.obs[C.CLUSTER_KEY[ds]].astype(str))
    n_cells, n_genes = S.shape
    C.log(f"[{ds}] velocyto {velocyto.__version__}, "
          f"loompy {loompy.__version__}; {n_cells} x {n_genes}")
    install_numpy_aliases()
    LOOM_DIR.mkdir(parents=True, exist_ok=True)
    loom_path = LOOM_DIR / f"{ds}.loom"
    if loom_path.exists():
        loom_path.unlink()
    t0 = time.time()
    write_loom(loom_path, S, U, cells, genes)
    C.log(f"[{ds}] loom written "
          f"({loom_path.stat().st_size / 1e6:.0f} MB, "
          f"{time.time() - t0:.0f}s)")
    del S, U

    t0 = time.time()
    vl = VelocytoLoom(str(loom_path))
    if vl.S.shape != (n_genes, n_cells):
        raise RuntimeError(f"{ds}: unexpected VelocytoLoom shape {vl.S.shape}")
    vl.normalize(which="both")
    vl.perform_PCA(n_components=N_PCS)
    vl.knn_imputation(k=KNN, pca_space=True, n_pca_dims=N_PCS,
                      n_jobs=16)
    C.log(f"[{ds}] normalize + PCA{N_PCS} + knn_imputation(k={KNN}) "
          f"({time.time() - t0:.0f}s)")
    t0 = time.time()
    vl.fit_gammas()
    n_fit = int(vl.gammas.shape[0])
    vl.filter_genes_good_fit(minR=MIN_R, min_gamma=MIN_GAMMA)
    good_genes = np.asarray(vl.ra["Gene"]).astype(str)
    n_good = int(good_genes.size)
    vl.predict_U()
    vl.calculate_velocity(kind="residual")
    vel = np.asarray(vl.velocity, dtype=np.float32)
    if vel.shape == (n_genes, n_cells):
        raise RuntimeError(f"{ds}: velocity has unfiltered gene dimension")
    if vel.shape == (n_good, n_cells):
        vel = vel.T
    if vel.shape != (n_cells, n_good):
        raise RuntimeError(f"{ds}: unexpected velocity shape {vel.shape}")
    n_nan = int((~np.isfinite(vel)).sum())
    vel = np.nan_to_num(vel, nan=0.0, posinf=0.0, neginf=0.0)
    C.log(f"[{ds}] fit/filter/predict/velocity: {n_fit} fit -> {n_good} "
          f"good-fit genes, nonfinite={n_nan} "
          f"({time.time() - t0:.0f}s)")

    gpos = {g: i for i, g in enumerate(genes)}
    cols = np.asarray([gpos[g] for g in good_genes], dtype=np.int64)
    Vfull = sp.csr_matrix((vel.ravel(), (
        np.repeat(np.arange(n_cells), n_good), np.tile(cols, n_cells))),
        shape=(n_cells, n_genes)).astype(np.float32)
    mask = np.zeros(n_genes, dtype=bool)
    mask[cols] = True

    t0 = time.time()
    common = build_common(ds)
    if not np.array_equal(np.asarray(common.obs_names).astype(str), cells):
        raise RuntimeError(f"{ds}: common object cell order differs")
    common.layers["velocity"] = Vfull
    common.var["velocity_genes"] = mask
    graph = burstkin.velocity_graph(common, graph_key="connectivities",
                                    two_hop=True)
    vemb = burstkin.velocity_embedding(common, basis="umap")
    knn = np.asarray(common.uns["velocity_neighbor_indices"], dtype=np.int64)
    C.log(f"[{ds}] common exact-30 graph built; graph_nnz={graph.nnz} "
          f"({time.time() - t0:.0f}s)")
    tbl, tsum, cb_mean, _, _ = C.evaluate(common, ds, graph)
    runtime = time.time() - t_all
    row = dict(
        dataset=ds, scope="per_dataset", n_edges=len(tbl),
        auc=tsum["auc"], correct=tsum["correct"], reverse=tsum["reverse"],
        undirected=tsum["undirected"], missing=tsum["missing"],
        cbdir=cb_mean, n_cbdir_edges=int(np.isfinite(
            tbl["cbdir"].to_numpy()).sum()),
        n_cells=int(n_cells), n_genes_input=int(n_genes),
        n_genes_filtered=int(n_good), n_velocity_genes=int(n_good),
        graph_source="BurstKin common exact-30 connectivities; "
                     "burstkin.velocity_graph on velocyto residual field",
        umap_source="BurstKin common exact-30 UMAP (evaluation deviation)",
        seed=0, runtime_s=round(runtime, 1),
        deviations="velocity estimation official (own PCA-50/kNN-30, "
                   "fit_gammas, good-fit gate, residual); evaluation "
                   "graph/UMAP is BurstKin common exact30; "
                   "velocyto 0.17.17 has perform_PCA (not PCA); "
                   "knn_imputation(k=30, n_pca_dims=50) used to build the "
                   "official smoothing")
    C.save_field("velocyto", ds, genes, Vfull, mask, cells, clusters,
                 np.asarray(common.obsm["X_umap"]),
                 np.asarray(common.obsm["velocity_umap"]), knn,
                 graph=graph, meta=row, outdir=OUT)

    cd = COMMON / ds
    cd.mkdir(parents=True, exist_ok=True)
    conn = sp.csr_matrix(common.obsp["connectivities"])
    np.savez_compressed(
        cd / "common_eval.npz",
        cells=cells, genes=genes, clusters=clusters,
        x_umap=np.asarray(common.obsm["X_umap"], dtype=np.float32),
        velocity_umap=np.asarray(common.obsm["velocity_umap"],
                                 dtype=np.float32),
        knn30=knn,
        genes_goodfit=good_genes, velocity_goodfit=vel,
        ms_goodfit=np.asarray(common.layers["Ms"])[:, cols].astype(np.float32),
        conn_data=conn.data.astype(np.float32),
        conn_indices=conn.indices.astype(np.int32),
        conn_indptr=conn.indptr.astype(np.int64),
        conn_shape=np.asarray(conn.shape, dtype=np.int64),
        graph_data=graph.data.astype(np.float32),
        graph_indices=graph.indices.astype(np.int32),
        graph_indptr=graph.indptr.astype(np.int64),
        graph_shape=np.asarray(graph.shape, dtype=np.int64))
    with open(cd / "common_eval.json", "w", encoding="utf-8") as fh:
        json.dump(row, fh, indent=2, ensure_ascii=False, default=str)
    C.log(f"[{ds}] velocyto: AUC={tsum['auc']:.4f} CBDir={cb_mean:+.4f} "
          f"genes={n_good}/{n_genes} ({runtime:.0f}s)")
    try:
        loom_path.unlink()
    except OSError:
        pass
    return tbl, row


def main():
    C.tee(OUT / "logs" / "run_velocyto.log")
    todo = sys.argv[1:] or C.DATASETS
    C.log("command: run_velocyto.py " + " ".join(todo))
    tables, rows = [], []
    for ds in todo:
        tbl, row = run_one(ds)
        tables.append(tbl)
        rows.append(row)
    if len(rows) == len(C.DATASETS):
        C.summarize("velocyto", tables, rows, outdir=OUT)
    else:
        import pandas as pd
        outdir = OUT / "tables"
        outdir.mkdir(parents=True, exist_ok=True)
        for t, r in zip(tables, rows):
            t.to_csv(outdir / f"edges_{r['dataset']}_velocyto.csv",
                     index=False)
        pd.DataFrame(rows).to_csv(
            outdir / f"partial_{'_'.join(todo)}_velocyto.csv", index=False)


if __name__ == "__main__":
    main()
