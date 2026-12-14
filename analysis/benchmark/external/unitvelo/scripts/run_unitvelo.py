#!/usr/bin/env python3
"""Official UniTVelo 0.2.5.2 run_model on the five datasets.

Configuration: VGENES='basic', IROOT=None, FIT_OPTION='1' (the package
compares against the string '1'), GENERAL='Curve', MAX_ITER=12000, GPU=0
(one GPU is exposed per process via CUDA_VISIBLE_DEVICES).

Preprocessing follows the official tutorial / ANALYSIS_PLAN section 6:
shared-count filter >= 20, scVelo normalization, HVG 2000, moments(30, 30),
UMAP(seed 0).  ``run_model`` is then called with ``normalize=False`` so the
official function itself rebuilds its neighbors and runs the curve model;
the already-computed UMAP is its native evaluation embedding.

Usage: run_unitvelo.py [dataset ...]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))          # external/
import common_eval as C  # noqa: E402

OUT = HERE.parent
CUDA12 = "/usr/local/lib/python3.10/dist-packages/nvidia"
TFK = HERE.parent / "tf_keras"
TOOLKIT = f"{CUDA12}/cuda_nvcc"
CUDA_DIRS = [f"{CUDA12}/{m}/lib" for m in
             ["cuda_runtime", "cublas", "cudnn", "cufft", "curand",
              "cusolver", "cusparse", "nccl", "nvjitlink"]]
LD = ":".join(d for d in CUDA_DIRS if Path(d).exists())
MIN_SHARED = 20
N_TOP_GENES = 2000
N_PCS = 30
KNN = 30
MAX_ITER = 12000
SEED = 42
TMP = Path("/tmp/benchmark_unitvelo")


def ensure_tf_gpu():
    if os.environ.get("_UTV_REEXEC") == "1":
        return
    if not LD:
        return
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = LD + ":" + env.get("LD_LIBRARY_PATH", "")
    env["_UTV_REEXEC"] = "1"
    env["XLA_FLAGS"] = f"--xla_gpu_cuda_data_dir={TOOLKIT}"
    env["TF_USE_REFERENCE_KERAS"] = "1"
    env["TF_NUM_INTRAOP_THREADS"] = "24"
    env["TF_NUM_INTEROP_THREADS"] = "24"
    env["OMP_NUM_THREADS"] = "24"
    env["PYTHONPATH"] = (str(TFK) + ":" +
                         env.get("PYTHONPATH", "")).rstrip(":")
    os.execve(sys.executable, [sys.executable] + sys.argv, env)


def build_prepared(ds):
    import anndata as ad
    import numpy as np
    import scanpy as sc
    import scvelo as scv
    import scipy.sparse as sp

    raw = ad.read_h5ad(C.RAW[ds])
    key = C.CLUSTER_KEY[ds]
    S = sp.csr_matrix(raw.layers["spliced"]).astype(np.float32)
    U = sp.csr_matrix(raw.layers["unspliced"]).astype(np.float32)
    a = ad.AnnData(X=sp.csr_matrix(S + U))
    a.obs_names = raw.obs_names.astype(str)
    a.var_names = raw.var_names.astype(str)
    a.layers["spliced"] = S
    a.layers["unspliced"] = U
    a.obs["clusters"] = raw.obs[key].astype(str).values
    n0 = a.n_vars
    scv.pp.filter_genes(a, min_shared_counts=MIN_SHARED)
    n_shared = a.n_vars
    scv.pp.normalize_per_cell(a)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=N_TOP_GENES,
                                flavor="seurat")
    a = a[:, a.var["highly_variable"].values].copy()
    n_hvg = a.n_vars
    scv.pp.moments(a, n_pcs=N_PCS, n_neighbors=KNN)
    sc.tl.umap(a, random_state=0)
    C.log(f"[{ds}] input={n0} shared>=20={n_shared} HVG={n_hvg}; "
          f"moments({N_PCS},{KNN}) + UMAP done")
    return a


def run_one(ds):
    import numpy as np
    import scipy.sparse as sp
    import tensorflow as tf
    import unitvelo as utv
    from unitvelo.config import Configuration

    t0 = time.time()
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    a = build_prepared(ds)
    cf = Configuration()
    cf.VGENES = "basic"
    cf.IROOT = None
    cf.FIT_OPTION = "1"
    cf.GENERAL = "Curve"
    cf.MAX_ITER = MAX_ITER
    cf.GPU = 0
    n_input = C.raw_shape(ds)
    C.log(f"[{ds}] UniTVelo {utv.__version__}, TF {tf.__version__}, "
          f"visible GPUs={[d.name for d in tf.config.list_physical_devices('GPU')]}; "
          f"VGENES={cf.VGENES} IROOT={cf.IROOT} FIT_OPTION={cf.FIT_OPTION} "
          f"GENERAL={cf.GENERAL} MAX_ITER={cf.MAX_ITER}")

    cwd = Path.cwd()
    work = TMP / ds
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    try:
        out = utv.run_model(a, label="clusters", config_file=cf,
                            normalize=False)
    finally:
        os.chdir(cwd)
    vel = out.layers["velocity"]
    if sp.issparse(vel):
        vel = vel.toarray()
    vel = np.asarray(vel, dtype=np.float32)
    if vel.shape != (out.n_obs, out.n_vars):
        raise RuntimeError(f"{ds}: unexpected velocity shape {vel.shape}")
    n_nan = int((~np.isfinite(vel)).sum())
    vel = np.nan_to_num(vel, nan=0.0, posinf=0.0, neginf=0.0)
    vg = np.asarray(out.var["velocity_genes"], dtype=bool)
    graph = sp.csr_matrix(out.uns["velocity_graph"])
    x_umap = np.asarray(out.obsm["X_umap"], dtype=np.float32)
    vemb = np.asarray(out.obsm["velocity_umap"], dtype=np.float32)
    knn = C.knn_from_adata(out, k=KNN)
    cells = np.asarray(out.obs_names).astype(str)
    clusters = np.asarray(out.obs["clusters"].astype(str))
    genes = np.asarray(out.var_names).astype(str)
    V = sp.csr_matrix(vel)
    adata = C.make_eval_adata(genes, V, cells, clusters, x_umap, vemb,
                              knn, velocity_genes=vg)
    tbl, tsum, cb_mean, _, _ = C.evaluate(adata, ds, graph)
    runtime = time.time() - t0
    row = dict(
        dataset=ds, scope="per_dataset", n_edges=len(tbl),
        auc=tsum["auc"], correct=tsum["correct"], reverse=tsum["reverse"],
        undirected=tsum["undirected"], missing=tsum["missing"],
        cbdir=cb_mean, n_cbdir_edges=int(np.isfinite(
            tbl["cbdir"].to_numpy()).sum()),
        n_cells=int(out.n_obs), n_genes_input=int(n_input),
        n_genes_filtered=int(out.n_vars),
        n_velocity_genes=int(vg.sum()),
        graph_source="UniTVelo run_model native scVelo velocity_graph "
                     "(sqrt_transform=True) on its own 30-NN",
        umap_source="UniTVelo native UMAP (official HVG2000, PCA-30, "
                    "30-NN, seed 0)",
        seed=SEED, runtime_s=round(runtime, 1),
        deviations="run_model called with normalize=False after the official "
                   "tutorial preprocessing (scVelo 0.3.4 removed "
                   "filter_and_normalize(n_top_genes)); FIT_OPTION uses the "
                   "package's string '1'; latent time and velocity graph are "
                   "method-native")
    C.save_field("UniTVelo", ds, genes, V, vg, cells, clusters, x_umap,
                 vemb, knn, graph=graph, meta=row, outdir=OUT)
    C.log(f"[{ds}] UniTVelo: AUC={tsum['auc']:.4f} CBDir={cb_mean:+.4f} "
          f"vg={int(vg.sum())} NaN={n_nan} ({runtime:.0f}s)")
    return tbl, row


def main():
    ensure_tf_gpu()
    OUT.joinpath("logs").mkdir(parents=True, exist_ok=True)
    C.tee(OUT / "logs" / "run_unitvelo.log")
    todo = sys.argv[1:] or C.DATASETS
    C.log(f"command: run_unitvelo.py {' '.join(todo)}; "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    tables, rows = [], []
    for ds in todo:
        tbl, row = run_one(ds)
        tables.append(tbl)
        rows.append(row)
    if len(rows) == len(C.DATASETS):
        C.summarize("UniTVelo", tables, rows, outdir=OUT)
    else:
        import pandas as pd
        tabdir = OUT / "tables"
        tabdir.mkdir(parents=True, exist_ok=True)
        for t, r in zip(tables, rows):
            t.to_csv(tabdir / f"edges_{r['dataset']}_UniTVelo.csv",
                     index=False)
        pd.DataFrame(rows).to_csv(
            tabdir / f"partial_{'_'.join(todo)}_UniTVelo.csv", index=False)


if __name__ == "__main__":
    main()
