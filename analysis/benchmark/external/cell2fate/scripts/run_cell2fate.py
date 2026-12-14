#!/usr/bin/env python3
"""Official cell2fate 0.1a0 dynamical model on raw counts.

Environment: Python 3.11 with scvi-tools 0.20.3 and cell2fate 0.1a0.

Preprocessing follows cell2fate's official ``utils.get_training_data``
recipe, except that all cells are kept so that every method shares the same
cells:

    raw S/U -> scv.pp.filter_genes(min_shared_counts=10)
            -> sc.pp.normalize_total(target_sum=1e4) -> sc.pp.log1p
            -> scanpy highly_variable_genes(n_top_genes=2000, seurat)
            -> Cell2fate_DynamicalModel(cluster_label='clusters')
            -> train(max_epochs=500, lr=0.01)
            -> export_posterior(num_samples=30, batch_size=2048)

There is no statistical velocity-gene gate: all 2,000 model genes are used.
Velocity is the package's total-velocity formula
``beta_g * mu_expression[...,0] - gamma_g * mu_expression[...,1]``.
If lr=0.01 produces non-finite parameters the model is retrained at 0.005 and
the deviation is recorded.

cell2fate has no native embedding.  The evaluation representation is built
from the model's own latent module activations (official
``compute_module_summary_statistics``): z-scored module activations -> 30-NN
-> UMAP.  The raw outputs are saved for the burstkin evaluation script.

Usage: .venv-c2f/bin/python scripts/run_cell2fate.py [--smoke] [dataset ...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))          # external/
import common_eval as C  # noqa: E402

OUT = HERE.parent
RES = OUT / "results"
MIN_SHARED = 10
N_TOP_GENES = 2000
EPOCHS = 500
N_SAMPLES = 30
LR = 0.01
KNN = 30
SEED = 20261107


def read_h5ad_compat(path):
    """Read h5ad written by anndata >=0.12 with anndata 0.9.

    The only incompatible node in these inputs is the scalar
    ``/uns/log1p/base`` tagged encoding-type "null"; register a no-op
    reader for that encoding.  Data matrices are read unchanged.
    """
    import anndata as ad
    import h5py
    from anndata._io.specs.registry import _REGISTRY, IOSpec

    @_REGISTRY.register_read(h5py.Dataset, IOSpec("null", "0.1.0"))
    def _read_null(elem, _reader=None):
        return None

    return ad.read_h5ad(path)


def build_input(ds):
    import anndata as ad
    import scanpy as sc
    import scvelo as scv

    raw = read_h5ad_compat(C.RAW[ds])
    key = C.CLUSTER_KEY[ds]
    S = sp.csr_matrix(raw.layers["spliced"]).astype(np.float32)
    U = sp.csr_matrix(raw.layers["unspliced"]).astype(np.float32)
    b = ad.AnnData(X=sp.csr_matrix(S + U))
    b.obs_names = raw.obs_names.astype(str)
    b.var_names = raw.var_names.astype(str)
    b.layers["spliced"] = S
    b.layers["unspliced"] = U
    b.obs["clusters"] = pd.Categorical(
        np.asarray(raw.obs[key].astype(str)))
    n0 = b.n_vars
    scv.pp.filter_genes(b, min_shared_counts=MIN_SHARED)
    n_shared = b.n_vars
    sc.pp.normalize_total(b, target_sum=1e4)
    sc.pp.log1p(b)
    sc.pp.highly_variable_genes(b, n_top_genes=N_TOP_GENES,
                                flavor="seurat")
    b = b[:, b.var["highly_variable"].values].copy()
    n_hvg = b.n_vars
    b.layers["spliced"] = np.asarray(b.layers["spliced"].toarray(),
                                     dtype=np.float32)
    b.layers["unspliced"] = np.asarray(b.layers["unspliced"].toarray(),
                                       dtype=np.float32)
    C.log(f"[{ds}] input={n0} shared>={MIN_SHARED}: {n_shared} "
          f"HVG={n_hvg}")
    return b, n0, n_shared, n_hvg


def fit_once(b, epochs, lr):
    import cell2fate as c2f
    import scvi
    import torch

    scvi.settings.seed = SEED
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    bb = b.copy()
    c2f.Cell2fate_DynamicalModel.setup_anndata(
        bb, spliced_layer="spliced", unspliced_layer="unspliced",
        cluster_label="clusters")
    model = c2f.Cell2fate_DynamicalModel(bb)
    model.train(max_epochs=epochs, lr=lr)
    bb = model.export_posterior(
        bb, sample_kwargs={"num_samples": N_SAMPLES, "batch_size": 2048,
                           "use_gpu": True, "return_samples": False},
        full_velocity_posterior=False)
    pm = model.samples["post_sample_means"]
    Un = np.asarray(pm["mu_expression"][..., 0], dtype=np.float32)
    Sn = np.asarray(pm["mu_expression"][..., 1], dtype=np.float32)
    beta = np.asarray(pm["beta_g"], dtype=np.float32).reshape(-1)
    gamma = np.asarray(pm["gamma_g"], dtype=np.float32).reshape(-1)
    n_bad = int((~np.isfinite(Un)).sum() + (~np.isfinite(Sn)).sum()
                + (~np.isfinite(beta)).sum() + (~np.isfinite(gamma)).sum())
    vel = beta[None, :] * Un - gamma[None, :] * Sn
    n_bad_v = int((~np.isfinite(vel)).sum())
    return model, bb, vel, Sn, dict(n_nonfinite_params=n_bad,
                                    n_nonfinite_velocity=n_bad_v)


def latent_embedding(model, bb):
    import scanpy as sc
    model.compute_module_summary_statistics(bb)
    n_mod = int(model.module.model.n_modules)
    xs = []
    for m in range(n_mod):
        col = f"Module {m} Activation"
        x = np.asarray(bb.obs[col], dtype=np.float32)
        sd = float(x.std())
        xs.append((x - float(x.mean())) / (sd if sd > 0 else 1.0))
    rep = np.asarray(np.column_stack(xs), dtype=np.float32)
    bb.obsm["X_c2f_latent"] = rep
    sc.pp.neighbors(bb, n_neighbors=KNN, use_rep="X_c2f_latent",
                    random_state=0)
    sc.tl.umap(bb, random_state=0)
    return rep, n_mod


def run_one(ds, epochs=EPOCHS):
    import importlib.metadata as md
    import scvi
    import torch

    t0 = time.time()
    try:
        c2f_version = md.version("cell2fate")
    except md.PackageNotFoundError:
        c2f_version = "unknown"
    C.log(f"[{ds}] cell2fate {c2f_version}, "
          f"scvi {scvi.__version__}, torch {torch.__version__}, "
          f"cuda={torch.cuda.is_available()}, "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    b, n0, n_shared, n_hvg = build_input(ds)
    lr_used = LR
    model, bb, vel, Sn, qc = fit_once(b, epochs, LR)
    if qc["n_nonfinite_params"] or qc["n_nonfinite_velocity"]:
        C.log(f"[{ds}] non-finite at lr={LR}: {qc}; retrying lr=0.005")
        del model, bb
        lr_used = 0.005
        model, bb, vel, Sn, qc = fit_once(b, epochs, lr_used)
    if qc["n_nonfinite_params"] or qc["n_nonfinite_velocity"]:
        raise RuntimeError(f"{ds}: non-finite cell2fate output after retry: "
                           f"{qc}")
    rep, n_mod = latent_embedding(model, bb)
    runtime = time.time() - t0
    vel = np.nan_to_num(vel, nan=0.0, posinf=0.0, neginf=0.0)
    cells = np.asarray(bb.obs_names).astype(str)
    clusters = np.asarray(bb.obs["clusters"].astype(str))
    genes = np.asarray(bb.var_names).astype(str)
    x_umap = np.asarray(bb.obsm["X_umap"], dtype=np.float32)
    knn = C.knn_from_adata(bb, k=KNN)
    conn = sp.csr_matrix(bb.obsp["connectivities"])
    # fitted spliced posterior mean is cell2fate's analogue of Ms
    Ms = np.asarray(Sn, dtype=np.float32)
    n_nonzero = int((np.abs(vel).sum(0) > 0).sum())
    meta = dict(
        dataset=ds, method="cell2fate", n_cells=int(len(cells)),
        n_genes_input=int(n0), n_genes_shared=int(n_shared),
        n_genes_filtered=int(n_hvg), n_velocity_genes=int(n_hvg),
        n_genes_nonzero_velocity=n_nonzero, n_modules=n_mod,
        epochs=int(epochs), lr=lr_used, num_samples=N_SAMPLES,
        batch_size=2048, seed=SEED,
        gene_selection="cell2fate utils.get_training_data recipe: "
                       "min_shared_counts=10, normalize_total(1e4), "
                       "log1p, seurat HVG 2000; no cell subsampling",
        velocity="beta_g*mu_expression[...,0]-gamma_g*mu_expression[...,1]",
        representation="z-scored cell2fate module activations "
                       "(compute_module_summary_statistics) -> 30-NN -> UMAP",
        graph_source="cell2fate latent-module 30-NN connectivities",
        umap_source="UMAP from cell2fate latent module activations (seed 0)",
        runtime_s=round(runtime, 1), qc=qc)
    RES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        RES / f"{ds}_cell2fate_raw.npz",
        velocity_data=sp.csr_matrix(vel).data.astype(np.float32),
        velocity_indices=sp.csr_matrix(vel).indices.astype(np.int32),
        velocity_indptr=sp.csr_matrix(vel).indptr.astype(np.int64),
        velocity_shape=np.asarray(vel.shape, dtype=np.int64),
        ms=Ms,
        genes=genes, cells=cells, clusters=clusters,
        x_umap=x_umap, knn30=knn, latent=rep,
        conn_data=conn.data.astype(np.float32),
        conn_indices=conn.indices.astype(np.int32),
        conn_indptr=conn.indptr.astype(np.int64),
        conn_shape=np.asarray(conn.shape, dtype=np.int64))
    with open(RES / f"{ds}_cell2fate_raw.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False, default=str)
    C.log(f"[{ds}] cell2fate done: genes={n_hvg} modules={n_mod} "
          f"lr={lr_used} nonzero_velocity={n_nonzero} "
          f"({runtime:.0f}s)")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    OUT.joinpath("logs").mkdir(parents=True, exist_ok=True)
    C.tee(OUT / "logs" / "run_cell2fate.log")
    todo = args.datasets or (["pancreas"] if args.smoke else C.DATASETS)
    C.log(f"command: run_cell2fate.py {' '.join(todo)} "
          f"--epochs {2 if args.smoke else args.epochs}")
    import scvi
    import torch
    import cell2fate  # noqa: F401
    C.log(f"cuda_available={torch.cuda.is_available()}")
    rows = []
    for ds in todo:
        epochs = 2 if args.smoke else args.epochs
        rows.append(run_one(ds, epochs=epochs))
        if args.smoke:
            break
    if not args.smoke:
        pd.DataFrame(rows).to_csv(OUT / "tables" /
                                  "cell2fate_run_meta.csv", index=False)


if __name__ == "__main__":
    main()
