"""STEP 3b: scVelo deterministic velocity on the same cells and all genes.

Native scVelo pipeline: filter_and_normalize(min_shared_counts=20), log1p,
PCA(30), 30-NN, moments(30, 30), deterministic velocity.  The resulting
velocity/Ms/neighbour graph are saved for the same transition-matrix analysis.

The scVelo object reuses the UMAP written by ``build_graph`` in
``nasc_velo.h5ad``; no separate UMAP is computed here.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nasc_common as C


def log1p_csr(mat):
    out = mat.tocsr(copy=True) if sp.issparse(mat) else sp.csr_matrix(mat)
    if out.nnz:
        out.data = np.log1p(out.data)
    return out


def main():
    t0 = time.time()
    import anndata as ad
    import scanpy as sc
    import scvelo as scv

    C.log(f"scVelo {scv.__version__}, scanpy {sc.__version__}, "
          f"anndata {ad.__version__}")

    vel = ad.read_h5ad(C.RESULTS / "nasc_velo.h5ad")
    cells = np.asarray(vel.obs_names, dtype=str)
    clusters = np.asarray(vel.obs["cluster8"].astype(str), dtype=str)
    genes_in = np.asarray(vel.var_names, dtype=str)
    spliced = vel.layers["spliced"].tocsr().astype(np.float32)
    unspliced = vel.layers["unspliced"].tocsr().astype(np.float32)
    total = (spliced + unspliced).tocsr()
    if "X_umap" not in vel.obsm:
        raise AssertionError("nasc_velo.h5ad has no build_graph X_umap")
    umap = np.asarray(vel.obsm["X_umap"], dtype=np.float32)
    if umap.shape != (vel.n_obs, 2):
        raise AssertionError(f"invalid build_graph UMAP shape {umap.shape}")
    C.log("Using the build_graph UMAP stored in nasc_velo.h5ad "
          f"(shape {umap.shape})")
    del vel

    adata = ad.AnnData(
        X=total,
        obs={"cluster8": clusters},
        var={"gene": genes_in},
    )
    adata.obs_names = cells
    adata.var_names = genes_in
    adata.obsm["X_umap"] = umap
    adata.layers["spliced"] = spliced
    adata.layers["unspliced"] = unspliced

    C.log("scVelo filter_and_normalize(min_shared_counts=20)")
    scv.pp.filter_and_normalize(adata, min_shared_counts=20, copy=False)
    n_genes_after = int(adata.n_vars)
    C.log(f"genes after scVelo filter: {n_genes_after}/{len(genes_in)}")

    # Native scVelo docs describe filter_and_normalize as log-transforming,
    # but scVelo 0.3.4 normalize_per_cell does not log.  Apply log1p to X and
    # the spliced/unspliced layers explicitly.
    sc.pp.log1p(adata)
    adata.layers["spliced"] = log1p_csr(adata.layers["spliced"])
    adata.layers["unspliced"] = log1p_csr(adata.layers["unspliced"])

    C.log("PCA(30), 30-NN, moments(30,30)")
    adata.var["highly_variable"] = True
    sc.pp.pca(adata, n_comps=30, svd_solver="arpack", random_state=0)
    scv.pp.neighbors(adata, n_neighbors=30, n_pcs=30,
                     use_highly_variable=False)
    scv.pp.moments(adata, n_neighbors=30, n_pcs=30,
                   use_highly_variable=False)

    C.log("scVelo deterministic velocity")
    scv.tl.velocity(adata, mode="deterministic", use_highly_variable=False)

    C.log("scVelo velocity graph + embedding on the build_graph UMAP")
    scv.tl.velocity_graph(adata)
    scv.tl.velocity_embedding(adata, basis="umap")

    velocity = adata.layers["velocity"]
    velocity = np.asarray(
        velocity.toarray() if sp.issparse(velocity) else velocity,
        dtype=np.float32)
    ms = adata.layers["Ms"]
    ms = np.asarray(ms.toarray() if sp.issparse(ms) else ms, dtype=np.float32)
    finite = bool(np.isfinite(velocity).all() and np.isfinite(ms).all())
    if not finite:
        raise AssertionError("scVelo produced non-finite velocity/Ms")

    dist = adata.obsp["distances"].tocsr()
    neighbors = np.full((adata.n_obs, 30), -1, dtype=np.int32)
    for i in range(adata.n_obs):
        lo, hi = dist.indptr[i], dist.indptr[i + 1]
        nb = dist.indices[lo:hi]
        nb = nb[nb != i]
        if nb.size < 30:
            raise AssertionError(
                f"scVelo cell {i} has only {nb.size} non-self neighbours")
        neighbors[i] = nb[:30]
    C.log(f"scVelo 30-NN built: shape {neighbors.shape}")

    npz_path = Path("/tmp/nasc_scvelo_field.npz")
    np.savez_compressed(
        npz_path,
        velocity=velocity,
        Ms=ms,
        genes=np.asarray(adata.var_names, dtype=str),
        cells=cells,
        cluster8=clusters,
        neighbor_indices=neighbors,
    )
    shutil.move(str(npz_path), str(C.RESULTS / "nasc_scvelo_field.npz"))
    C.log(f"Wrote {C.RESULTS / 'nasc_scvelo_field.npz'}")

    h5_path = Path("/tmp/nasc_scvelo.h5ad")
    h5_path.unlink(missing_ok=True)
    keep = ad.AnnData(
        X=adata.X,
        obs=adata.obs.copy(),
        var=adata.var.copy(),
        obsm={"X_pca": np.asarray(adata.obsm["X_pca"]),
              "X_umap": np.asarray(adata.obsm["X_umap"]),
              "velocity_umap": np.asarray(adata.obsm["velocity_umap"])},
        layers={
            "spliced": adata.layers["spliced"],
            "unspliced": adata.layers["unspliced"],
            "Ms": adata.layers["Ms"],
            "Mu": adata.layers["Mu"],
            "velocity": adata.layers["velocity"],
        },
    )
    keep.uns["scvelo_native"] = json.dumps({
        "filter_and_normalize_min_shared_counts": 20,
        "log1p": True,
        "n_pcs": 30,
        "n_neighbors": 30,
        "moments": [30, 30],
        "velocity_mode": "deterministic",
        "scvelo_version": scv.__version__,
        "n_genes_input": int(len(genes_in)),
        "n_genes_after": int(n_genes_after),
        "umap_source": "build_graph UMAP from nasc_velo.h5ad",
        "velocity_graph": True,
        "velocity_embedding": "umap (build_graph UMAP)",
    })
    keep.write_h5ad(h5_path, compression="gzip")
    shutil.move(str(h5_path), str(C.RESULTS / "nasc_scvelo.h5ad"))
    C.log(f"Wrote {C.RESULTS / 'nasc_scvelo.h5ad'}")

    stats = {
        "scvelo_version": scv.__version__,
        "scanpy_version": sc.__version__,
        "anndata_version": ad.__version__,
        "cells": int(adata.n_obs),
        "genes_input": int(len(genes_in)),
        "genes_after_filter": int(n_genes_after),
        "min_shared_counts": 20,
        "pca_components": 30,
        "neighbors": 30,
        "moments": [30, 30],
        "velocity_mode": "deterministic",
        "finite_velocity": finite,
        "velocity_nonzero_entries": int(np.count_nonzero(velocity)),
        "neighbor_shape": list(neighbors.shape),
        "umap_source": "build_graph UMAP from nasc_velo.h5ad",
        "velocity_graph": True,
        "velocity_embedding": "umap (build_graph UMAP)",
        "elapsed_seconds": float(time.time() - t0),
    }
    C.write_json(C.RESULTS / "scvelo_stats.json", stats)
    C.log(f"scVelo native finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
