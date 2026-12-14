#!/usr/bin/env python3
"""``burstkin.preprocess_data`` replicated with a supplied real library size.

The stock function overwrites ``obs['library_size']`` with the row sums of the
matrix it is given.  For the strict null that is wrong: the depth covariate must
stay the *real* library size, and normalisation must divide by that real size
(not by the stochastic null row sum) before scaling to T = median(real lib).

Every other step is the stock pipeline, in the same order:
library-size log-z, counts layer, normalise -> log1p, HVG2000 (seurat),
PCA50 (arpack), exact 200-NN feature graph + exact 30-NN velocity graph,
fuzzy/binary connectivities, UMAP, Leiden at six resolutions, dense_expr,
expr_cell_pcnt/expr_gene_pcnt, neighbor means (first 30 neighbours).
"""
from __future__ import annotations

import numpy as np
import scanpy as sc
from scipy import sparse

from burstkin.data import (
    binary_connectivities_from_knn,
    compute_neighbor_means,
    exact_knn,
    fuzzy_connectivities_from_knn,
    knn_to_csr,
)


def preprocess_with_real_lib(adata, library_size, n_neighbors=200, n_pca=50,
                             n_top_genes=2000, velocity_n_neighbors=30,
                             graph_n_neighbors=None):
    adata.var_names_make_unique()
    lib = np.asarray(library_size, dtype=np.float64)
    if lib.shape[0] != adata.n_obs:
        raise ValueError("library_size length does not match AnnData")

    # 1. Library size (supplied real values, not row sums)
    adata.obs["library_size"] = lib
    lib_log = np.log1p(lib)
    adata.obs["library_size_logz"] = (lib_log - lib_log.mean()) / lib_log.std()

    # 2. Raw counts + normalisation by the real library size to T
    adata.layers["counts"] = adata.X.copy()
    target = float(np.median(lib))
    scale = (target / lib).astype(np.float32)
    adata.X = sparse.csr_matrix(adata.X.multiply(scale[:, None]))
    adata.layers["scale_counts"] = adata.X.toarray()
    sc.pp.log1p(adata)

    # 3. HVG + PCA
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes,
                                flavor="seurat")
    sc.tl.pca(adata, n_comps=n_pca, svd_solver="arpack")

    # 4. Exact kNN graph (feature 100-NN, velocity 30-NN)
    n_neighbors = int(n_neighbors)
    velocity_n_neighbors = int(velocity_n_neighbors)
    k_exact = max(n_neighbors, velocity_n_neighbors)
    if graph_n_neighbors is not None:
        k_exact = max(k_exact, int(graph_n_neighbors))
    k_exact = min(k_exact, int(adata.n_obs) - 1)
    if k_exact < 2:
        raise ValueError("preprocess_data needs at least 3 cells")
    indices_full, distances_full = exact_knn(adata.obsm["X_pca"], k_exact)
    n_neighbors_eff = int(min(n_neighbors, k_exact))
    n_velocity = int(min(velocity_n_neighbors, k_exact))
    n_means = int(min(30, n_neighbors_eff))
    indices = indices_full[:, :n_neighbors_eff]
    distances = distances_full[:, :n_neighbors_eff]
    idx_vel = indices_full[:, :n_velocity]
    dist_vel = distances_full[:, :n_velocity]

    # 5. Exact 30-NN graph + scanpy-compatible graph metadata
    adata.obsp["connectivities"] = fuzzy_connectivities_from_knn(
        idx_vel, dist_vel, adata.n_obs)
    adata.obsp["distances"] = knn_to_csr(idx_vel, dist_vel, adata.n_obs)
    adata.obsp["burstkin_connectivities"] = binary_connectivities_from_knn(
        idx_vel, adata.n_obs)
    adata.uns["neighbors"] = {
        "connectivities_key": "connectivities",
        "distances_key": "distances",
        "indices": idx_vel,
        "params": {
            "n_neighbors": int(n_velocity),
            "method": "umap",
            "metric": "euclidean",
            "n_pcs": int(n_pca),
            "use_rep": "X_pca",
            "graph_method": "exact_brute",
        },
    }
    adata.uns["burstkin_neighbor_indices"] = idx_vel
    adata.uns["burstkin_neighbor_distances"] = dist_vel
    adata.uns["neighbor_means_neighbors"] = n_means
    adata.uns["graph_method"] = "exact_brute"

    # 6. UMAP + Leiden
    sc.tl.umap(adata)
    for res in [0.3, 0.4, 0.5, 1.0, 1.5, 2.0]:
        sc.tl.leiden(adata, flavor="igraph", n_iterations=2,
                     resolution=res, key_added=f"leiden_res_{res}")
    adata.obs["leiden"] = adata.obs["leiden_res_1.0"]

    # 7. Preprocessing products used by training
    adata.layers["dense_expr"] = adata.X.toarray()
    adata.var["expr_cell_pcnt"] = (
        (adata.X > 0).toarray().sum(axis=0) / adata.n_obs)
    adata.obs["expr_gene_pcnt"] = (
        (adata.X > 0).toarray().sum(axis=1) / adata.n_vars)
    adata = compute_neighbor_means(adata, indices, n_neighbor=n_means)

    adata.uns["neighbor_indices"] = indices
    adata.uns["neighbor_distances"] = distances
    adata.uns["feature_n_neighbors"] = int(n_neighbors_eff)
    adata.uns["feature_graph_n_neighbors"] = int(k_exact)
    adata.uns["burstkin_target_sum"] = target
    adata.layers["counts"] = adata.layers["counts"].astype(np.float64)
    return adata
