#!/usr/bin/env python3
"""Shared evaluation helpers for the official-protocol five-dataset benchmark.

Every method is evaluated on the same cells and the same 32 T1 primary truth
edges.  AUC / strict come from ``burstkin.cluster_transitions`` on the
method's own velocity graph; CBDir comes from
``burstkin.cross_boundary_correctness`` on the method-native UMAP and velocity
embedding (velocyto is the documented exception: it uses the BurstKin common
exact-30 UMAP).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

PROTO = Path(__file__).resolve().parents[1]
EXTERNAL = PROTO / "external"
BASE = Path(__file__).resolve().parents[3]
TRUTH_CSV = (BASE / "analysis/benchmark/inputs/"
             "edge_truth_all.csv")
DATASETS = ["pancreas", "dentategyrus", "erythroid", "gastrulation",
            "bonemarrow"]
RAW = {
    "pancreas": BASE / "download/scvelo/endocrinogenesis_day15.h5ad",
    "dentategyrus": BASE / "download/scvelo/10X43_1.h5ad",
    "erythroid": BASE / "download/scvelo/erythroid_lineage.h5ad",
    "gastrulation": BASE / "download/scvelo/gastrulation_e75.h5ad",
    "bonemarrow": BASE / "download/scvelo/human_cd34_bone_marrow.h5ad",
    "gastr_sub300": BASE / ("analysis/"
                            "gastrulation_sub300_oldA2000_raw_200nn/results/"
                            "gastrulation_sub300_oldA2000_raw_200nn_pre.h5ad"),
    "arabidopsis_root": BASE / ("analysis/"
                                "edge_protocol/inputs/"
                                "root_pre_with_labels.h5ad"),
}
CLUSTER_KEY = {
    "pancreas": "clusters",
    "dentategyrus": "clusters",
    "erythroid": "celltype",
    "gastrulation": "celltype",
    "bonemarrow": "clusters",
    "gastr_sub300": "clusters",
    "arabidopsis_root": "clusters",
}
# New-dataset truth handling.  sub300 uses the 20 pre-registered T1 edges
# (eval_lib.T1_EDGES), not the 10-edge gastrulation in_primary subset.
TRUTH_ALIAS = {}
EXTRA_TRUTH = {
    "gastr_sub300": BASE / ("analysis/"
                            "edge_protocol/inputs/"
                            "sub300_t1_edges.csv"),
    "arabidopsis_root": BASE / ("analysis/"
                                "edge_protocol/inputs/"
                                "root_tier_edges.csv"),
}
EPS = 1e-6
SEED = 20261107


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Tee:
    def __init__(self, path, stream):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a", buffering=1)
        self.stream = stream

    def write(self, s):
        self.stream.write(s)
        self.stream.flush()
        self.fh.write(s)

    def flush(self):
        self.stream.flush()
        self.fh.flush()


def tee(path):
    t = Tee(path, sys.stdout)
    sys.stdout = t
    sys.stderr = t
    return t


def load_truth(ds=None) -> pd.DataFrame:
    if ds is not None and ds in EXTRA_TRUTH:
        t = pd.read_csv(EXTRA_TRUTH[ds])
        for col in ["direction_known", "in_primary", "in_secondary_T2"]:
            t[col] = t[col].astype(str).str.lower().eq("true")
        return t[t.direction_known & t.in_primary].copy()
    t = pd.read_csv(TRUTH_CSV)
    for col in ["direction_known", "in_primary", "in_secondary_T2"]:
        t[col] = t[col].astype(str).str.lower().eq("true")
    t = t[t.tier.eq("T1") & t.direction_known & t.in_primary].copy()
    if ds is not None:
        key = TRUTH_ALIAS.get(ds, ds)
        t = t[t.dataset.eq(key)].copy()
        if key != ds:
            t["dataset"] = ds
    return t


def truth_pairs(ds) -> list[tuple[str, str]]:
    t = load_truth(ds)
    return [(str(r.source), str(r.target)) for r in t.itertuples(index=False)]


def raw_shape(ds) -> int:
    import anndata as ad
    a = ad.read_h5ad(RAW[ds], backed="r")
    n = int(a.n_vars)
    a.file.close()
    return n


def knn_from_adata(a, k=None) -> np.ndarray:
    """Return a rectangular kNN index array (self excluded when possible)."""
    if "neighbors" in a.uns and "indices" in a.uns["neighbors"]:
        idx = np.asarray(a.uns["neighbors"]["indices"])
        if idx.ndim == 2:
            return idx if k is None else idx[:, :k]
    finite_rows = []
    G = a.obsp["distances"].tocsr()
    n = a.n_obs
    for i in range(n):
        row = np.asarray(G.indices[G.indptr[i]:G.indptr[i + 1]],
                         dtype=np.int64)
        # scanpy >=1.10 may include self; CBDir does not use self because the
        # target cluster differs, but drop it to match scVelo/exact-30.
        row = row[row != i]
        finite_rows.append(row)
    if k is not None:
        finite_rows = [r[:k] for r in finite_rows]
    width = max(len(r) for r in finite_rows)
    out = np.full((n, width), -1, dtype=np.int64)
    for i, r in enumerate(finite_rows):
        out[i, :len(r)] = r
    return out


def make_eval_adata(genes, velocity, cells, clusters, x_umap,
                    velocity_umap, knn, velocity_genes=None):
    """Lightweight AnnData for the burstkin metrics (no method internals)."""
    import anndata as ad
    genes = np.asarray([str(g) for g in genes])
    cells = np.asarray([str(c) for c in cells])
    if not sp.issparse(velocity):
        velocity = sp.csr_matrix(np.asarray(velocity, dtype=np.float32))
    velocity = velocity.tocsr().astype(np.float32)
    a = ad.AnnData(X=sp.csr_matrix((len(cells), len(genes)),
                                   dtype=np.float32))
    a.obs_names = cells
    a.var_names = genes
    a.obs["clusters"] = pd.Categorical(np.asarray(clusters).astype(str))
    a.obsm["X_umap"] = np.asarray(x_umap, dtype=np.float32)
    a.obsm["velocity_umap"] = np.asarray(velocity_umap, dtype=np.float32)
    a.layers["velocity"] = velocity
    if velocity_genes is None:
        velocity_genes = np.asarray(
            (velocity != 0).sum(0)).ravel() > 0
    a.var["velocity_genes"] = np.asarray(velocity_genes, dtype=bool)
    a.uns["neighbors"] = {"indices": np.asarray(knn, dtype=np.int64)}
    return a


def evaluate(adata, ds, velocity_graph, cluster_key="clusters"):
    """Return per-edge table and CBDir edge scores."""
    import burstkin
    edges = load_truth(ds)
    tr = burstkin.cluster_transitions(
        adata, cluster_key=cluster_key, graph=velocity_graph,
        edges=edges, ratio_rule=1.3, min_enrichment=1.0, delta=0.0)
    pairs = [(str(r.source), str(r.target))
             for r in edges.itertuples(index=False)]
    cb_scores, cb_mean = burstkin.cross_boundary_correctness(
        adata, cluster_key, "velocity", pairs, embedding_key="X_umap",
        velocity_embedding_key="velocity_umap")
    tbl = tr.edges.copy()
    tbl["dataset"] = ds
    tbl["cbdir"] = [cb_scores.get((str(r.source), str(r.target)), np.nan)
                    for r in tbl.itertuples(index=False)]
    return tbl, tr.summary, cb_mean, pairs, cb_scores


def edge_s(tbl):
    return np.log((tbl["E_ab"].to_numpy(dtype=float) + EPS) /
                  (tbl["E_ba"].to_numpy(dtype=float) + EPS))


def paired_auc(s):
    from sklearn.metrics import roc_auc_score
    s = np.asarray(s, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return float("nan")
    return float(roc_auc_score(np.r_[np.ones(s.size), np.zeros(s.size)],
                               np.r_[s, -s]))


def save_field(method, ds, genes, velocity, velocity_genes, cells, clusters,
               x_umap, velocity_umap, knn, graph=None, meta=None,
               outdir=None):
    outdir = Path(outdir) if outdir is not None else EXTERNAL / method
    res = outdir / "results"
    res.mkdir(parents=True, exist_ok=True)
    if not sp.issparse(velocity):
        velocity = sp.csr_matrix(np.asarray(velocity, dtype=np.float32))
    velocity = velocity.tocsr().astype(np.float32)
    payload = dict(
        data=velocity.data.astype(np.float32),
        indices=velocity.indices.astype(np.int32),
        indptr=velocity.indptr.astype(np.int64),
        shape=np.asarray(velocity.shape, dtype=np.int64),
        genes=np.asarray([str(g) for g in genes]),
        velocity_genes=np.asarray(velocity_genes, dtype=bool),
        cells=np.asarray([str(c) for c in cells]),
        clusters=np.asarray([str(c) for c in clusters]),
        x_umap=np.asarray(x_umap, dtype=np.float32),
        velocity_umap=np.asarray(velocity_umap, dtype=np.float32),
        knn30=np.asarray(knn, dtype=np.int64),
    )
    if graph is not None:
        G = sp.csr_matrix(graph)
        payload.update(
            graph_data=G.data.astype(np.float32),
            graph_indices=G.indices.astype(np.int32),
            graph_indptr=G.indptr.astype(np.int64),
            graph_shape=np.asarray(G.shape, dtype=np.int64))
    np.savez_compressed(res / f"{ds}_{method}.npz", **payload)
    if meta is not None:
        with open(res / f"{ds}_{method}.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, ensure_ascii=False, default=str)


def summarize(method, per_dataset_tables, per_dataset_rows, outdir=None):
    """Write per-dataset edges and the per-dataset + pooled/macro summary."""
    outdir = Path(outdir) if outdir is not None else EXTERNAL / method
    tabdir = outdir / "tables"
    tabdir.mkdir(parents=True, exist_ok=True)
    edges = pd.concat(per_dataset_tables, ignore_index=True)
    for ds in DATASETS:
        t = edges[edges["dataset"] == ds]
        if len(t):
            t.to_csv(tabdir / f"edges_{ds}_{method}.csv", index=False)
    rows = pd.DataFrame(per_dataset_rows)
    # pooled over the concatenated 32 edges
    s = edge_s(edges)
    vc = edges["status"].value_counts()
    cb = edges["cbdir"].to_numpy(dtype=float)
    pooled = dict(rows.iloc[0].to_dict())
    pooled.update(
        dataset="POOLED", scope="pooled", n_edges=int(len(edges)),
        auc=paired_auc(s),
        correct=int(vc.get("correct", 0)),
        reverse=int(vc.get("reverse", 0)),
        undirected=int(vc.get("undirected", 0)),
        missing=int(vc.get("missing", 0)),
        cbdir=float(np.nanmean(cb)) if np.isfinite(cb).any() else np.nan,
        n_cbdir_edges=int(np.isfinite(cb).sum()),
        n_genes_input=np.nan, n_genes_filtered=np.nan,
        n_velocity_genes=np.nan, n_cells=int(rows["n_cells"].sum()),
        graph_source="", umap_source="", runtime_s=np.nan,
        deviations="")
    macro = dict(rows.iloc[0].to_dict())
    macro.update(
        dataset="MACRO", scope="macro", n_edges=int(len(edges)),
        auc=float(np.nanmean(rows["auc"].to_numpy(dtype=float))),
        correct=int(rows["correct"].sum()),
        reverse=int(rows["reverse"].sum()),
        undirected=int(rows["undirected"].sum()),
        missing=int(rows["missing"].sum()),
        cbdir=float(np.nanmean(rows["cbdir"].to_numpy(dtype=float))),
        n_cbdir_edges=int(rows["n_cbdir_edges"].sum()),
        n_genes_input=np.nan, n_genes_filtered=np.nan,
        n_velocity_genes=np.nan, n_cells=int(rows["n_cells"].sum()),
        graph_source="", umap_source="", runtime_s=np.nan,
        deviations="")
    out = pd.concat([rows, pd.DataFrame([pooled, macro])],
                    ignore_index=True)
    out["method"] = method
    cols = ["method", "dataset", "scope", "n_edges", "auc", "correct",
            "reverse", "undirected", "missing", "cbdir", "n_cbdir_edges",
            "n_cells", "n_genes_input", "n_genes_filtered",
            "n_velocity_genes", "graph_source", "umap_source", "seed",
            "runtime_s", "deviations"]
    for c in cols:
        if c not in out.columns:
            out[c] = np.nan
    out = out[cols]
    out.to_csv(tabdir / f"summary_{method}.csv", index=False)
    (PROTO / "tables").mkdir(parents=True, exist_ok=True)
    out.to_csv(PROTO / "tables" / f"summary_{method}.csv", index=False)
    log(f"summary {method}: pooled AUC={pooled['auc']:.4f} "
        f"macro AUC={macro['auc']:.4f}; "
        f"pooled CBDir={pooled['cbdir']:.4f}")
    return out
