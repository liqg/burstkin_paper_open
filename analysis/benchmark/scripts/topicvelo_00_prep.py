#!/usr/bin/env python3
"""TopicVelo step 0: official-style preprocessing and count export.

Flow (TopicVelo tutorial: input ``hsc_hv2000.h5ad`` -- an HVG-2000 object with
raw spliced/unspliced layers, used on the count matrix [S | U]):

    raw S/U (all genes of the h5ad)
      -> scVelo ``filter_genes(min_shared_counts=20)``
      -> HVG-2000 (scanpy seurat_v3 on raw spliced counts)
      -> scVelo ``normalize_per_cell`` (median library size, no log)
      -> scVelo ``neighbors(n_neighbors=30)`` / ``moments(n_pcs=30)``
      -> dataset-native UMAP (or scanpy UMAP if the dataset has none)
      -> export [raw_spliced | raw_unspliced] as Matrix Market for FastTopics

Outputs (``external/topicvelo/cache/<ds>/``):
    <ds>_prepped.h5ad            scVelo-processed HVG-2000 object
    <ds>_SU_counts.mtx           cells x 2*2000 raw counts (S then U)
    <ds>_words.csv               word names (gene, gene_U)
    <ds>_cells.csv               cell names
    <ds>_prep_meta.json          shapes, HVG/graph/UMAP provenance, runtime

Usage:
    python3 scripts/topicvelo_00_prep.py [--dataset DS ...] [--force]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = Path(__file__).resolve().parents[3]
CACHE = ROOT / "external/topicvelo/cache"
LOG = ROOT / "logs"
for _d in (CACHE, LOG):
    _d.mkdir(parents=True, exist_ok=True)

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
DATASETS = list(RAW)
MIN_SHARED = 20
N_HVG = 2000
K_NEIGHBORS = 30
N_PCS = 30
SEED = 111


class Tee:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a", buffering=1)
        self.stdout = sys.stdout
        self.stderr = sys.stderr

    def __enter__(self):
        sys.stdout = self
        sys.stderr = self
        return self

    def __exit__(self, *exc):
        sys.stdout = self.stdout
        sys.stderr = self.stderr
        self.fh.close()

    def write(self, s):
        self.stdout.write(s)
        self.stdout.flush()
        self.fh.write(s)

    def flush(self):
        self.stdout.flush()
        self.fh.flush()

    def close(self):
        try:
            self.fh.close()
        except Exception:
            pass


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def outdir(ds):
    d = CACHE / ds
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_h5ad_tmp(adata, target):
    """Write to system /tmp first, then move to NFS (project convention)."""
    import shutil
    import uuid

    tmp = Path("/tmp") / f"topicvelo_{uuid.uuid4().hex}.h5ad"
    adata.write_h5ad(tmp, compression="gzip")
    shutil.move(str(tmp), str(target))


def prep(ds, force=False):
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scanpy as sc
    import scipy.sparse as sp
    import scvelo as scv
    from scipy.io import mmwrite

    t0 = time.time()
    d = outdir(ds)
    out_h5 = d / f"{ds}_prepped.h5ad"
    out_meta = d / f"{ds}_prep_meta.json"
    if out_h5.exists() and out_meta.exists() and not force:
        log(f"[{ds}] prep cached -- skip (--force to rerun)")
        return None

    raw = ad.read_h5ad(RAW[ds])
    S = sp.csr_matrix(raw.layers["spliced"])
    U = sp.csr_matrix(raw.layers["unspliced"])
    if not np.allclose(S.data, np.round(S.data)):
        raise ValueError(f"{ds}: spliced layer is not integer counts")
    S = S.astype(np.float32)
    U = U.astype(np.float32)
    cells = np.asarray(raw.obs_names).astype(str)
    genes_all = np.asarray(raw.var_names).astype(str)
    labels = np.asarray(raw.obs[CLUSTER_KEY[ds]].astype(str))
    has_umap = "X_umap" in raw.obsm
    x_umap_raw = (np.asarray(raw.obsm["X_umap"], dtype=np.float32)
                  if has_umap else None)
    log(f"[{ds}] raw {S.shape[0]} cells x {S.shape[1]} genes; "
        f"{len(set(labels))} clusters ({CLUSTER_KEY[ds]}); "
        f"native UMAP={has_umap}")

    a = ad.AnnData(X=sp.csr_matrix(S + U, dtype=np.float32))
    a.obs_names = cells
    a.var_names = genes_all
    a.layers["spliced"] = S
    a.layers["unspliced"] = U
    a.layers["raw_spliced"] = S.copy()
    a.layers["raw_unspliced"] = U.copy()
    a.obs["clusters"] = pd.Categorical(labels)
    if x_umap_raw is not None:
        a.obsm["X_umap"] = x_umap_raw
    del raw, S, U

    # --- scVelo official shared-count gene filter ---------------------------
    n0 = a.n_vars
    scv.pp.filter_genes(a, min_shared_counts=MIN_SHARED)
    n_shared = a.n_vars
    log(f"[{ds}] filter_genes(min_shared_counts={MIN_SHARED}): "
        f"{n0} -> {n_shared} genes")

    # --- HVG-2000 on raw spliced counts (tutorial hv2000 universe) ----------
    tmp = ad.AnnData(X=sp.csr_matrix(a.layers["raw_spliced"]))
    tmp.var_names = a.var_names
    sc.pp.highly_variable_genes(tmp, n_top_genes=N_HVG, flavor="seurat_v3")
    hvg = np.asarray(tmp.var["highly_variable"], dtype=bool)
    n_hvg = int(hvg.sum())
    del tmp
    a = a[:, hvg].copy()
    log(f"[{ds}] HVG {N_HVG} (seurat_v3 on raw spliced): kept {a.n_vars}")

    # --- scVelo normalisation + moments (0.3.4 default: no log) -------------
    scv.pp.normalize_per_cell(a)
    scv.pp.neighbors(a, n_neighbors=K_NEIGHBORS, n_pcs=N_PCS)
    scv.pp.moments(a, n_neighbors=K_NEIGHBORS, n_pcs=N_PCS)
    if "X_umap" not in a.obsm:
        log(f"[{ds}] dataset has no UMAP -- building scanpy UMAP "
            f"from the scVelo PCA-{N_PCS}/30-NN graph")
        sc.tl.umap(a, random_state=0)
        umap_source = "scanpy UMAP on scVelo PCA30 / 30-NN (dataset had none)"
    else:
        umap_source = "dataset-native X_umap from the raw h5ad"
    log(f"[{ds}] prepped {a.shape}; neighbors "
        f"{a.uns['neighbors']['params'].get('n_neighbors')}; "
        f"Ms/Mu {a.layers['Ms'].shape}")

    # --- export counts for FastTopics --------------------------------------
    sig = np.asarray(a.var_names).astype(str)
    S = sp.csr_matrix(a.layers["raw_spliced"]).astype(np.int32)
    U = sp.csr_matrix(a.layers["raw_unspliced"]).astype(np.int32)
    X = sp.hstack([S, U], format="csr")
    words = np.concatenate([sig, np.array([g + "_U" for g in sig])])
    mmwrite(d / f"{ds}_SU_counts.mtx", X, field="integer")
    pd.DataFrame({"word": words}).to_csv(d / f"{ds}_words.csv", index=False)
    pd.DataFrame({"cell": np.asarray(a.obs_names).astype(str)}).to_csv(
        d / f"{ds}_cells.csv", index=False)

    write_h5ad_tmp(a, out_h5)
    meta = dict(
        dataset=ds, n_cells=int(a.n_obs), n_genes_input=int(n0),
        n_genes_after_shared20=int(n_shared), n_genes_hvg=int(n_hvg),
        n_words=int(X.shape[1]), nnz=int(X.nnz),
        raw_spliced_sum=float(S.sum()), raw_unspliced_sum=float(U.sum()),
        cluster_key_native=CLUSTER_KEY[ds], n_clusters=int(len(set(labels))),
        preprocessing=(
            "scv.pp.filter_genes(min_shared_counts=20) -> "
            "scanpy HVG n_top_genes=2000 flavor=seurat_v3 on raw spliced -> "
            "scv.pp.normalize_per_cell (median library size, no log) -> "
            "scv.pp.neighbors(n_neighbors=30) -> "
            "scv.pp.moments(n_pcs=30, n_neighbors=30)"),
        umap=umap_source,
        neighbors="scVelo 30-NN (PCA %d)" % N_PCS,
        seed=SEED,
        runtime_s=round(time.time() - t0, 1),
    )
    with open(out_meta, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    log(f"[{ds}] prep done in {time.time() - t0:.1f}s; "
        f"matrix {X.shape} nnz={X.nnz}")
    del a, X, S, U
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", default=None,
                    choices=DATASETS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    todo = args.dataset or DATASETS
    for ds in todo:
        with Tee(LOG / f"TopicVelo_prep_{ds}.log"):
            log(f"command: topicvelo_00_prep.py --dataset {ds}")
            try:
                prep(ds, force=args.force)
            except Exception:
                log(f"[{ds}] PREP FAILED:\n{traceback.format_exc()}")
                raise


if __name__ == "__main__":
    main()
