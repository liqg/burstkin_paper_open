#!/usr/bin/env python3
"""TopicVelo step 5: output-contract check for the five result npz files.

Checks (ANALYSIS_PLAN.md section 9):
  * cells identical to the raw h5ad cell order;
  * clusters identical to the dataset-native labels;
  * genes a subset of raw var_names;
  * V shape / sparse structure; V zero outside velocity_genes;
  * x_umap / velocity_umap / knn30 present and aligned;
  * native transition matrix row sums.

Output: tables/topicvelo_contract_check.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = Path(__file__).resolve().parents[3]
RAW = {
    "pancreas": BASE / "download/scvelo/endocrinogenesis_day15.h5ad",
    "dentategyrus": BASE / "download/scvelo/10X43_1.h5ad",
    "erythroid": BASE / "download/scvelo/erythroid_lineage.h5ad",
    "gastrulation": BASE / "download/scvelo/gastrulation_e75.h5ad",
    "bonemarrow": BASE / "download/scvelo/human_cd34_bone_marrow.h5ad",
}
CLUSTER_KEY = {
    "pancreas": "clusters", "dentategyrus": "clusters",
    "erythroid": "celltype", "gastrulation": "celltype",
    "bonemarrow": "clusters",
}
RES = ROOT / "results"
TAB = ROOT / "tables"
LOG = ROOT / "logs"


class Tee:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a", buffering=1)
        self.stdout = sys.stdout

    def __enter__(self):
        sys.stdout = self
        return self

    def __exit__(self, *exc):
        sys.stdout = self.stdout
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


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def check(ds):
    z = np.load(RES / f"{ds}_TopicVelo.npz", allow_pickle=True)
    raw = ad.read_h5ad(RAW[ds], backed="r")
    cells_raw = np.asarray(raw.obs_names).astype(str)
    genes_raw = set(map(str, raw.var_names))
    clusters_raw = np.asarray(raw.obs[CLUSTER_KEY[ds]].astype(str))
    n = len(cells_raw)
    cells = np.asarray(z["cells"]).astype(str)
    clusters = np.asarray(z["clusters"]).astype(str)
    genes = np.asarray(z["genes"]).astype(str)
    vg = np.asarray(z["velocity_genes"], dtype=bool)
    V = sp.csr_matrix((z["V_data"], z["V_indices"], z["V_indptr"]),
                      shape=tuple(z["V_shape"]))
    TM = sp.csr_matrix((z["TM_data"], z["TM_indices"], z["TM_indptr"]),
                       shape=tuple(z["TM_shape"]))
    Vmask = (V != 0).sum(0).A1 > 0
    row = dict(
        dataset=ds,
        n_cells=int(n), n_cells_npz=int(cells.size),
        cells_identical=bool(cells.size == n and np.array_equal(cells,
                                                                cells_raw)),
        clusters_identical=bool(clusters.size == n
                                and np.array_equal(clusters, clusters_raw)),
        n_genes=int(genes.size),
        genes_subset_raw=bool(set(genes) <= genes_raw),
        V_shape_ok=bool(V.shape == (n, genes.size)),
        V_dtype=str(V.dtype),
        V_nonzero_genes=int(Vmask.sum()),
        velocity_genes=int(vg.sum()),
        V_zero_outside_velocity_genes=bool(
            np.array_equal(Vmask, vg) if Vmask.size == vg.size else False),
        x_umap_shape_ok=bool(np.asarray(z["x_umap"]).shape == (n, 2)),
        velocity_umap_shape_ok=bool(
            np.asarray(z["velocity_umap"]).shape == (n, 2)),
        velocity_umap_TM_shape_ok=bool(
            np.asarray(z["velocity_umap_nativeTM"]).shape == (n, 2)),
        knn30_shape_ok=bool(np.asarray(z["knn30"]).shape == (n, 30)),
        TM_shape_ok=bool(TM.shape == (n, n)),
        TM_rowsum_max_dev=float(np.abs(
            np.asarray(TM.sum(1)).ravel() - 1).max()),
        n_edges_from_json=int(json.load(
            open(RES / f"{ds}_TopicVelo.json", encoding="utf-8"))["n_edges"]),
    )
    raw.file.close()
    return row


def main():
    with Tee(LOG / "TopicVelo_contract_check.log"):
        log("command: topicvelo_05_contract_check.py")
        rows = [check(ds) for ds in RAW]
        df = pd.DataFrame(rows)
        df.to_csv(TAB / "topicvelo_contract_check.csv", index=False)
        print(df.to_string(index=False))
        bad = df[(~df["cells_identical"]) | (~df["clusters_identical"]) |
                 (~df["genes_subset_raw"]) | (~df["V_shape_ok"]) |
                 (~df["V_zero_outside_velocity_genes"]) |
                 (~df["x_umap_shape_ok"]) | (~df["velocity_umap_shape_ok"]) |
                 (~df["knn30_shape_ok"]) | (~df["TM_shape_ok"])]
        log(f"contract check: {len(df) - len(bad)}/{len(df)} datasets pass")


if __name__ == "__main__":
    main()
