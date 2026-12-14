#!/usr/bin/env python3
"""Contract checks for the standardized method outputs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_eval as C  # noqa: E402

METHODS = ["scVelo", "velocyto", "UniTVelo", "cell2fate"]
METHOD_DIR = {"scVelo": "scvelo", "velocyto": "velocyto",
              "UniTVelo": "unitvelo", "cell2fate": "cell2fate"}


def check_one(method, ds):
    import anndata as ad
    npz = HERE / METHOD_DIR[method] / "results" / f"{ds}_{method}.npz"
    if not npz.exists():
        return dict(method=method, dataset=ds, status="missing")
    z = np.load(npz, allow_pickle=True)
    V = sp.csr_matrix((z["data"], z["indices"], z["indptr"]),
                      shape=tuple(z["shape"]))
    cells = np.asarray(z["cells"]).astype(str)
    genes = np.asarray(z["genes"]).astype(str)
    clusters = np.asarray(z["clusters"]).astype(str)
    x_umap = np.asarray(z["x_umap"])
    v_umap = np.asarray(z["velocity_umap"])
    knn = np.asarray(z["knn30"])
    raw = ad.read_h5ad(C.RAW[ds], backed="r")
    raw_cells = np.asarray(raw.obs_names).astype(str)
    raw_genes = set(np.asarray(raw.var_names).astype(str))
    raw_clusters = np.asarray(raw.obs[C.CLUSTER_KEY[ds]].astype(str))
    raw.file.close()
    checks = {
        "cells_equal": bool(len(cells) == len(raw_cells) and
                            np.array_equal(cells, raw_cells)),
        "clusters_equal": bool(len(clusters) == len(raw_cells) and
                               np.array_equal(clusters, raw_clusters)),
        "genes_subset": bool(set(genes).issubset(raw_genes)),
        "V_shape_ok": V.shape == (len(cells), len(genes)),
        "V_finite": bool(np.isfinite(V.data).all()),
        "umap_shape_ok": x_umap.shape == (len(cells), 2),
        "vumap_shape_ok": v_umap.shape == (len(cells), 2),
        "umap_finite": bool(np.isfinite(x_umap).all()),
        "vumap_finite": bool(np.isfinite(v_umap).all()),
        "knn_rows_ok": knn.shape[0] == len(cells),
        "knn_indices_ok": bool(((knn >= -1) & (knn < len(cells))).all()),
    }
    t = pd.read_csv(HERE / METHOD_DIR[method] / "tables" /
                    f"edges_{ds}_{method}.csv")
    truth = C.load_truth(ds)
    checks["n_edges"] = int(len(t))
    checks["edge_ids_match"] = bool(
        set(t["edge_id"].astype(int)) == set(truth["edge_id"].astype(int)))
    status = "ok" if all(checks.values()) else "FAIL"
    return dict(method=method, dataset=ds, status=status, **checks)


def main():
    C.tee(HERE / "logs" / "validate_outputs.log")
    rows = []
    for method in METHODS:
        for ds in C.DATASETS:
            rows.append(check_one(method, ds))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "tables" / "contract_checks.csv", index=False)
    print(df.to_string(index=False))
    bad = df[df["status"].isin(["FAIL", "missing"])]
    C.log(f"contract checks: {len(df) - len(bad)}/{len(df)} ok")
    if len(bad):
        C.log("not ok:\n" + bad[["method", "dataset", "status"]].to_string(
            index=False))


if __name__ == "__main__":
    main()
