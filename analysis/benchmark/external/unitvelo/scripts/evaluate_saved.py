#!/usr/bin/env python3
"""Re-evaluate a saved UniTVelo field on the current truth-edge registry.

The UniTVelo fits are expensive (tens of minutes each), so when the truth
edge set changes there is no need to refit: ``results/<ds>_UniTVelo.npz``
stores everything the evaluation needs (velocity field, cell/cluster labels,
native UMAP and velocity embedding, 30-NN indices and the native velocity
graph).  This script rebuilds the lightweight AnnData used by
``common_eval.evaluate`` and rewrites the per-dataset edge table, partial
summary row and the metric fields of the JSON, leaving the velocity field
untouched.

Usage: evaluate_saved.py [--check] [dataset ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))          # external/
import common_eval as C  # noqa: E402

OUT = HERE.parent
RES = OUT / "results"
TAB = OUT / "tables"


def load_saved(ds):
    z = np.load(RES / f"{ds}_UniTVelo.npz", allow_pickle=True)
    V = sp.csr_matrix(
        (z["data"], z["indices"], z["indptr"]),
        shape=tuple(int(x) for x in z["shape"])).astype(np.float32)
    G = sp.csr_matrix(
        (z["graph_data"], z["graph_indices"], z["graph_indptr"]),
        shape=tuple(int(x) for x in z["graph_shape"]))
    return dict(
        V=V, graph=G, genes=np.asarray(z["genes"]).astype(str),
        velocity_genes=np.asarray(z["velocity_genes"], dtype=bool),
        cells=np.asarray(z["cells"]).astype(str),
        clusters=np.asarray(z["clusters"]).astype(str),
        x_umap=np.asarray(z["x_umap"], dtype=np.float32),
        velocity_umap=np.asarray(z["velocity_umap"], dtype=np.float32),
        knn=np.asarray(z["knn30"], dtype=np.int64))


def run_one(ds, check=False):
    s = load_saved(ds)
    a = C.make_eval_adata(
        s["genes"], s["V"], s["cells"], s["clusters"], s["x_umap"],
        s["velocity_umap"], s["knn"], velocity_genes=s["velocity_genes"])
    tbl, tsum, cb_mean, pairs, _ = C.evaluate(a, ds, s["graph"])
    C.log(f"[{ds}] truth edges={len(pairs)}; AUC={tsum['auc']:.4f}; "
          f"C/R/U/M={tsum['correct']}/{tsum['reverse']}/"
          f"{tsum['undirected']}/{tsum['missing']}; CBDir={cb_mean:+.4f} "
          f"({int(np.isfinite(tbl['cbdir'].to_numpy()).sum())}/"
          f"{len(tbl)})")
    old_csv = TAB / f"edges_{ds}_UniTVelo.csv"
    if check and old_csv.exists():
        old = pd.read_csv(old_csv)
        same_edges = (len(old) == len(tbl)
                      and old["source"].astype(str).tolist()
                      == tbl["source"].astype(str).tolist()
                      and old["target"].astype(str).tolist()
                      == tbl["target"].astype(str).tolist())
        max_d = 0.0
        if same_edges:
            for col in ["E_ab", "E_ba", "log_ratio", "cbdir"]:
                if col in old.columns:
                    d = np.nanmax(np.abs(
                        old[col].to_numpy(float)
                        - tbl[col].to_numpy(float)))
                    max_d = max(max_d, float(d))
        C.log(f"[{ds}] check vs saved table: same_edges={same_edges}; "
              f"max |delta|={max_d:.3e}")
        return tbl, tsum, cb_mean, same_edges, max_d
    if check:
        return tbl, tsum, cb_mean, False, np.nan

    tbl.to_csv(old_csv, index=False)
    meta_path = RES / f"{ds}_UniTVelo.json"
    meta = json.loads(meta_path.read_text())
    meta.update(
        n_edges=int(tsum["n_edges"]), auc=float(tsum["auc"]),
        correct=int(tsum["correct"]), reverse=int(tsum["reverse"]),
        undirected=int(tsum["undirected"]), missing=int(tsum["missing"]),
        cbdir=float(cb_mean),
        n_cbdir_edges=int(np.isfinite(tbl["cbdir"].to_numpy()).sum()),
        truth_edges=str(C.EXTRA_TRUTH.get(ds, C.TRUTH_CSV)),
        re_evaluated_from_saved=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    row = pd.DataFrame([meta])
    row.to_csv(TAB / f"partial_{ds}_UniTVelo.csv", index=False)
    C.log(f"[{ds}] wrote {old_csv.name} and partial_{ds}_UniTVelo.csv")
    return tbl, tsum, cb_mean, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=["gastr_sub300"])
    ap.add_argument("--check", action="store_true",
                    help="compare with the existing table, do not write")
    args = ap.parse_args()
    C.tee(OUT / "logs" / "evaluate_saved.log")
    C.log("command: evaluate_saved.py " + " ".join(args.datasets))
    for ds in args.datasets:
        run_one(ds, check=args.check)


if __name__ == "__main__":
    main()
