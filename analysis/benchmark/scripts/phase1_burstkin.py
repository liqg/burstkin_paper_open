#!/usr/bin/env python3
"""Phase 1: BurstKin root-velo main protocol on the five official datasets.

Protocol (ANALYSIS_PLAN.md section 3 / README):
    burstkin.run_velocity_pipeline(
        raw AnnData with layers spliced/unspliced,
        model_name="NB2D", method="exact", n_top_genes=2000, n_pca=50,
        feature_n_neighbors=200, velocity_n_neighbors=30, max_epochs=600,
        min_pcnt=0.02, moment_norm="per_layer", min_shared_counts=20,
        min_r2=0.01, min_gamma=0.01, max_genes=4000,
        libsize_correction=False, seed=0, deterministic=True, n_threads=16)

Evaluation uses the fixed T1 truth edges (in_primary == True):
    tr = burstkin.cluster_transitions(a, cluster_key="clusters",
                                      edges=truth_edges)
    scores, mean_cbd = burstkin.cross_boundary_correctness(
        a, "clusters", "velocity", edges)

Outputs:
    results/<ds>_BurstKin.npz
    tables/edges_<ds>_BurstKin.csv
    tables/summary_BurstKin.csv
    logs/BurstKin_<ds>.log

Usage:
    python scripts/phase1_burstkin.py --dataset pancreas [--force]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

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
    "pancreas": "clusters",
    "dentategyrus": "clusters",
    "erythroid": "celltype",
    "gastrulation": "celltype",
    "bonemarrow": "clusters",
}
DATASETS = list(RAW)
TRUTH = (BASE / "analysis/benchmark/inputs/"
         "edge_truth_all.csv")
RES = ROOT / "results"
TAB = ROOT / "tables"
LOG = ROOT / "logs"
for _d in (RES, TAB, LOG):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 0
EPS = 1e-6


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


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_truth():
    t = pd.read_csv(TRUTH)
    for col in ["direction_known", "in_primary"]:
        if t[col].dtype == object:
            t[col] = t[col].astype(str).str.lower().eq("true")
        else:
            t[col] = t[col].astype(bool)
    return t


def t1_edges(truth, ds):
    t = truth[(truth["dataset"] == ds) & truth["in_primary"]].copy()
    t = t.sort_values("edge_id")
    return t[["edge_id", "source", "target"]].reset_index(drop=True)


def load_raw(ds):
    """Read-only raw h5ad -> fresh AnnData with raw S/U layers + clusters."""
    raw = ad.read_h5ad(RAW[ds])
    S = sp.csr_matrix(raw.layers["spliced"]).astype(np.float32)
    U = sp.csr_matrix(raw.layers["unspliced"]).astype(np.float32)
    n_cells, n_genes = S.shape
    a = ad.AnnData(X=sp.csr_matrix(S + U))
    a.obs_names = np.asarray(raw.obs_names).astype(str)
    a.var_names = np.asarray(raw.var_names).astype(str)
    a.layers["spliced"] = S
    a.layers["unspliced"] = U
    key = CLUSTER_KEY[ds]
    labels = np.asarray(raw.obs[key].astype(str))
    if len(set(labels)) < 2:
        raise ValueError(f"{ds}: native cluster key {key!r} has < 2 labels")
    a.obs["clusters"] = pd.Categorical(labels)
    meta = dict(dataset=ds, cluster_key_native=key)
    log(f"[{ds}] raw {a.shape}; genes={n_genes}; clusters={len(set(labels))}; "
        f"key={key}")
    del raw, S, U
    return a, meta


def save_npz(ds, a, meta):
    sel = np.asarray(a.var["velocity_genes"], dtype=bool)
    genes = np.asarray(a.var_names, dtype=str)[sel]
    V = sp.csr_matrix(a.layers["velocity"])[:, sel].tocsc().tocsr()
    V = V.astype(np.float32)
    # velocity graph (exact30 two-hop cosine)
    G = sp.csr_matrix(a.uns["velocity_graph"]).tocsr()
    knn30 = np.asarray(a.uns["neighbors"]["indices"], dtype=np.int64)
    if knn30.shape[1] != 30:
        raise ValueError(f"{ds}: expected exact30, got {knn30.shape}")
    x_pca = np.asarray(a.obsm["X_pca"], dtype=np.float32)
    np.savez_compressed(
        RES / f"{ds}_BurstKin.npz",
        V_data=V.data, V_indices=V.indices, V_indptr=V.indptr,
        V_shape=np.asarray(V.shape, dtype=np.int64),
        genes=genes,
        selected=sel,
        velocity_genes=sel,
        cells=np.asarray(a.obs_names, dtype=str),
        clusters=np.asarray(a.obs["clusters"].astype(str)),
        x_umap=np.asarray(a.obsm["X_umap"], dtype=np.float32),
        velocity_umap=np.asarray(a.obsm["velocity_umap"], dtype=np.float32),
        x_pca=x_pca,
        knn30=knn30,
        graph_data=G.data.astype(np.float32),
        graph_indices=G.indices.astype(np.int32),
        graph_indptr=G.indptr.astype(np.int64),
        graph_shape=np.asarray(G.shape, dtype=np.int64),
    )
    meta.update(
        n_genes_input=int(a.n_vars),
        n_cells=int(a.n_obs),
        n_genes_field=int(sel.sum()),
        n_velocity_genes=int(sel.sum()),
        n_velocity_graph_nnz=int(G.nnz),
        graph="BurstKin exact30 two-hop (connectivities, velocity_graph)",
        umap="BurstKin exact30 fuzzy graph UMAP",
        seed=SEED,
    )
    with open(RES / f"{ds}_BurstKin.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, default=str)
    log(f"[{ds}] saved {V.shape[0]} x {V.shape[1]} velocity; "
        f"graph_nnz={G.nnz}")


def run_one(ds, truth, force=False):
    out_npz = RES / f"{ds}_BurstKin.npz"
    out_edges = TAB / f"edges_{ds}_BurstKin.csv"
    if out_npz.exists() and out_edges.exists() and not force:
        log(f"[{ds}] BurstKin result exists -- skip (use --force)")
        return None

    import burstkin

    t_all = time.time()
    a, meta = load_raw(ds)
    log(f"[{ds}] burstkin {burstkin.__version__}; running pipeline ...")
    t0 = time.time()
    try:
        a = burstkin.run_velocity_pipeline(
            a,
            model_name="NB2D",
            method="exact",
            n_top_genes=2000,
            n_pca=50,
            feature_n_neighbors=200,
            velocity_n_neighbors=30,
            max_epochs=600,
            min_pcnt=0.02,
            moment_norm="per_layer",
            min_shared_counts=20,
            min_r2=0.01,
            min_gamma=0.01,
            max_genes=4000,
            libsize_correction=False,
            seed=SEED,
            deterministic=True,
            n_threads=16,
        )
    except Exception:
        log(f"[{ds}] PIPELINE FAILED:\n{traceback.format_exc()}")
        raise
    runtime = time.time() - t0
    bv = dict(a.uns.get("burstkin_velocity", {}))
    meta.update(bv)
    meta["pipeline_runtime_s"] = round(runtime, 1)
    meta["moment_norm"] = "per_layer"
    meta["graph_method"] = "exact"
    meta["feature_n_neighbors"] = 200
    meta["velocity_n_neighbors"] = 30
    meta["max_epochs"] = 600
    meta["libsize_correction"] = False
    meta["n_hvg_pca"] = int(np.asarray(
        a.var.get("highly_variable", np.zeros(a.n_vars, bool))).sum())
    log(f"[{ds}] pipeline done in {runtime / 60:.1f} min; "
        f"candidates={meta.get('n_candidates')} "
        f"gate_pass={meta.get('n_gate_pass')} "
        f"selected={meta.get('n_velocity_genes')} "
        f"cap_bound={meta.get('cap_bound')}")

    edges = t1_edges(truth, ds)
    tr = burstkin.cluster_transitions(
        a, cluster_key="clusters",
        edges=edges[["edge_id", "source", "target"]])
    tr.edges.insert(0, "dataset", ds)
    tr.edges.insert(1, "method", "BurstKin")
    tr.edges.to_csv(out_edges, index=False)
    log(f"[{ds}] AUC={tr.summary['auc']:.4f}; "
        f"C/R/U/M={tr.summary['correct']}/{tr.summary['reverse']}/"
        f"{tr.summary['undirected']}/{tr.summary['missing']}")

    edge_list = list(zip(edges["source"].astype(str),
                         edges["target"].astype(str)))
    scores, mean_cbd = burstkin.cross_boundary_correctness(
        a, "clusters", "velocity", edge_list)
    n_eval = int(sum(np.isfinite(v) for v in scores.values()))
    log(f"[{ds}] CBDir={mean_cbd:.4f} ({n_eval}/{len(edge_list)} edges)")

    meta.update(
        auc=float(tr.summary["auc"]),
        n_edges=int(tr.summary["n_edges"]),
        correct=int(tr.summary["correct"]),
        reverse=int(tr.summary["reverse"]),
        undirected=int(tr.summary["undirected"]),
        missing=int(tr.summary["missing"]),
        CBDir=float(mean_cbd),
        n_edges_cbdir_evaluable=n_eval,
        runtime_s=round(time.time() - t_all, 1),
    )
    save_npz(ds, a, meta)
    row = dict(dataset=ds, method="BurstKin",
               n_edges=int(tr.summary["n_edges"]),
               auc=meta["auc"],
               correct=meta["correct"], reverse=meta["reverse"],
               undirected=meta["undirected"], missing=meta["missing"],
               CBDir=meta["CBDir"],
               n_edges_cbdir_evaluable=n_eval,
               n_genes_input=meta["n_genes_input"],
               n_candidates=meta.get("n_candidates"),
               n_gate_pass=meta.get("n_gate_pass"),
               n_velocity_genes=meta["n_velocity_genes"],
               cap_bound=meta.get("cap_bound"),
               runtime_s=meta["runtime_s"])
    del a
    return row


def paired_auc(s):
    s = np.asarray(s, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return np.nan
    return float(roc_auc_score(np.r_[np.ones(s.size), np.zeros(s.size)],
                               np.r_[s, -s]))


def summarize(rows):
    per = pd.DataFrame(rows)
    per.to_csv(TAB / "summary_BurstKin.csv", index=False)
    edges = pd.concat(
        [pd.read_csv(TAB / f"edges_{ds}_BurstKin.csv")
         for ds in per["dataset"] if
         (TAB / f"edges_{ds}_BurstKin.csv").exists()],
        ignore_index=True)
    s = edges["log_ratio"].to_numpy(float)
    vc = edges["status"].value_counts()
    pooled = dict(
        dataset="POOLED", method="BurstKin", n_edges=len(edges),
        auc=paired_auc(s),
        correct=int(vc.get("correct", 0)),
        reverse=int(vc.get("reverse", 0)),
        undirected=int(vc.get("undirected", 0)),
        missing=int(vc.get("missing", 0)),
        CBDir=float(np.average(
            per["CBDir"].dropna(),
            weights=per.loc[per["CBDir"].notna(),
                            "n_edges_cbdir_evaluable"])),
        n_edges_cbdir_evaluable=int(per["n_edges_cbdir_evaluable"].sum()),
        n_genes_input=np.nan, n_candidates=np.nan, n_gate_pass=np.nan,
        n_velocity_genes=np.nan, cap_bound=np.nan, runtime_s=np.nan,
    )
    macro = dict(
        dataset="MACRO", method="BurstKin", n_edges=np.nan,
        auc=float(per["auc"].mean()),
        correct=np.nan, reverse=np.nan, undirected=np.nan, missing=np.nan,
        CBDir=float(per["CBDir"].mean()),
        n_edges_cbdir_evaluable=int(per["n_edges_cbdir_evaluable"].sum()),
        n_genes_input=np.nan, n_candidates=np.nan, n_gate_pass=np.nan,
        n_velocity_genes=np.nan, cap_bound=np.nan, runtime_s=np.nan,
    )
    out = pd.concat([per, pd.DataFrame([pooled, macro])],
                    ignore_index=True)
    out.to_csv(TAB / "summary_BurstKin.csv", index=False)
    log(f"summary written: per-dataset rows={len(per)}; "
        f"POOLED AUC={pooled['auc']:.4f}; MACRO AUC={macro['auc']:.4f}; "
        f"pooled CBDir={pooled['CBDir']:.4f}; macro CBDir={macro['CBDir']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", default=None,
                    choices=DATASETS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    todo = args.dataset or DATASETS
    truth = load_truth()
    rows = []
    for ds in todo:
        with Tee(LOG / f"BurstKin_{ds}.log"):
            log(f"command: phase1_burstkin.py --dataset {ds}")
            row = run_one(ds, truth, force=args.force)
        if row is not None:
            rows.append(row)
    if rows:
        summarize(rows)


if __name__ == "__main__":
    main()
