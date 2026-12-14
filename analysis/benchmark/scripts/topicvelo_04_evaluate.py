#!/usr/bin/env python3
"""TopicVelo step 4: gene-space field, transition-matrix evaluation, CBDir.

Velocity synthesis (benchmark adaptation used by the project, also used in
the FastTopics DG validation):

    V[i,g] = sum_k W[i,k] * (Mu[i,g] - gamma_k(g) * Ms[i,g]) / sum_k W[i,k]

with W = row-normalised FastTopics cell-topic weights L over the topics that
model gene g, and Ms/Mu the scVelo first moments of the HVG-2000 object.

Primary graph: TopicVelo's native integrated transition matrix
(``<ds>_TransitionMatrix.npz``) from topicvelo_03_burst_tm.py.
CBDir embedding: T @ X_umap - X_umap on the dataset-native UMAP (official
``scv.tl.velocity_embedding(T=combined_TM)`` projection).

Outputs:
    results/<ds>_TopicVelo.npz
    results/<ds>_TopicVelo.json
    tables/edges_<ds>_TopicVelo.csv
    tables/summary_TopicVelo.csv  (per-dataset + POOLED + MACRO)

Usage:
    python3 scripts/topicvelo_04_evaluate.py [--dataset DS ...] [--force]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = Path(__file__).resolve().parents[3]
CACHE = ROOT / "external/topicvelo/cache"
RES = ROOT / "results"
TAB = ROOT / "tables"
LOG = ROOT / "logs"
for _d in (RES, TAB, LOG):
    _d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE / "burstkin/src"))
import burstkin  # noqa: E402

DATASETS = ["pancreas", "dentategyrus", "erythroid", "gastrulation",
            "bonemarrow", "gastr_sub300", "arabidopsis_root"]
TRUTH = (BASE / "analysis/benchmark/inputs/"
         "edge_truth_all.csv")
K = 8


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


def load_truth():
    t = pd.read_csv(TRUTH)
    for col in ["direction_known", "in_primary"]:
        if t[col].dtype == object:
            t[col] = t[col].astype(str).str.lower().eq("true")
        else:
            t[col] = t[col].astype(bool)
    return t


EXTRA_TRUTH = {
    "gastr_sub300": BASE / ("analysis/"
                            "edge_protocol/inputs/"
                            "sub300_t1_edges.csv"),
    "arabidopsis_root": BASE / ("analysis/"
                                "edge_protocol/inputs/"
                                "root_tier_edges.csv"),
}


def t1_edges(truth, ds):
    if ds in EXTRA_TRUTH:
        t = pd.read_csv(EXTRA_TRUTH[ds])
        t = t[t["in_primary"].astype(str).str.lower().eq("true")].copy()
        t = t.sort_values("edge_id")
        return t[["edge_id", "source", "target"]].reset_index(drop=True)
    t = truth[(truth["dataset"] == ds) & truth["in_primary"]].copy()
    t = t.sort_values("edge_id")
    return t[["edge_id", "source", "target"]].reset_index(drop=True)


def knn_indices(a, k=30):
    """30-NN indices; scVelo 0.3.4 stores only obsp distances, not indices."""
    if "neighbors" in a.uns and "indices" in a.uns["neighbors"]:
        return np.asarray(a.uns["neighbors"]["indices"], dtype=np.int64)
    D = a.obsp["distances"].tocsr()
    n = D.shape[0]
    kk = min(k, n - 1)
    out = np.full((n, kk), -1, dtype=np.int64)
    for i in range(n):
        lo, hi = D.indptr[i], D.indptr[i + 1]
        cols = D.indices[lo:hi]
        vals = D.data[lo:hi]
        order = np.argsort(vals, kind="stable")[:kk]
        out[i, :order.size] = cols[order]
    return out


def build_field(ds):
    """Gene-space TopicVelo field + native transition matrix."""
    d = CACHE / ds
    a = ad.read_h5ad(d / f"{ds}_prepped.h5ad")
    z = np.load(d / f"{ds}_topic_genes.npz", allow_pickle=True)
    L = np.asarray(z["L"], dtype=np.float64)
    top_genes = [sorted(str(g) for g in t) for t in z["top_genes"]]
    var_names = np.asarray(a.var_names).astype(str)
    var_pos = {g: i for i, g in enumerate(var_names)}
    Ms = np.asarray(a.layers["Ms"], dtype=np.float64)
    Mu = np.asarray(a.layers["Mu"], dtype=np.float64)
    n, g = Ms.shape

    W = L / np.maximum(L.sum(1, keepdims=True), 1e-12)
    V = np.zeros((n, g), dtype=np.float64)
    wsum = np.zeros((n, g), dtype=np.float64)
    used, missing, per_topic = [], [], []
    for k, genes in enumerate(top_genes):
        p = d / f"{ds}_T{k}_raw_spliced_Ms.npz"
        if not p.exists():
            missing.append(k)
            continue
        genes = [x for x in genes if x in var_pos]
        if not genes:
            missing.append(k)
            continue
        zz = np.load(p)
        gamma = np.asarray(zz["Optimzal Parameters"], dtype=np.float64)[:, 2]
        # the npz gene order is the sorted topic gene list used in step 3
        if len(gamma) != len(genes):
            raise ValueError(f"{ds} T{k}: {len(gamma)} params vs "
                             f"{len(genes)} genes")
        gi = np.asarray([var_pos[x] for x in genes], dtype=np.int64)
        V[:, gi] += W[:, k][:, None] * (Mu[:, gi] - gamma[None, :] * Ms[:, gi])
        wsum[:, gi] += W[:, k][:, None]
        used.append(k)
        per_topic.append(dict(
            topic=k, n_genes=len(genes),
            n_gamma_positive=int((gamma > 0).sum()),
            gamma_median=float(np.median(gamma[gamma > 0]))
            if (gamma > 0).any() else 0.0))
    nz = wsum > 0
    V[nz] /= wsum[nz]
    V = np.nan_to_num(V, nan=0.0, posinf=0.0, neginf=0.0)
    vg = np.abs(V).sum(0) > 0
    union = sorted({x for t in top_genes for x in t if x in var_pos})
    union_mask = np.isin(var_names, union)
    log(f"[{ds}] field {V.shape}; topics used {used}, missing {missing}; "
        f"topic-gene union {len(union)}; nonzero genes {int(vg.sum())}")

    TM = sp.load_npz(d / f"{ds}_TransitionMatrix.npz").tocsr()
    if TM.shape != (n, n):
        raise ValueError(f"{ds}: TM shape {TM.shape} vs {n} cells")
    with open(d / f"{ds}_prep_meta.json", encoding="utf-8") as fh:
        prep_meta = json.load(fh)
    return (a, V, vg, union_mask, union, TM, used, missing, per_topic,
            L, prep_meta)


def method_runtime(ds, prep_meta):
    """prep + FastTopics fit/DE + official burst/TM pipeline (seconds)."""
    d = CACHE / ds
    ft = json.load(open(d / f"{ds}_fasttopics_meta.json", encoding="utf-8"))
    tm = json.load(open(d / f"{ds}_topicvelo_tm_meta.json", encoding="utf-8"))
    return dict(
        prep_s=float(prep_meta.get("runtime_s", np.nan)),
        fasttopics_fit_s=float(ft.get("fit_s", np.nan)),
        fasttopics_de_s=float(ft.get("de_s", np.nan)),
        burst_tm_s=float(tm.get("runtime_s", np.nan)),
        total_s=round(float(prep_meta.get("runtime_s", 0))
                      + float(ft.get("fit_s", 0)) + float(ft.get("de_s", 0))
                      + float(tm.get("runtime_s", 0)), 1))


def run_one(ds, truth, force=False):
    out_npz = RES / f"{ds}_TopicVelo.npz"
    out_edges = TAB / f"edges_{ds}_TopicVelo.csv"
    if out_npz.exists() and out_edges.exists() and not force:
        log(f"[{ds}] result exists -- skip (--force)")
        with open(RES / f"{ds}_TopicVelo.json", encoding="utf-8") as fh:
            m = json.load(fh)
        row = dict(dataset=ds, method="TopicVelo", n_edges=m["n_edges"],
                   auc=m["auc"], correct=m["correct"], reverse=m["reverse"],
                   undirected=m["undirected"], missing=m["missing"],
                   CBDir=m["CBDir"],
                   n_edges_cbdir_evaluable=m["n_edges_cbdir_evaluable"],
                   auc_TM=m["auc_TM"], correct_TM=m["correct_TM"],
                   reverse_TM=m["reverse_TM"],
                   undirected_TM=m["undirected_TM"],
                   missing_TM=m["missing_TM"], CBDir_TM=m["CBDir_TM"],
                   n_edges_cbdir_evaluable_TM=m[
                       "n_edges_cbdir_evaluable_TM"],
                   n_genes_input=m["n_genes_input"],
                   n_topic_genes_union=m["n_topic_genes_union"],
                   n_velocity_genes=m["n_velocity_genes"], K=m["K"],
                   runtime_s=m.get("method_runtime_s", m["runtime_s"]),
                   eval_runtime_s=m["runtime_s"])
        return None, row

    t0 = time.time()
    (a, V, vg, union_mask, union, TM, used, missing, per_topic,
     L, prep_meta) = build_field(ds)
    rt = method_runtime(ds, prep_meta)
    log(f"[{ds}] method runtime: prep {rt['prep_s']:.0f}s + FastTopics "
        f"{rt['fasttopics_fit_s']:.0f}s fit + {rt['fasttopics_de_s']:.0f}s DE "
        f"+ burst/TM {rt['burst_tm_s']:.0f}s = {rt['total_s']:.0f}s")
    cells = np.asarray(a.obs_names).astype(str)
    clusters = np.asarray(a.obs["clusters"].astype(str))
    x_umap = np.asarray(a.obsm["X_umap"], dtype=np.float32)
    knn30 = knn_indices(a, 30)

    # --- primary graph: standard evaluation scaffold -----------------------
    # TopicVelo velocity field on TopicVelo's own 30-NN graph (ANALYSIS_PLAN
    # section 2.2: method's own kNN + velocity graph on its velocity field).
    a.layers["topicvelo_velocity"] = sp.csr_matrix(V.astype(np.float32))
    a.var["velocity_genes"] = vg
    G = burstkin.velocity_graph(a, vkey="topicvelo_velocity", xkey="Ms")
    v_emb = burstkin.velocity_embedding(a, basis="umap").astype(np.float32)

    # --- sensitivity: TopicVelo native integrated transition matrix --------
    a.uns["velocity_graph"] = TM
    v_emb_tm = burstkin.velocity_embedding(
        a, basis="umap").astype(np.float32)
    a.obsm["velocity_umap"] = v_emb

    edges = t1_edges(truth, ds)
    tr = burstkin.cluster_transitions(
        labels=clusters, graph=G,
        edges=edges[["edge_id", "source", "target"]])
    tr_tm = burstkin.cluster_transitions(
        labels=clusters, graph=TM,
        edges=edges[["edge_id", "source", "target"]])
    tr.edges.insert(0, "dataset", ds)
    tr.edges.insert(1, "method", "TopicVelo")
    for col, new_col in [("E_ab", "E_ab_TM"), ("E_ba", "E_ba_TM"),
                         ("ratio", "ratio_TM"), ("status", "status_TM"),
                         ("log_ratio", "log_ratio_TM"),
                         ("M_ab", "M_ab_TM"), ("M_ba", "M_ba_TM")]:
        tr.edges[new_col] = tr_tm.edges[col].to_numpy()
    tr.edges.to_csv(out_edges, index=False)
    s, st = tr.summary, tr_tm.summary
    log(f"[{ds}] field-graph AUC={s['auc']:.4f}; C/R/U/M="
        f"{s['correct']}/{s['reverse']}/{s['undirected']}/{s['missing']}; "
        f"native-TM AUC={st['auc']:.4f}; C/R/U/M="
        f"{st['correct']}/{st['reverse']}/{st['undirected']}/{st['missing']}")

    edge_list = list(zip(edges["source"].astype(str),
                         edges["target"].astype(str)))
    e = ad.AnnData(X=sp.csr_matrix((a.n_obs, 1), dtype=np.float32))
    e.obs_names = cells
    e.obs["clusters"] = pd.Categorical(clusters)
    e.obsm["X_umap"] = x_umap
    e.obsm["velocity_umap"] = v_emb
    e.obsm["velocity_umap_TM"] = v_emb_tm
    e.uns["neighbors"] = {"indices": knn30}
    scores, mean_cbd = burstkin.cross_boundary_correctness(
        e, "clusters", "burst_velocity", edge_list,
        velocity_embedding_key="velocity_umap")
    scores_tm, mean_cbd_tm = burstkin.cross_boundary_correctness(
        e, "clusters", "burst_velocity", edge_list,
        velocity_embedding_key="velocity_umap_TM")
    n_eval = int(sum(np.isfinite(v) for v in scores.values()))
    n_eval_tm = int(sum(np.isfinite(v) for v in scores_tm.values()))
    log(f"[{ds}] CBDir(field)={mean_cbd:.4f} ({n_eval}/{len(edge_list)}); "
        f"CBDir(native TM)={mean_cbd_tm:.4f} "
        f"({n_eval_tm}/{len(edge_list)})")

    Vc = sp.csr_matrix(V.astype(np.float32))
    Gc = sp.csr_matrix(G)
    np.savez_compressed(
        out_npz,
        V_data=Vc.data, V_indices=Vc.indices, V_indptr=Vc.indptr,
        V_shape=np.asarray(Vc.shape, dtype=np.int64),
        genes=np.asarray(a.var_names).astype(str),
        velocity_genes=vg,
        topic_gene_union_mask=union_mask,
        cells=cells, clusters=clusters,
        x_umap=x_umap,
        velocity_umap=v_emb,
        velocity_umap_nativeTM=v_emb_tm,
        knn30=knn30,
        graph_data=Gc.data.astype(np.float32),
        graph_indices=Gc.indices.astype(np.int32),
        graph_indptr=Gc.indptr.astype(np.int64),
        graph_shape=np.asarray(Gc.shape, dtype=np.int64),
        TM_data=TM.data.astype(np.float32),
        TM_indices=TM.indices.astype(np.int32),
        TM_indptr=TM.indptr.astype(np.int64),
        TM_shape=np.asarray(TM.shape, dtype=np.int64),
        L=np.asarray(L, dtype=np.float64),
    )
    meta = dict(
        dataset=ds, method="TopicVelo",
        algorithm="FastTopics 0.7.38 (R) fit_topic_model + de_analysis; "
                  "official TopicVelo per-topic burst inference + integrated "
                  "transition matrix",
        K=K, topics_used=used, topics_missing=missing,
        n_cells=int(a.n_obs), n_genes_input=int(a.n_vars),
        n_topic_genes_union=int(len(union)),
        n_velocity_genes=int(vg.sum()),
        n_velocity_nonzero_cells=int((np.abs(V).sum(1) > 0).sum()),
        field_formula="V[i,g] = sum_k W[i,k]*(Mu[i,g]-gamma_k(g)*Ms[i,g]) "
                      "/ sum_k W[i,k]",
        topic_weights="row-normalised FastTopics L (all topics)",
        graph_primary="TopicVelo velocity field + burstkin.velocity_graph "
                      "on the method's own scVelo 30-NN (two-hop)",
        graph_sensitivity="TopicVelo native integrated transition matrix",
        umap=prep_meta.get("umap", "unknown"),
        velocity_embedding="G @ X_umap - X_umap (burstkin.velocity_embedding)",
        velocity_embedding_nativeTM="T @ X_umap - X_umap",
        auc=float(s["auc"]), n_edges=int(s["n_edges"]),
        correct=int(s["correct"]), reverse=int(s["reverse"]),
        undirected=int(s["undirected"]), missing=int(s["missing"]),
        CBDir=float(mean_cbd), n_edges_cbdir_evaluable=n_eval,
        auc_TM=float(st["auc"]), correct_TM=int(st["correct"]),
        reverse_TM=int(st["reverse"]), undirected_TM=int(st["undirected"]),
        missing_TM=int(st["missing"]), CBDir_TM=float(mean_cbd_tm),
        n_edges_cbdir_evaluable_TM=n_eval_tm,
        per_topic=per_topic,
        method_runtime=rt,
        method_runtime_s=rt["total_s"],
        runtime_s=round(time.time() - t0, 1),
    )
    with open(RES / f"{ds}_TopicVelo.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, default=str)
    row = dict(dataset=ds, method="TopicVelo", n_edges=int(s["n_edges"]),
               auc=float(s["auc"]), correct=int(s["correct"]),
               reverse=int(s["reverse"]), undirected=int(s["undirected"]),
               missing=int(s["missing"]), CBDir=float(mean_cbd),
               n_edges_cbdir_evaluable=n_eval,
               auc_TM=float(st["auc"]), correct_TM=int(st["correct"]),
               reverse_TM=int(st["reverse"]),
               undirected_TM=int(st["undirected"]),
               missing_TM=int(st["missing"]), CBDir_TM=float(mean_cbd_tm),
               n_edges_cbdir_evaluable_TM=n_eval_tm,
               n_genes_input=int(a.n_vars),
               n_topic_genes_union=int(len(union)),
               n_velocity_genes=int(vg.sum()), K=K,
               runtime_s=rt["total_s"],
               eval_runtime_s=meta["runtime_s"])
    del a, V, Vc, Gc, TM, e
    return tr.edges, row


def paired_auc(s):
    s = np.asarray(s, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return np.nan
    return float(roc_auc_score(np.r_[np.ones(s.size), np.zeros(s.size)],
                               np.r_[s, -s]))


def summarize(rows):
    per = pd.DataFrame(rows)
    if per.empty:
        return
    per = per.sort_values("dataset").reset_index(drop=True)
    per.to_csv(TAB / "summary_TopicVelo.csv", index=False)
    frames = []
    for ds in per["dataset"]:
        p = TAB / f"edges_{ds}_TopicVelo.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    edges = pd.concat(frames, ignore_index=True)
    s = edges["log_ratio"].to_numpy(float)
    s_tm = edges["log_ratio_TM"].to_numpy(float)
    vc = edges["status"].value_counts()
    vc_tm = edges["status_TM"].value_counts()
    pooled = dict(
        dataset="POOLED", method="TopicVelo", n_edges=len(edges),
        auc=paired_auc(s), correct=int(vc.get("correct", 0)),
        reverse=int(vc.get("reverse", 0)),
        undirected=int(vc.get("undirected", 0)),
        missing=int(vc.get("missing", 0)),
        CBDir=float(np.average(
            per["CBDir"].dropna(),
            weights=per.loc[per["CBDir"].notna(),
                            "n_edges_cbdir_evaluable"])),
        n_edges_cbdir_evaluable=int(per["n_edges_cbdir_evaluable"].sum()),
        auc_TM=paired_auc(s_tm),
        correct_TM=int(vc_tm.get("correct", 0)),
        reverse_TM=int(vc_tm.get("reverse", 0)),
        undirected_TM=int(vc_tm.get("undirected", 0)),
        missing_TM=int(vc_tm.get("missing", 0)),
        CBDir_TM=float(np.average(
            per["CBDir_TM"].dropna(),
            weights=per.loc[per["CBDir_TM"].notna(),
                            "n_edges_cbdir_evaluable_TM"])),
        n_edges_cbdir_evaluable_TM=int(
            per["n_edges_cbdir_evaluable_TM"].sum()),
        n_genes_input=np.nan, n_topic_genes_union=np.nan,
        n_velocity_genes=np.nan, K=np.nan, runtime_s=np.nan)
    macro = dict(
        dataset="MACRO", method="TopicVelo", n_edges=np.nan,
        auc=float(per["auc"].mean()), correct=np.nan, reverse=np.nan,
        undirected=np.nan, missing=np.nan,
        CBDir=float(per["CBDir"].mean()),
        n_edges_cbdir_evaluable=int(per["n_edges_cbdir_evaluable"].sum()),
        auc_TM=float(per["auc_TM"].mean()), correct_TM=np.nan,
        reverse_TM=np.nan, undirected_TM=np.nan, missing_TM=np.nan,
        CBDir_TM=float(per["CBDir_TM"].mean()),
        n_edges_cbdir_evaluable_TM=int(
            per["n_edges_cbdir_evaluable_TM"].sum()),
        n_genes_input=np.nan, n_topic_genes_union=np.nan,
        n_velocity_genes=np.nan, K=np.nan, runtime_s=np.nan)
    out = pd.concat([per, pd.DataFrame([pooled, macro])], ignore_index=True)
    out.to_csv(TAB / "summary_TopicVelo.csv", index=False)
    log(f"summary: per-dataset rows={len(per)}; "
        f"field-graph POOLED AUC={pooled['auc']:.4f}; "
        f"MACRO AUC={macro['auc']:.4f}; "
        f"native-TM POOLED AUC={pooled['auc_TM']:.4f}; "
        f"MACRO AUC={macro['auc_TM']:.4f}")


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
        with Tee(LOG / f"TopicVelo_evaluate_{ds}.log"):
            log(f"command: topicvelo_04_evaluate.py --dataset {ds}")
            edges, row = run_one(ds, truth, force=args.force)
            if row is not None:
                rows.append(row)
    if rows:
        summarize(rows)


if __name__ == "__main__":
    main()
