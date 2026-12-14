#!/usr/bin/env python3
"""Fairness check for the root DPT-defined MEM evaluation.

Question
--------
The BurstKin DPT zones are computed on the BurstKin preprocessing PCA /
exact30 weighted graph.  BurstKin's velocity graph is built on the same
PCA recipe, whereas external methods have their own PCA / neighbour graph /
velocity.  All methods are scored on each zone source; the BurstKin source
is its canonical exact30 axis.

This script:
1. Builds a method-specific DPT zone source from each method's own 30-NN
   graph (same root cell, same per-cell-type DPT tercile rule).  BurstKin
   uses its exact30 weighted graph from the retained velocity-analysis
   AnnData; external methods use their saved graphs (a binary symmetric
   graph when only KNN indices were saved, native weighted connectivities
   for scVelo and cell2fate).
2. Compares each zone source with the BurstKin zones (ARI / weighted kappa /
   exact agreement) and with the BurstKin DPT pseudotime (Spearman).
3. Scores every method on every zone source.

No velocity model is refitted.  scVelo velocity graphs are rebuilt from the
saved velocity fields with the official-protocol loader.

Outputs (analysis/fig5/results/tables):
    fig5_zone_agreement.csv
    fig5_zone_agreement_summary.csv
    fig5_zone_confusion_scvelo.csv
    fig5_zone_source_edges.csv
    fig5_zone_source_matrix.csv
    fig5_zone_source_matrix_wide.csv
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("NUMBA_NUM_THREADS", "16")

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
FIG5 = HERE.parent
PAPER = FIG5.parents[1]
BASE = PAPER
AN = PAPER / "analysis"
OFF = AN / "edge_protocol"
ROOT = AN / "fig5/root_velo"
TAB = FIG5 / "results/tables"
TAB.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE / "burstkin/src"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EZ = load_module("eval_zone_all_methods",
                 OFF / "scripts/eval_zone_all_methods.py")
SCO = load_module("run_official_scvelo",
                  AN / "scvelo_official/run_official_scvelo.py")
SR = load_module("fig5_status_rule", HERE / "fig5_status_rule.py")

MEM_GROUPS = [
    "RootCap_early", "RootCap_PD", "LRC", "LRC_initial", "Epidermis",
    "Cortex", "Endodermis", "Xylem", "XPP", "MCC",
]
METHOD_ORDER = [
    "BurstKin", "velocyto", "UniTVelo", "TopicVelo", "cell2fate",
    "scVelo_stochastic", "scVelo_deterministic", "scVelo_dynamical",
]
ROOT_BARCODE = "TGAGACTGTCAGGTAG"
DPT_SOURCE_LABELS = {
    # velocyto's evaluation graph is the common BurstKin exact30 graph; this
    # source is therefore a duplicate-graph control, not a native velocyto
    # PCA/graph.
    "velocyto": "velocyto (common exact30)",
    "UniTVelo": "UniTVelo (own 30-NN)",
    "TopicVelo": "TopicVelo (own 30-NN)",
    "cell2fate": "cell2fate (latent-module 30-NN)",
    "scVelo_stochastic": "scVelo (own 30-NN)",
}
DPT_SOURCES = list(DPT_SOURCE_LABELS)
LABEL_TO_KEY = {v: k for k, v in DPT_SOURCE_LABELS.items()}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_canonical():
    z = np.load(EZ.ART["burstkin"], allow_pickle=True)
    cells = np.asarray([str(c) for c in z["cells"]])
    ann = pd.read_csv(ROOT / "inputs/cell_annotation.csv",
                      index_col=0).loc[cells]
    lab = pd.read_csv(ROOT / "inputs/state_labels.csv")
    if not lab["barcode"].is_unique:
        raise ValueError("duplicate barcodes in state_labels.csv")
    lab = lab.set_index("barcode").loc[cells]
    grp = EZ.group_labels(lab["cell_type"].astype(str).values,
                          lab["lineage"].astype(str).values)
    return dict(
        cells=cells,
        cell_type=ann["cell_type"].astype(str).values,
        dpt=ann["dpt_pseudotime"].astype(float).values,
        zone=ann["zone"].astype(str).values,
        group=grp,
    )


def to_canonical(values, cells, canonical):
    if np.array_equal(cells, canonical):
        return values
    if set(cells.tolist()) != set(canonical.tolist()):
        raise ValueError("cell barcode set differs from canonical order")
    lookup = {c: i for i, c in enumerate(cells)}
    return values[np.asarray([lookup[c] for c in canonical], dtype=np.int64)]


def clean_dpt(dpt):
    dpt = np.asarray(dpt, dtype=float)
    finite = np.isfinite(dpt)
    if not finite.any():
        raise ValueError("DPT has no finite values")
    return np.where(finite, dpt, np.max(dpt[finite]))


def dpt_from_graph(G, cells, root_barcode):
    G = sp.csr_matrix(G)
    if G.shape != (len(cells), len(cells)):
        raise ValueError(f"graph shape {G.shape} != {len(cells)} cells")
    a = ad.AnnData(X=np.zeros((len(cells), 1), dtype=np.float32))
    a.obs_names = np.asarray(cells, dtype=str)
    a.obsp["connectivities"] = G
    a.uns["neighbors"] = dict(
        connectivities_key="connectivities",
        params=dict(method="umap", n_neighbors=30))
    hits = np.where(np.asarray(cells, dtype=str) == root_barcode)[0]
    if hits.size != 1:
        raise ValueError(f"root barcode not found once: {hits.size}")
    a.uns["iroot"] = int(hits[0])
    sc.tl.diffmap(a, n_comps=15, random_state=0)
    sc.tl.dpt(a, n_dcs=10)
    return clean_dpt(a.obs["dpt_pseudotime"].values)


def zones_from_dpt(dpt, cell_type):
    """Per-cell-type DPT terciles, matching 03_build_anndata.py."""
    dpt = np.asarray(dpt, dtype=float)
    cell_type = np.asarray(cell_type, dtype=str)
    zones = np.empty(len(dpt), dtype=object)
    for t in pd.unique(cell_type):
        idx = np.where(cell_type == t)[0]
        if idx.size == 0:
            continue
        if t == "Quiescent Center":
            zones[idx] = "Meristem"
        elif t in ("Columella", "Lateral Root Cap"):
            rank = pd.Series(dpt[idx]).rank(pct=True).values
            zones[idx] = np.where(rank < 0.5, "Proximal", "Distal")
        else:
            rank = pd.Series(dpt[idx]).rank(pct=True).values
            zones[idx] = np.where(
                rank < 1 / 3, "Meristem",
                np.where(rank < 2 / 3, "Elongation", "Maturation"))
    return zones.astype(str)


def binary_conn_from_knn(knn, n_obs):
    """Symmetric binary union of kNN edges, ignoring -1 padding."""
    knn = np.asarray(knn, dtype=np.int64)
    rows = np.repeat(np.arange(knn.shape[0]), knn.shape[1])
    cols = knn.ravel()
    keep = cols >= 0
    rows, cols = rows[keep], cols[keep]
    A = sp.csr_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, cols)),
        shape=(int(n_obs), int(n_obs)))
    A = ((A + A.T) > 0).astype(np.float32)
    A.setdiag(1.0)
    return A.tocsr()


def load_knn(path):
    z = np.load(path, allow_pickle=True)
    cells = np.asarray([str(c) for c in z["cells"]])
    return np.asarray(z["knn30"], dtype=np.int64), cells


def load_conn(path, prefix="conn_"):
    z = np.load(path, allow_pickle=True)
    shape = tuple(int(x) for x in z[f"{prefix}shape"])
    G = sp.csr_matrix((z[f"{prefix}data"], z[f"{prefix}indices"],
                       z[f"{prefix}indptr"]), shape=shape)
    cells = np.asarray([str(c) for c in z["cells"]])
    return G, cells


def build_dpt_sources(D):
    """Return method -> (G_dpt, cells, dpt_can, zone_can)."""
    sources = {}

    def add(name, G, cells):
        dpt = dpt_from_graph(G, cells, ROOT_BARCODE)
        dpt_can = to_canonical(dpt, cells, D["cells"])
        zone = zones_from_dpt(dpt_can, D["cell_type"])
        sources[name] = dict(G=G, cells=cells, dpt=dpt_can, zone=zone)
        log(f"DPT {name}: finite={np.isfinite(dpt).sum()}/{len(dpt)}; "
            f"zones={len(set(zone))}")

    # BurstKin's own axis uses its exact30 weighted graph, the same graph
    # as the canonical preprocessing DPT.  Read it from the retained
    # velocity-analysis AnnData in backed mode (no expression loading).
    h5ad = AN / "edge_protocol/inputs/root_pre_with_labels.h5ad"
    a = ad.read_h5ad(h5ad, backed="r")
    add("BurstKin", sp.csr_matrix(a.obsp["velo30_connectivities"]),
        np.asarray(a.obs_names).astype(str))
    del a

    for name, key in (("velocyto", "velocyto"),
                      ("UniTVelo", "unitvelo"),
                      ("TopicVelo", "topicvelo")):
        knn, cells = load_knn(EZ.ART[key])
        add(name, binary_conn_from_knn(knn, len(cells)), cells)

    # cell2fate saves its native latent-module connectivities; use the
    # weighted graph rather than a binary top-30 graph.
    conn, cells = load_conn(EZ.ART["cell2fate_raw"])
    add("cell2fate", conn, cells)

    # scVelo: one official AnnData / PCA / neighbour graph; use its native
    # weighted connectivities for DPT, then rebuild the three velocity graphs
    # from the saved velocity fields.
    log("scVelo: rebuilding official AnnData")
    a = SCO.build_adata(EZ.DS)
    cells = np.asarray(a.obs_names).astype(str)
    G_dpt = a.obsp["connectivities"].tocsr()
    add("scVelo_stochastic", G_dpt, cells)
    log("scVelo: rebuilding velocity graphs from saved fields")
    scv_graphs = {}
    for mode in ("stochastic", "deterministic", "dynamical"):
        saved = SCO.load_saved_field(EZ.DS, mode)
        b, meta = SCO.run_mode_from_saved(
            a, EZ.DS, mode, n_jobs=16, saved=saved)
        scv_graphs[f"scVelo_{mode}"] = (
            sp.csr_matrix(b.uns["velocity_graph"]), cells, "field_graph")
        log(f"scVelo_{mode}: graph nnz={scv_graphs[f'scVelo_{mode}'][0].nnz}; "
            f"umap_drift={meta['umap_drift']:.1e}")
        del b
    del a
    return sources, scv_graphs


def label_set(D, zones):
    labels = np.asarray([
        f"{g}|{z}" if g != "excluded" else "excluded"
        for g, z in zip(D["group"], zones)], dtype=object)
    mask = labels != "excluded"
    cats = list(pd.unique(labels[mask]))
    pos = {c: i for i, c in enumerate(cats)}
    return labels, mask, cats, pos


def agreement_rows(D, name, zone_alt):
    ref = D["zone"]
    ct = D["cell_type"]
    rows = []
    for t in pd.unique(ct):
        idx = np.where(ct == t)[0]
        if idx.size < 2:
            continue
        a, b = ref[idx], zone_alt[idx]
        cats = sorted(set(a) | set(b))
        if len(cats) < 2:
            kappa = 1.0
        else:
            kappa = cohen_kappa_score(a, b, weights="linear")
        rows.append(dict(
            method=name, scope="cell_type", cell_type=t, n_cells=int(idx.size),
            exact_fraction=float(np.mean(a == b)),
            weighted_kappa=float(kappa),
            ari=float(adjusted_rand_score(a, b))))
    if rows:
        n = np.asarray([r["n_cells"] for r in rows], dtype=float)
        rows.append(dict(
            method=name, scope="overall", cell_type="all",
            n_cells=int(n.sum()),
            exact_fraction=float(np.mean(ref == zone_alt)),
            weighted_kappa=float(np.average(
                [r["weighted_kappa"] for r in rows], weights=n)),
            ari=float(adjusted_rand_score(ref, zone_alt))))
    else:
        rows.append(dict(method=name, scope="overall", cell_type="all",
                         n_cells=len(ref),
                         exact_fraction=float(np.mean(ref == zone_alt)),
                         weighted_kappa=np.nan,
                         ari=float(adjusted_rand_score(ref, zone_alt))))
    return rows


def main():
    t0 = time.time()
    D = load_canonical()
    sources, scv_graphs = build_dpt_sources(D)

    # ---- zone agreement ---------------------------------------------------
    agree = []
    for key in DPT_SOURCES:
        agree += agreement_rows(
            D, DPT_SOURCE_LABELS[key], sources[key]["zone"])
    agree = pd.DataFrame(agree)
    agree.to_csv(TAB / "fig5_zone_agreement.csv", index=False)

    summ = agree[agree.scope == "overall"].copy()
    summ["dpt_spearman"] = [
        float(spearmanr(D["dpt"], sources[LABEL_TO_KEY[m]]["dpt"]).correlation)
        for m in summ["method"]]
    within = agree[agree.scope == "cell_type"].copy()
    extra_rows = []
    for method, g in within.groupby("method"):
        extra_rows.append(dict(
            method=method,
            within_kappa_mean=float(np.average(
                g.weighted_kappa, weights=g.n_cells)),
            within_kappa_min=float(np.nanmin(g.weighted_kappa)),
            within_exact_mean=float(np.average(
                g.exact_fraction, weights=g.n_cells)),
        ))
    summ = summ.merge(pd.DataFrame(extra_rows), on="method", how="left")
    summ = summ[[
        "method", "dpt_spearman", "n_cells", "exact_fraction",
        "weighted_kappa", "ari", "within_kappa_mean", "within_kappa_min",
        "within_exact_mean"]]
    summ.to_csv(TAB / "fig5_zone_agreement_summary.csv", index=False)

    # scVelo zone confusion, per cell type.
    conf = []
    zc = sources["scVelo_stochastic"]["zone"]
    for t in pd.unique(D["cell_type"]):
        idx = np.where(D["cell_type"] == t)[0]
        tab = pd.crosstab(D["zone"][idx], zc[idx])
        for a, row in tab.iterrows():
            for b, n in row.items():
                conf.append(dict(cell_type=t, burstkin_zone=a,
                                 scvelo_zone=b, n_cells=int(n)))
    pd.DataFrame(conf).to_csv(
        TAB / "fig5_zone_confusion_scvelo.csv", index=False)

    # ---- method x zone-source matrix -------------------------------------
    # Method velocity graphs.
    graphs = {}
    for name, key in (("BurstKin", "burstkin"),
                      ("velocyto", "velocyto"),
                      ("UniTVelo", "unitvelo"),
                      ("TopicVelo", "topicvelo")):
        graphs[name] = EZ.load_saved_graph(name, EZ.ART[key])
    graphs["cell2fate"] = EZ.build_cell2fate()
    graphs.update(scv_graphs)

    zone_sources = [("BurstKin", sources["BurstKin"]["zone"])]
    zone_sources += [(DPT_SOURCE_LABELS[k], sources[k]["zone"])
                     for k in DPT_SOURCES]

    rows = []
    for src, zones in zone_sources:
        labels, mask, cats, pos = label_set(D, zones)
        log(f"scoring zone source {src}: {len(cats)} labels; "
            f"excluded={int((~mask).sum())}")
        for name in METHOD_ORDER:
            G, cells, kind = graphs[name]
            for row in EZ.score_graph(
                    name, G, cells, D["cells"], labels, mask, cats, pos,
                    kind):
                row = dict(row)
                row["zone_source"] = src
                rows.append(row)
    edges = pd.DataFrame(rows)
    edges.to_csv(TAB / "fig5_zone_source_edges.csv", index=False)

    summary = []
    for src, _ in zone_sources:
        for name in METHOD_ORDER:
            g = edges[(edges.zone_source == src)
                      & (edges.method == name)].copy()
            g["status"] = [SR.status_e(x, y)[0]
                           for x, y in zip(g.E_ab, g.E_ba)]
            gm = g[g["group"].isin(MEM_GROUPS)]
            p = EZ.status_counts(gm)
            a = EZ.status_counts(g)
            summary.append(dict(
                method=name, zone_source=src,
                mem18_correct=p["correct"],
                mem18_reverse=p["reverse"],
                mem18_undirected=p["undirected"],
                mem18_string=f"{p['correct']}/{p['reverse']}/"
                             f"{p['undirected']}",
                all19_correct=a["correct"], all19_reverse=a["reverse"],
                all19_undirected=a["undirected"],
                all19_string=f"{a['correct']}/{a['reverse']}/"
                             f"{a['undirected']}",
                paired_auc=EZ.paired_auc(gm["E_ab"], gm["E_ba"]),
                soft_auc=EZ.soft_auc(gm["E_ab"], gm["E_ba"]),
            ))
    matrix = pd.DataFrame(summary)
    matrix.to_csv(TAB / "fig5_zone_source_matrix.csv", index=False)

    wide = matrix.pivot(index="method", columns="zone_source",
                        values="mem18_string").reindex(METHOD_ORDER)
    wide = wide.reindex(columns=[s for s, _ in zone_sources])
    wide.to_csv(TAB / "fig5_zone_source_matrix_wide.csv")
    log("wrote fairness tables")
    log(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
