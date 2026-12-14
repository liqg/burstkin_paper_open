#!/usr/bin/env python3
"""Run the official scVelo pipeline on the five benchmark datasets.

The official tutorial (scVelo 0.2.x) is:

    scv.pp.filter_and_normalize(adata, min_shared_counts=20, n_top_genes=2000)
    scv.pp.moments(adata, n_pcs=30, n_neighbors=30)
    scv.tl.velocity(adata)              # stochastic by default
    scv.tl.velocity_graph(adata)

scVelo 0.3.4 removed ``n_top_genes`` from ``filter_and_normalize``.  The same
official steps are reproduced explicitly:

    scv.pp.filter_genes(min_shared_counts=20)
    scv.pp.normalize_per_cell()
    sc.pp.highly_variable_genes(n_top_genes=2000, flavor='seurat')
    subset to the 2,000 HVGs
    scv.pp.log1p()
    scv.pp.moments(n_pcs=30, n_neighbors=30)
    scv.tl.velocity(mode=...)
    scv.tl.velocity_graph()

Modes: deterministic, stochastic (official default), dynamical.
For dynamical, ``scv.tl.recover_dynamics`` is run first.

Outputs (per dataset x mode):
    results/<ds>_<mode>.npz       velocity field + metadata
    tables/edges_<ds>_<mode>.csv  fixed T1 edge scores
    tables/summary_<mode>.csv     pooled/per-dataset AUC

Truth edges are loaded with ``benchmark/external/common_eval.py``,
which handles the dataset aliases and extra truth files used by the newer
datasets (``gastr_sub300`` -> gastrulation T1; ``arabidopsis_root`` ->
``edge_protocol/inputs/root_tier_edges.csv``).

``--from-saved`` reuses the velocity fields already stored in
``results/<ds>_<mode>.npz`` instead of refitting: the official preprocessing
is rebuilt with ``build_adata``, the saved field is attached, and only the
velocity graph / embedding are recomputed (identically to ``run_mode``).
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
BASE = Path(__file__).resolve().parents[2]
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
TRUTH = (BASE / "analysis/benchmark/inputs/"
         "edge_truth_all.csv")
RES = HERE / "results"
TAB = HERE / "tables"
LOG = HERE / "logs"
for d in (RES, TAB, LOG):
    d.mkdir(parents=True, exist_ok=True)

# Shared truth loader: handles the five original datasets, the gastrulation
# alias for gastr_sub300 and the root TIER edges for arabidopsis_root.
sys.path.insert(0, str(BASE / "analysis/benchmark/"
                             "external"))
from common_eval import load_truth  # noqa: E402

MIN_SHARED = 20
N_TOP_GENES = 2000
N_PCS = 30
N_NEIGHBORS = 30
SEED = 0
EPS = 1e-6


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def patch_stochastic_numpy2():
    """scVelo 0.3.4 + numpy 2 scalar-assignment compatibility patch."""
    import importlib
    import scvelo.tools.optimization as so
    sv = importlib.import_module("scvelo.tools.velocity")
    src = inspect.getsource(so.leastsq_generalized)
    bad = ("gamma[i] = np.linalg.pinv(A.T.dot(A)).dot(A.T.dot(y[:, i]))")
    good = ("gamma[i] = float(np.asarray("
            "np.linalg.pinv(A.T.dot(A)).dot(A.T.dot(y[:, i]))"
            ").ravel()[0])")
    if bad not in src:
        log("stochastic numpy-2 patch: target line not found")
        return False
    src = src.replace(bad, good)
    ns = dict(so.__dict__)
    exec(compile(src, "<scvelo_leastsq_patched>", "exec"), ns)
    so.leastsq_generalized = ns["leastsq_generalized"]
    sv.leastsq_generalized = ns["leastsq_generalized"]
    return True


def build_adata(ds: str):
    import anndata as ad
    import scanpy as sc
    import scvelo as scv

    raw = ad.read_h5ad(RAW[ds])
    S = sp.csr_matrix(raw.layers["spliced"]).astype(np.float32)
    U = sp.csr_matrix(raw.layers["unspliced"]).astype(np.float32)
    key = CLUSTER_KEY[ds]
    clusters = raw.obs[key].astype(str).values

    a = ad.AnnData(X=sp.csr_matrix(S + U))
    a.obs_names = raw.obs_names.astype(str)
    a.var_names = raw.var_names.astype(str)
    a.layers["spliced"] = S
    a.layers["unspliced"] = U
    a.obs["clusters"] = pd.Categorical(clusters)
    log(f"[{ds}] raw {a.shape}; clusters={len(set(clusters))}")

    # Official filter_and_normalize steps, reproduced for scVelo 0.3.4.
    scv.pp.filter_genes(a, min_shared_counts=MIN_SHARED)
    n_shared = a.n_vars
    scv.pp.normalize_per_cell(a)
    # Scanpy >=1.10 expects seurat-flavor input to be log1p-transformed and
    # applies expm1 internally.  This reproduces the official 0.2.x
    # filter_genes_dispersion(log=True) on normalized counts.
    sc.pp.log1p(a)  # scVelo 0.3.4 removed scv.pp.log1p
    sc.pp.highly_variable_genes(a, n_top_genes=N_TOP_GENES, flavor="seurat")
    n_hvg = int(a.var["highly_variable"].sum())
    a = a[:, a.var["highly_variable"]].copy()
    log(f"[{ds}] shared>=20 genes={n_shared}; HVG subset={n_hvg}")

    scv.pp.moments(a, n_pcs=N_PCS, n_neighbors=N_NEIGHBORS)
    sc.tl.umap(a, random_state=SEED)
    log(f"[{ds}] official moments + UMAP done; "
        f"neighbors k={a.uns['neighbors']['params']['n_neighbors']}")
    return a


def run_mode(a, ds: str, mode: str, n_jobs: int):
    import scvelo as scv

    b = a.copy()
    t0 = time.time()
    if mode == "dynamical":
        log(f"[{ds}] recover_dynamics ...")
        scv.tl.recover_dynamics(b, n_jobs=n_jobs)
        log(f"[{ds}] recover_dynamics done in {time.time()-t0:.0f}s")
    scv.tl.velocity(b, mode=mode)
    n_vg = int(np.asarray(b.var["velocity_genes"]).sum())
    scv.tl.velocity_graph(b, vkey="velocity", n_jobs=n_jobs,
                          show_progress_bar=False)
    scv.tl.velocity_embedding(b, basis="umap", vkey="velocity")

    V = b.layers["velocity"]
    if not sp.issparse(V):
        V = sp.csr_matrix(np.asarray(V, dtype=np.float32))
    V = V.tocsr().astype(np.float32)
    V = V[:, np.asarray(b.var["velocity_genes"], dtype=bool)]
    genes = np.asarray(b.var_names, dtype=str)[
        np.asarray(b.var["velocity_genes"], dtype=bool)]
    meta = dict(
        dataset=ds, mode=mode, n_cells=int(b.n_obs), n_genes=int(b.n_vars),
        n_velocity_genes=n_vg, n_pcs=N_PCS, n_neighbors=N_NEIGHBORS,
        min_shared=MIN_SHARED, n_top_genes=N_TOP_GENES,
        velocity_graph_nnz=int(b.uns["velocity_graph"].nnz),
        runtime_s=round(time.time() - t0, 1),
    )
    np.savez_compressed(
        RES / f"{ds}_{mode}.npz",
        V_data=V.data, V_indices=V.indices, V_indptr=V.indptr,
        V_shape=np.array(V.shape),
        genes=genes,
        velocity_genes=np.asarray(b.var["velocity_genes"], dtype=bool),
        cells=np.asarray(b.obs_names, dtype=str),
        clusters=np.asarray(b.obs["clusters"].astype(str)),
        x_umap=np.asarray(b.obsm["X_umap"], dtype=np.float32),
        velocity_umap=np.asarray(b.obsm["velocity_umap"], dtype=np.float32),
    )
    log(f"[{ds}] {mode}: velocity_genes={n_vg}; "
        f"graph_nnz={meta['velocity_graph_nnz']}; "
        f"{time.time()-t0:.0f}s")
    return b, meta


def evaluate(b, ds: str, mode: str):
    from sys import path as _path
    _path.insert(0, str(BASE / "analysis/fig5/root_velo/scripts"))
    import mem_engine as ME

    G = sp.csr_matrix(b.uns["velocity_graph"])
    labels = b.obs["clusters"].astype(str).values
    cats = sorted(set(labels))
    M = ME.cluster_matrix(G, labels, cats)
    frac = ME.cluster_fractions(labels, cats)
    pos = {c: i for i, c in enumerate(cats)}
    # load_truth(ds) already restricts to the dataset's primary directed
    # edges, including the gastr_sub300 alias and arabidopsis_root extras.
    d = load_truth(ds)
    d = d[d["dataset"].astype(str).eq(ds) & d["in_primary"].astype(bool)]
    rows = []
    for r in d.itertuples(index=False):
        if r.source not in pos or r.target not in pos:
            rows.append(dict(edge_id=r.edge_id, dataset=ds, mode=mode,
                             source=r.source, target=r.target,
                             E_ab=np.nan, E_ba=np.nan, ratio=np.nan,
                             status="missing"))
            continue
        i, j = pos[r.source], pos[r.target]
        Eab = float(M[i, j] / frac[j]) if frac[j] > 0 else np.nan
        Eba = float(M[j, i] / frac[i]) if frac[i] > 0 else np.nan
        st, ratio = ME.status_e(Eab, Eba, rule=1.3)
        rows.append(dict(edge_id=r.edge_id, dataset=ds, mode=mode,
                         source=r.source, target=r.target,
                         E_ab=Eab, E_ba=Eba, ratio=ratio, status=st))
    out = pd.DataFrame(rows)
    out.to_csv(TAB / f"edges_{ds}_{mode}.csv", index=False)
    return out


def load_saved_field(ds: str, mode: str):
    """Load a saved velocity field from results/<ds>_<mode>.npz."""
    path = RES / f"{ds}_{mode}.npz"
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=True)
    V = sp.csr_matrix(
        (z["V_data"], z["V_indices"], z["V_indptr"]),
        shape=tuple(int(x) for x in z["V_shape"])).astype(np.float32)
    return dict(
        path=path, V=V,
        genes=np.asarray(z["genes"]).astype(str),
        mask=np.asarray(z["velocity_genes"], dtype=bool),
        cells=np.asarray(z["cells"]).astype(str),
        clusters=np.asarray(z["clusters"]).astype(str),
        x_umap=np.asarray(z["x_umap"], dtype=np.float32),
        velocity_umap=np.asarray(z["velocity_umap"], dtype=np.float32))


def official_meta_row(ds: str, mode: str):
    """Recorded run metadata for (ds, mode), if tables/run_meta.csv has it."""
    path = TAB / "run_meta.csv"
    if not path.exists():
        return None
    meta = pd.read_csv(path)
    row = meta[(meta["dataset"] == ds) & (meta["mode"] == mode)]
    return row.iloc[0].to_dict() if len(row) else None


def run_mode_from_saved(a, ds: str, mode: str, n_jobs: int, saved=None):
    """Attach a saved velocity field and rebuild graph/embedding (no refit).

    Mirrors the graph/embedding steps of ``run_mode`` exactly: the velocity
    layer and velocity-gene mask are restored, ``uns['velocity_params']['mode']``
    is set (VelocityGraph uses it to enable sqrt variance stabilisation for
    stochastic only), then ``scv.tl.velocity_graph`` and
    ``scv.tl.velocity_embedding`` are rerun.
    """
    import scvelo as scv

    saved = load_saved_field(ds, mode) if saved is None else saved
    t0 = time.time()
    cells = np.asarray(a.obs_names).astype(str)
    clusters = np.asarray(a.obs["clusters"].astype(str))
    var = np.asarray(a.var_names).astype(str)
    mask = saved["mask"]
    if not np.array_equal(cells, saved["cells"]):
        raise RuntimeError(f"{ds}/{mode}: cell order differs from saved npz")
    if not np.array_equal(clusters, saved["clusters"]):
        raise RuntimeError(f"{ds}/{mode}: cluster labels differ from saved npz")
    if mask.shape[0] != a.n_vars:
        raise RuntimeError(f"{ds}/{mode}: velocity-gene mask length "
                           f"{mask.shape[0]} != n_vars {a.n_vars}")
    if not np.array_equal(var[mask], saved["genes"]):
        raise RuntimeError(f"{ds}/{mode}: velocity-gene names mismatch")

    col = {g: i for i, g in enumerate(var)}
    cols = np.asarray([col[g] for g in saved["genes"]], dtype=np.int64)
    Vs = saved["V"].tocoo()
    Vfull = sp.csr_matrix((Vs.data, (Vs.row, cols[Vs.col])),
                          shape=(a.n_obs, a.n_vars)).astype(np.float32)
    b = a.copy()
    # scVelo 0.3.4 expects a dense velocity layer in velocity_embedding.
    b.layers["velocity"] = np.asarray(Vfull.toarray(), dtype=np.float32)
    b.var["velocity_genes"] = mask
    b.uns["velocity_params"] = dict(mode=mode)

    scv.tl.velocity_graph(b, vkey="velocity", n_jobs=n_jobs,
                          show_progress_bar=False)
    graph_nnz = int(b.uns["velocity_graph"].nnz)
    scv.tl.velocity_embedding(b, basis="umap", vkey="velocity")

    umap_drift = float(np.abs(np.asarray(b.obsm["X_umap"]) -
                              saved["x_umap"]).max())
    vemb_drift = float(np.abs(np.asarray(b.obsm["velocity_umap"]) -
                              saved["velocity_umap"]).max())
    if umap_drift > 1e-3 or vemb_drift > 1e-3:
        raise RuntimeError(
            f"{ds}/{mode}: rebuild drift umap={umap_drift:.3e} "
            f"velocity_umap={vemb_drift:.3e}")
    old = official_meta_row(ds, mode)
    nnz_ref = int(old["velocity_graph_nnz"]) if old else None
    if nnz_ref is not None and graph_nnz != nnz_ref:
        raise RuntimeError(f"{ds}/{mode}: graph nnz {graph_nnz} != "
                           f"recorded {nnz_ref}")

    meta = dict(
        dataset=ds, mode=mode, n_cells=int(b.n_obs), n_genes=int(b.n_vars),
        n_velocity_genes=int(mask.sum()), n_pcs=N_PCS,
        n_neighbors=N_NEIGHBORS, min_shared=MIN_SHARED,
        n_top_genes=N_TOP_GENES, velocity_graph_nnz=graph_nnz,
        runtime_s=(float(old["runtime_s"]) if old else np.nan),
        rebuild_runtime_s=round(time.time() - t0, 1),
        rebuild_from=saved["path"].name,
        umap_drift=umap_drift, velocity_umap_drift=vemb_drift,
    )
    log(f"[{ds}] {mode}: reused {saved['path'].name}; "
        f"velocity_genes={int(mask.sum())}; graph_nnz={graph_nnz}; "
        f"drift umap={umap_drift:.1e} vemb={vemb_drift:.1e}; "
        f"{time.time()-t0:.0f}s")
    return b, meta


def cbdir_edge_scores(x_umap, v_emb, knn, clusters, truth_edges):
    """CBDir per truth edge (same definition as compute_cbdir.py)."""
    vn = np.linalg.norm(v_emb, axis=1)
    scores = {}
    for u, t in truth_edges:
        sel = np.where(clusters == u)[0]
        vals = []
        for i in sel:
            if vn[i] <= 0:
                continue
            nb = knn[i]
            nb = nb[clusters[nb] == t]
            if len(nb) == 0:
                continue
            delta = x_umap[nb] - x_umap[i]
            dn = np.linalg.norm(delta, axis=1)
            ok = dn > 0
            if not ok.any():
                continue
            cos = (delta[ok] @ v_emb[i]) / (dn[ok] * vn[i])
            vals.append(float(cos.mean()))
        scores[(u, t)] = float(np.mean(vals)) if vals else np.nan
    return scores


def cbdir_score(b, ds: str):
    """Mean CBDir over the dataset's truth edges from a rebuilt AnnData."""
    knn_sp = b.obsp["distances"].tocsr()
    knn = [np.asarray(knn_sp.indices[knn_sp.indptr[i]:knn_sp.indptr[i + 1]],
                      dtype=np.int64) for i in range(b.n_obs)]
    x_umap = np.asarray(b.obsm["X_umap"], dtype=np.float32)
    v_emb = np.asarray(b.obsm["velocity_umap"], dtype=np.float32)
    clusters = b.obs["clusters"].astype(str).values
    edges = load_truth(ds)
    pairs = [(str(r.source), str(r.target))
             for r in edges.itertuples(index=False)]
    scores = cbdir_edge_scores(x_umap, v_emb, knn, clusters, pairs)
    vals = [v for v in scores.values() if np.isfinite(v)]
    return dict(
        CBDir=float(np.mean(vals)) if vals else np.nan,
        n_edges_evaluable=len(vals), n_edges=len(scores))


def paired_auc(s):
    s = np.asarray(s, dtype=float)
    s = s[np.isfinite(s)]
    if len(s) == 0:
        return np.nan
    y = np.r_[np.ones(len(s)), np.zeros(len(s))]
    return float(roc_auc_score(y, np.r_[s, -s]))


def summarize(edges: pd.DataFrame, mode: str, out_path=None):
    edges = edges.copy()
    edges["s"] = np.log((edges["E_ab"] + EPS) / (edges["E_ba"] + EPS))
    rows = []
    for ds, g in edges.groupby("dataset", sort=False):
        vc = g["status"].value_counts()
        rows.append(dict(
            mode=mode, dataset=ds, n_edges=len(g),
            auc=paired_auc(g["s"]),
            correct=int(vc.get("correct", 0)),
            reverse=int(vc.get("reverse", 0)),
            undirected=int(vc.get("undirected", 0)),
            missing=int(vc.get("missing", 0)),
        ))
    per = pd.DataFrame(rows)
    vc = edges["status"].value_counts()
    pooled = dict(
        mode=mode, dataset="POOLED", n_edges=len(edges),
        auc=paired_auc(edges["s"]),
        correct=int(vc.get("correct", 0)),
        reverse=int(vc.get("reverse", 0)),
        undirected=int(vc.get("undirected", 0)),
        missing=int(vc.get("missing", 0)),
    )
    per = pd.concat([per, pd.DataFrame([pooled])], ignore_index=True)
    out_path = (TAB / f"summary_{mode}.csv" if out_path is None
                else Path(out_path))
    per.to_csv(out_path, index=False)
    log(f"[{mode}] pooled AUC={pooled['auc']:.4f}; "
        f"correct/reverse/undirected="
        f"{pooled['correct']}/{pooled['reverse']}/{pooled['undirected']}")
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(RAW))
    ap.add_argument("--modes", nargs="+",
                    default=["deterministic", "stochastic", "dynamical"])
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--from-saved", action="store_true",
                    help="reuse results/<ds>_<mode>.npz velocity fields "
                         "instead of refitting")
    ap.add_argument("--summary-tag", default="",
                    help="write summary_<tag>_<mode>.csv instead of "
                         "overwriting summary_<mode>.csv")
    ap.add_argument("--cbdir", action="store_true",
                    help="also compute CBDir from the rebuilt velocity "
                         "embedding")
    args = ap.parse_args()

    patch_stochastic_numpy2()
    tag = args.summary_tag
    all_edges, all_meta, cb_rows = [], [], []
    for ds in args.datasets:
        a = build_adata(ds)
        for mode in args.modes:
            saved = load_saved_field(ds, mode) if args.from_saved else None
            if saved is not None:
                b, meta = run_mode_from_saved(a, ds, mode, args.n_jobs,
                                              saved=saved)
            else:
                if args.from_saved:
                    log(f"[{ds}] {mode}: saved field missing; refitting")
                b, meta = run_mode(a, ds, mode, args.n_jobs)
            meta["dataset"] = ds
            all_meta.append(meta)
            all_edges.append(evaluate(b, ds, mode))
            if args.cbdir:
                cb_rows.append(dict(dataset=ds, mode=mode,
                                    **cbdir_score(b, ds)))
            del b
        del a
    edges = pd.concat(all_edges, ignore_index=True)
    meta_path = TAB / (f"run_meta_{tag}.csv" if tag else "run_meta.csv")
    pd.DataFrame(all_meta).to_csv(meta_path, index=False)
    if args.cbdir:
        cbdir_path = TAB / (f"cbdir_{tag}.csv" if tag else "cbdir_rebuilt.csv")
        pd.DataFrame(cb_rows).to_csv(cbdir_path, index=False)
    for mode in args.modes:
        out_path = TAB / (f"summary_{tag}_{mode}.csv" if tag
                          else f"summary_{mode}.csv")
        summarize(edges[edges["mode"] == mode], mode, out_path=out_path)
    log("done")


if __name__ == "__main__":
    main()
