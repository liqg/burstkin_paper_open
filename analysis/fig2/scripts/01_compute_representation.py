"""Compute the numbers behind Fig. 2 panels b-e.

This is the Fig. 2 representation chain (Fig. 2 f-h live in ``denoising/``).
It reads the single canonical NASC-seq2 object
``fig3/nasc/results/nasc_velo.h5ad`` (counts, NB2D r,b, cluster8, graph, UMAP).

Canonical inputs (2026-11-17)
  * clusters: Fig. 3 exact30 graph -> Leiden res=0.55 -> majority map ->
    renumber by size (``cluster8``);
  * canonical UMAP: Fig. 3 ``obsm['X_umap']`` (stored as
    ``umap_expr_1/2`` for provenance; Fig. 2 b does not plot an expression
    UMAP panel);
  * canonical graph: Fig. 3 exact-30 ``uns['neighbor_indices'][:, :30]``
    used for the retention QA row.

The three Fig. 2 b UMAPs are **method-specific**: ``r`` and ``b`` are
z-scored log10 NB2D parameters, and ``resampled`` is a log1p NB2D draw.  Each
is embedded independently (PCA50 -> kNN30 -> UMAP seed 42), so their
coordinates are not the canonical expression embedding and are kept as
method-specific embeddings.  Only their colours/legend/purity use the new
``cluster8``.

Outputs (results/tables/)
  cluster_sizes.csv
  fig2_gene_moments.csv
  fig2_marker_distributions.csv
  fig2_percell_umaps.csv
  fig2_umap_purity.csv
  fig2_knn_retention.csv
  fig2_representation_provenance.json
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

PROJECT = Path(__file__).resolve().parents[1]          # analysis/fig2
ANALYSIS = PROJECT.parent
PAPER = ANALYSIS.parent
RAW_ROOT = PAPER.parent

CANONICAL_H5AD = ANALYSIS / "fig3/nasc/results/nasc_velo.h5ad"
CLUSTER_H5AD = ANALYSIS / "fig3/nasc/results/nasc_velo.h5ad"

TABLES = PROJECT / "results/tables"
LOGS = PROJECT / "logs"
for _p in (TABLES, LOGS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42
N_PCS = 50
N_KNN = 30
N_KNN_PURITY = 15
CHUNK = 400
MARKER_GENES = ["Mki67", "Six2", "Sfrp1"]
SHUFFLE_FRACS = [0.25, 0.5, 0.75, 1.0]
CLUSTERS = [f"C{i}" for i in range(8)]
CLUSTER_SOURCE = (
    "Fig3 exact30 graph; Leiden res=0.55; majority-mapped; renumbered by size")
UMAP_SOURCE = "Fig3 canonical build_graph UMAP"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGS / "01_compute_representation.log", "a") as fh:
        fh.write(line + "\n")


def write_table(df: pd.DataFrame, name: str) -> Path:
    path = TABLES / name
    tmp = Path("/tmp") / f"{name}.{os.getpid()}"
    df.to_csv(tmp, index=False)
    shutil.move(str(tmp), str(path))
    return path


def zscore_genes(M):
    M = np.asarray(M, dtype=np.float32)
    mu = M.mean(0)
    sd = M.std(0)
    sd[sd == 0] = 1.0
    return (M - mu) / sd


def pca_embed(M, n_pcs=N_PCS):
    return PCA(n_components=n_pcs, random_state=SEED).fit_transform(M)


def knn_indices(P, k=N_KNN, n_jobs=32):
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="brute",
                          metric="euclidean", n_jobs=n_jobs).fit(P)
    _, idx = nn.kneighbors(P)
    return idx[:, 1:]                     # drop self


def retention(nn_idx, ref_idx):
    n = nn_idx.shape[0]
    k = min(nn_idx.shape[1], ref_idx.shape[1])
    per_cell = np.fromiter(
        (len(np.intersect1d(nn_idx[i, :k], ref_idx[i, :k])) / k
         for i in range(n)), dtype=np.float64, count=n)
    se = per_cell.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return float(per_cell.mean()), float(se), per_cell


def shuffle_genes(M, frac, rng):
    out = np.array(M, copy=True)
    n_genes = out.shape[1]
    n_shuf = int(round(frac * n_genes))
    genes = rng.choice(n_genes, size=n_shuf, replace=False)
    eff = []
    for g in genes:
        out[:, g] = rng.permutation(out[:, g])
        _, cnt = np.unique(out[:, g], return_counts=True)
        eff.append(1.0 - float(np.sum((cnt / out.shape[0]) ** 2)))
    eff_entry = float(frac * np.mean(eff)) if len(eff) else 0.0
    return out, eff_entry


def umap_embedding(M):
    """z-score -> PCA50 -> kNN30 -> UMAP(seed 42) for a method space."""
    P = pca_embed(zscore_genes(M))
    tmp = ad.AnnData(obs=pd.DataFrame(index=np.arange(P.shape[0]).astype(str)))
    tmp.obsm["X_pca"] = P
    sc.pp.neighbors(tmp, n_neighbors=N_KNN, use_rep="X_pca",
                    random_state=SEED)
    sc.tl.umap(tmp, random_state=SEED)
    U = np.asarray(tmp.obsm["X_umap"], dtype=np.float32)
    del tmp
    gc.collect()
    return U


def cluster_purity(U, labels, k=N_KNN_PURITY):
    codes = pd.Categorical(labels, categories=CLUSTERS).codes
    nn = knn_indices(U, k=k)
    same = (codes[nn] == codes[:, None])
    return same.mean(1).astype(np.float32)


def load_cluster_labels(cells):
    src = ad.read_h5ad(CLUSTER_H5AD, backed="r")
    lab = src.obs["cluster8"].astype(str).copy()
    lab.index = lab.index.astype(str)
    source = str(src.obs["cluster8_source"].iloc[0])
    umap = np.asarray(src.obsm["X_umap"])
    umap_cells = src.obs_names.astype(str)
    src.file.close()
    missing = cells.difference(lab.index)
    if len(missing):
        raise ValueError(f"{len(missing)} canonical cells lack cluster8")
    lab = lab.reindex(cells)
    if not np.array_equal(umap_cells, cells.values):
        raise ValueError("Fig3 UMAP cells are not in canonical order")
    return lab, source, umap


def main():
    t0 = time.time()
    (LOGS / "01_compute_representation.log").unlink(missing_ok=True)
    log("Loading canonical NASC object ...")
    a = ad.read_h5ad(CANONICAL_H5AD)
    n, p = a.shape
    cells = a.obs_names.astype(str)
    counts = a.layers["counts"]
    counts = sp.csr_matrix(counts) if not sp.issparse(counts) else counts.tocsr()
    r = np.asarray(a.layers["r"], dtype=np.float32)
    b = np.asarray(a.layers["b"], dtype=np.float32)
    lib = a.obs["library_size"].to_numpy(np.float64)
    target = float(a.uns["burstkin_target_sum"])
    scale = target / lib

    lab, cluster_source, umap_expr = load_cluster_labels(cells)
    cluster8 = pd.Categorical(lab.values, categories=CLUSTERS, ordered=True)
    sizes = (pd.Series(cluster8).value_counts().reindex(CLUSTERS)
             .fillna(0).astype(int).rename_axis("cluster8")
             .reset_index(name="n"))
    sizes["source"] = CLUSTER_SOURCE
    write_table(sizes, "cluster_sizes.csv")
    log(f"{n} cells x {p} genes | target_sum={target:.0f}")
    log("Cluster sizes:\n" + sizes.to_string(index=False))
    log(f"cluster8_source: {cluster_source}")

    hvg_idx = np.where(a.var["highly_variable"].values)[0]
    n_hvg = len(hvg_idx)
    gene2hvg = -np.ones(p, dtype=int)
    gene2hvg[hvg_idx] = np.arange(n_hvg)
    marker_pos = {g: i for i, g in enumerate(MARKER_GENES)}
    marker_idx = [a.var_names.get_loc(g) for g in MARKER_GENES]
    log(f"HVG: {n_hvg}")

    # ---- observed per-gene moments ---------------------------------------
    log("Observed per-gene moments ...")
    obs_sum = np.asarray(counts.T @ scale, dtype=np.float64).ravel()
    counts2 = counts.copy()
    counts2.data = counts2.data ** 2
    obs_sumsq = np.asarray(counts2.T @ (scale ** 2), dtype=np.float64).ravel()
    obs_mean = obs_sum / n
    obs_var = np.maximum(obs_sumsq / n - obs_mean ** 2, 0.0)
    del counts2
    gc.collect()

    # ---- NB2D resampling + fitted moments ---------------------------------
    log("NB2D resampling: mu = r*b*L/T, var = mu + mu^2/r ...")
    rng = np.random.default_rng(SEED)
    res_sum = np.zeros(p, np.float64)
    res_sumsq = np.zeros(p, np.float64)
    fit_mean_sum = np.zeros(p, np.float64)
    fit_mu2_sum = np.zeros(p, np.float64)
    fit_var_sum = np.zeros(p, np.float64)
    res_hvg = np.zeros((n, n_hvg), np.float32)
    res_marker = np.full((n, len(MARKER_GENES)), np.nan, np.float32)
    scale32 = scale[:, None].astype(np.float32)

    for start in range(0, p, CHUNK):
        end = min(start + CHUNK, p)
        sl = slice(start, end)
        rr = r[:, sl]
        bb = b[:, sl]
        mu = rr * bb * (lib[:, None] / target)
        fit_mean_sum[sl] = mu.sum(0, dtype=np.float64)
        fit_mu2_sum[sl] = np.square(mu, dtype=np.float64).sum(0)
        fit_var_sum[sl] = (
            mu.astype(np.float64)
            + np.square(mu, dtype=np.float64) / rr
        ).sum(0)
        prob = rr / (rr + mu)
        draw = rng.negative_binomial(rr, prob).astype(np.float32)
        yt = draw * scale32
        yt_log = np.log1p(yt)
        res_sum[sl] = yt.sum(0, dtype=np.float64)
        res_sumsq[sl] = np.square(yt, dtype=np.float64).sum(0)
        cols = gene2hvg[sl]
        hm = cols >= 0
        if hm.any():
            res_hvg[:, cols[hm]] = yt_log[:, hm]
        for g, gi in zip(MARKER_GENES, marker_idx):
            if start <= gi < end:
                res_marker[:, marker_pos[g]] = yt_log[:, gi - start]
        if start % (CHUNK * 10) == 0:
            log(f"  {start}/{p} genes ({time.time() - t0:.0f}s)")

    fit_mean = fit_mean_sum / n
    fit_var = np.maximum(fit_var_sum / n + fit_mu2_sum / n
                         - fit_mean ** 2, 0.0)
    res_mean = res_sum / n
    res_var = np.maximum(res_sumsq / n - res_mean ** 2, 0.0)

    moments = pd.DataFrame({
        "gene": a.var_names.astype(str),
        "highly_variable": a.var["highly_variable"].values,
        "obs_mean": obs_mean,
        "obs_var": obs_var,
        "fit_mean": fit_mean,
        "fit_var": fit_var,
        "res_mean": res_mean,
        "res_var": res_var,
        "r_mean": r.mean(0, dtype=np.float64),
        "b_mean": b.mean(0, dtype=np.float64),
        "r_median": np.median(r, axis=0),
        "b_median": np.median(b, axis=0),
    })
    moments["source"] = (
        "canonical fig3 nasc_velo.h5ad; NB2D r,b; "
        f"resampling seed {SEED}")
    write_table(moments, "fig2_gene_moments.csv")
    log(f"  gene moments -> {len(moments)} genes")

    # ---- marker distribution table ---------------------------------------
    log("Marker distributions ...")
    Xm = a[:, MARKER_GENES].X
    Xm = Xm.toarray() if sp.issparse(Xm) else np.asarray(Xm)
    keep_marker = np.isin(np.asarray(cluster8, dtype=str),
                          ["C0", "C1", "C2", "C3", "C4", "C5"])
    rows = []
    for j, g in enumerate(MARKER_GENES):
        gi = marker_idx[j]
        for i in np.where(keep_marker)[0]:
            rows.append((cells[i], cluster8[i], g,
                         float(Xm[i, j]), float(r[i, gi]), float(b[i, gi]),
                         float(res_marker[i, j])))
    markers = pd.DataFrame(rows, columns=[
        "cell", "cluster8", "gene", "observed_log", "r", "b",
        "resampled_log"])
    markers["cluster_source"] = CLUSTER_SOURCE
    write_table(markers, "fig2_marker_distributions.csv")
    log(f"  marker rows -> {len(markers)}")
    del Xm, markers
    gc.collect()

    # ---- three method-specific feature UMAPs ------------------------------
    log("Independent method-specific feature UMAPs ...")
    Xh = a[:, hvg_idx].X
    Xh = Xh.toarray() if sp.issparse(Xh) else np.asarray(Xh)
    Xh = np.asarray(Xh, dtype=np.float32)

    feature_mats = {
        "r": np.log10(np.clip(r[:, hvg_idx], 1e-4, None)),
        "b": np.log10(np.clip(b[:, hvg_idx], 1e-4, None)),
        "resampled": res_hvg,
    }
    umaps = {}
    purities = {}
    for name, M in feature_mats.items():
        log(f"  UMAP {name} ...")
        U = umap_embedding(M)
        umaps[name] = U
        purities[name] = cluster_purity(U, cluster8)
        log(f"    purity = {purities[name].mean():.4f}")

    percell = pd.DataFrame({
        "cell": cells,
        "cluster8": cluster8,
        "umap_expr_1": umap_expr[:, 0],
        "umap_expr_2": umap_expr[:, 1],
        "umap_r_1": umaps["r"][:, 0],
        "umap_r_2": umaps["r"][:, 1],
        "umap_b_1": umaps["b"][:, 0],
        "umap_b_2": umaps["b"][:, 1],
        "umap_res_1": umaps["resampled"][:, 0],
        "umap_res_2": umaps["resampled"][:, 1],
        "purity_r": purities["r"],
        "purity_b": purities["b"],
        "purity_res": purities["resampled"],
    })
    percell["cluster_source"] = CLUSTER_SOURCE
    percell["umap_expr_source"] = UMAP_SOURCE
    percell["umap_method_source"] = (
        "method-specific PCA50->kNN30->UMAP (seed 42)")
    write_table(percell, "fig2_percell_umaps.csv")

    purity_tab = pd.DataFrame([
        {"feature": k, "mean_knn_purity": float(v.mean()),
         "median_knn_purity": float(np.median(v)),
         "k": N_KNN_PURITY, "n_cells": n,
         "umap_kind": "method-specific feature embedding",
         "cluster_source": CLUSTER_SOURCE}
        for k, v in purities.items()
    ])
    write_table(purity_tab, "fig2_umap_purity.csv")
    log(purity_tab.to_string(index=False))

    # ---- kNN@30 retention -------------------------------------------------
    log("kNN@30 retention and gene-scrambling baseline ...")
    P_obs = pca_embed(zscore_genes(Xh))
    ref_knn = knn_indices(P_obs, N_KNN)

    ret_rows = [{
        "feature": "observed", "kind": "reference",
        "shuffle_frac": 0.0, "effective_entry_frac": 0.0,
        "retention_mean": 1.0, "retention_se": 0.0,
        "effective_f": 0.0, "n_cells": n, "k": N_KNN,
        "random_expectation": N_KNN / (n - 1),
        "reference_source": "Fig2 observed expression graph (HVG2000)",
    }]

    real_ret = {}
    real_knn = {}
    for name, M in feature_mats.items():
        log(f"  retention {name} ...")
        nn = knn_indices(pca_embed(zscore_genes(M)), N_KNN)
        real_knn[name] = nn
        ret, se, _ = retention(nn, ref_knn)
        real_ret[name] = ret
        ret_rows.append({
            "feature": name, "kind": "real",
            "shuffle_frac": 0.0, "effective_entry_frac": 0.0,
            "retention_mean": ret, "retention_se": se,
            "effective_f": np.nan, "n_cells": n, "k": N_KNN,
            "random_expectation": N_KNN / (n - 1),
            "reference_source": "Fig2 observed expression graph (HVG2000)",
        })
        log(f"    retention = {ret:.4f}")

    base = [{
        "feature": "baseline", "kind": "gene-shuffled",
        "shuffle_frac": 0.0, "effective_entry_frac": 0.0,
        "retention_mean": 1.0, "retention_se": 0.0,
        "effective_f": 0.0, "n_cells": n, "k": N_KNN,
        "random_expectation": N_KNN / (n - 1),
        "reference_source": "Fig2 observed expression graph (HVG2000)",
    }]
    for frac in SHUFFLE_FRACS:
        srng = np.random.default_rng(SEED + int(frac * 1000))
        Ms, eff = shuffle_genes(Xh, frac, srng)
        nn = knn_indices(pca_embed(zscore_genes(Ms)), N_KNN)
        ret, se, _ = retention(nn, ref_knn)
        base.append({
            "feature": "baseline", "kind": "gene-shuffled",
            "shuffle_frac": frac, "effective_entry_frac": eff,
            "retention_mean": ret, "retention_se": se,
            "effective_f": frac, "n_cells": n, "k": N_KNN,
            "random_expectation": N_KNN / (n - 1),
            "reference_source": "Fig2 observed expression graph (HVG2000)",
        })
        log(f"    baseline f={frac:.2f} eff={eff:.3f} "
            f"retention={ret:.4f}")

    bdf = pd.DataFrame(base).sort_values("retention_mean")
    eff_f = {name: float(np.interp(value, bdf["retention_mean"].values,
                                   bdf["shuffle_frac"].values))
             for name, value in real_ret.items()}
    for row in ret_rows:
        if row["kind"] == "real":
            row["effective_f"] = eff_f[row["feature"]]

    knn = pd.DataFrame(ret_rows + base)
    write_table(knn, "fig2_knn_retention.csv")
    log(knn.to_string(index=False))

    prov = {
        "canonical_h5ad": str(CANONICAL_H5AD),
        "cluster_h5ad": str(CLUSTER_H5AD),
        "cluster8_source": cluster_source,
        "cluster_source": CLUSTER_SOURCE,
        "cluster_sizes": {k: int(v) for k, v in
                          sizes.set_index("cluster8")["n"].items()},
        "canonical_umap": UMAP_SOURCE,
        "canonical_graph": "Fig3 exact30 (nnz 398966)",
        "canonical_knn": "uns['neighbor_indices'][:, :30]",
        "method_umaps": {
            "r": "log10(clip(r,1e-4)) per-gene z-score",
            "b": "log10(clip(b,1e-4)) per-gene z-score",
            "resampled": "NB2D draw log1p(target/lib)",
            "embedding": "PCA50 -> kNN30 -> UMAP seed 42",
        },
        "seed": SEED,
        "n_cells": n,
        "n_genes": p,
        "hvg": n_hvg,
    }
    (TABLES / "fig2_representation_provenance.json").write_text(
        json.dumps(prov, indent=2) + "\n")
    log(f"Done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
