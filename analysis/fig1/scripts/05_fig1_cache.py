"""Build the plot-ready Fig. 1 cache.

Panels:
  * a: UMAP coloured by canonical ``cluster8`` (C0-C7);
  * b: marker heatmap for C0-C5;
  * c: pooled ML scatter with the Moran > 0.4 density contour;
  * d: feature UMAPs;
  * e/f: pooled fit versus the C4 ML refit in ``results/work_ml_c4``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def pooled_scatter():
    full, base = C.read_gencode_symbols()

    def sym(gid):
        return full.get(str(gid)) or base.get(str(gid).split(".")[0])

    x = pd.read_excel(C.POOLED_XLSX)
    x = x[(x["Final_ML_kon"] != 0.2) & (x["Final_ML_ksyn"] > 1.01)].copy()
    x["gene"] = x["Gene_ID"].map(sym)
    x = x[x["gene"].notna()]
    x["bfreq_ml"] = (x["Final_ML_kon"] * x["Final_ML_koff"]
                     / (x["Final_ML_kon"] + x["Final_ML_koff"]))
    x["bsize_ml"] = x["Final_ML_ksyn"] / x["Final_ML_koff"]
    x["est_ok"] = C.est_ok(x["Final_ML_kon"], x["Final_ML_koff"],
                           x["Final_ML_ksyn"])
    x["in_scatter"] = (
        x["est_ok"]
        & np.isfinite(x["bfreq_ml"]) & np.isfinite(x["bsize_ml"])
        & (x["bsize_ml"] < 5) & (x["bfreq_ml"] < 5)
    )
    x["x_sqrt"] = np.sqrt(x["bfreq_ml"])
    x["y_sqrt"] = np.sqrt(x["bsize_ml"])
    x = x.drop_duplicates("gene")

    mor = pd.read_csv(C.TABLES / "nasc_moran_i.csv")
    x = x.merge(mor[["gene", "moran_i"]], on="gene", how="left")
    # The old pipeline kept genes present in the master object (gn_df), so
    # every scatter gene had a Moran value.  Apply the same restriction.
    x = x[np.isfinite(x["moran_i"])].copy()
    de = pd.read_csv(C.TABLES / "cluster_de.csv", usecols=["gene", "de"])
    x = x.merge(de, on="gene", how="left")
    x["de"] = x["de"].fillna(False).astype(bool)
    return x


def main():
    C.log("Loading derived object ...")
    a = ad.read_h5ad(C.DERIVED_H5AD)
    a.obs_names = a.obs_names.astype(str)
    obs = a.obs.copy()
    obs["cell"] = a.obs_names
    levels = C.CLUSTERS

    # ---- panel a / cluster counts ----
    um = pd.DataFrame(a.obsm["X_umap"], columns=["UMAP1", "UMAP2"])
    um["cell"] = a.obs_names
    um["cluster8"] = obs["cluster8"].astype(str).values
    um["umap_source"] = C.UMAP_SOURCE
    um["cluster_source"] = C.CLUSTERING_SOURCE
    um[["cell", "UMAP1", "UMAP2", "cluster8",
        "umap_source", "cluster_source"]].to_csv(
        C.WORK / "fig1_umap.csv", index=False)
    counts = (obs["cluster8"].astype(str).value_counts()
              .reindex(levels).fillna(0).astype(int)
              .rename_axis("cluster8").reset_index(name="n"))
    counts["source"] = C.CLUSTERING_SOURCE
    counts.to_csv(C.WORK / "fig1_cluster_counts.csv", index=False)
    C.log("Cluster counts:\n" + counts.to_string(index=False))

    # ---- panel b: heatmap of C0-C5 only ----
    panel = pd.read_csv(C.TABLES / "fig1_marker_panel.csv")
    heat_genes = panel["gene"].tolist()
    if not set(panel["cluster8"]).issubset(set(C.MARKER_CLUSTERS)):
        raise RuntimeError("Marker panel contains excluded clusters C6/C7")
    C.log(f"Heatmap panel: {len(heat_genes)} genes for "
          f"{sorted(panel['cluster8'].unique())}")

    X = a[:, heat_genes].X
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, ddof=1, keepdims=True)
    sd[sd == 0] = 1.0
    Z = np.clip((X - mu) / sd, -2.5, 2.5)

    cl = obs["cluster8"].astype(str).values
    keep = np.isin(cl, C.MARKER_CLUSTERS)
    cells_use = obs["cell"].values[keep]
    cl_use = pd.Categorical(cl[keep], categories=C.MARKER_CLUSTERS,
                            ordered=True)
    order = np.argsort(cl_use.codes, kind="stable")
    cells_use = cells_use[order]
    Zuse = Z[keep][order]
    cl_use = cl_use[order]

    heat_cells = pd.DataFrame({
        "cell": cells_use,
        "cluster8": cl_use.astype(str),
        "idx": np.arange(1, len(cells_use) + 1),
    })
    heat_cells.to_csv(C.WORK / "fig1_heat_cells.csv", index=False)
    n_by = heat_cells["cluster8"].value_counts().reindex(
        C.MARKER_CLUSTERS).fillna(0).astype(int)
    groups = pd.DataFrame({"cluster8": n_by.index, "n": n_by.values})
    groups["start"] = np.cumsum(np.r_[1, groups["n"].values[:-1]])
    groups["end"] = np.cumsum(groups["n"].values)
    groups.to_csv(C.WORK / "fig1_heat_groups.csv", index=False)

    long = pd.DataFrame({
        "idx": np.repeat(np.arange(1, len(cells_use) + 1), len(heat_genes)),
        "gene": np.tile(heat_genes, len(cells_use)),
        "value": Zuse.reshape(-1),          # row-major = cell-major
    })
    long.to_csv(C.WORK / "fig1_heat_long.csv", index=False)
    C.log(f"Heatmap: {len(cells_use)} cells x {len(heat_genes)} genes")

    # ---- panel e: FeaturePlot values (log-normalised X) ----
    F = a[:, C.FEATURE_GENES].X
    F = F.toarray() if sp.issparse(F) else np.asarray(F)
    feat = pd.DataFrame(F, columns=C.FEATURE_GENES)
    feat.insert(0, "cell", a.obs_names)
    feat.to_csv(C.WORK / "fig1_feature.csv", index=False)

    # ---- panels c/d: pooled ML scatter ----
    sc = pooled_scatter()
    sc.to_csv(C.WORK / "fig1_scatter.csv", index=False)
    df = sc[sc["in_scatter"]]
    rho, p = stats.spearmanr(df["bfreq_ml"], df["bsize_ml"])
    C.log(f"Scatter genes={len(df)} | Spearman rho={rho:.4f} p={p:.3e} "
          f"| Moran>0.4={int((df['moran_i'] > 0.4).sum())}")
    for g in ["Mki67", "Zfp420"]:
        row = sc[sc["gene"] == g]
        C.log(f"  {g}: in_scatter={bool(row['in_scatter'].iloc[0])} "
              f"moran={row['moran_i'].iloc[0]:.4f}")

    # ---- panels e/f: canonical C4 vs pooled (C4 ML refit) ----------------
    ml_c4 = C.WORK_ML_C4
    if not (ml_c4 / "ml_comparison.csv").exists():
        raise SystemExit(f"missing C4 ML refit in {ml_c4}")
    am = pd.read_csv(ml_c4 / "ml_comparison.csv")
    am["cluster8"] = C.C4_LABEL
    # Highlight set for panels e/f: Mki67 + Zfp420.  Snapc3 is not
    # estimable in the C4 refit and is replaced by the low-Moran TF Zfp420.
    am["hl"] = am["hl"].astype(bool) | (am["gene"] == "Zfp420")
    am.to_csv(C.WORK / "fig1_comparison.csv", index=False)
    summ = pd.read_csv(ml_c4 / "ml_comparison_summary.csv")
    summ["cluster8"] = C.C4_LABEL
    summ.to_csv(C.WORK / "ml_comparison_summary.csv", index=False)
    mlstats = pd.read_csv(ml_c4 / "ml_run_stats.csv")
    mlstats.to_csv(C.WORK / "ml_run_stats.csv", index=False)

    C.log(f"Panels e/f: C4 refit comparison genes={len(am)}")

    # ---- key numbers ----
    mor = pd.read_csv(C.TABLES / "nasc_moran_i.csv").set_index("gene")
    de = pd.read_csv(C.TABLES / "cluster_de.csv")
    cl = obs["cluster8"].astype(str)
    rows = [
        {"metric": "spearman_rho", "value": rho},
        {"metric": "spearman_p", "value": p},
        {"metric": "spearman_n", "value": len(df)},
        {"metric": "scatter_moran_gt_0.4", "value": int((df["moran_i"] > 0.4).sum())},
        {"metric": "moran_Mki67", "value": float(mor.loc["Mki67", "moran_i"])},
        {"metric": "moran_Zfp420", "value": float(mor.loc["Zfp420", "moran_i"])},
        {"metric": "moran_Top2a", "value": float(mor.loc["Top2a", "moran_i"])},
        {"metric": "graph_nnz", "value": int(a.obsp["connectivities"].nnz)},
        {"metric": "c4_cluster_n", "value": n_c4},
        {"metric": "c4_de_genes", "value": int(de["de"].sum())},
        {"metric": "comparison_genes", "value": len(am)},
    ]
    for _, r in mlstats.iterrows():
        if r["metric"] == "comparison_genes":   # already recorded above
            continue
        name = r["metric"]
        if name == "comparison_c3_enriched":
            name = "comparison_c4_enriched"
        rows.append({"metric": name, "value": r["value"]})
    for _, r in summ.iterrows():
        tag = "freq" if r["comparison"] == "burst frequency" else "size"
        rows += [
            {"metric": f"{tag}_n", "value": int(r["n"])},
            {"metric": f"{tag}_median_ratio",
             "value": float(r["median_ratio_cluster_over_pooled"])},
            {"metric": f"{tag}_wilcoxon_p", "value": float(r["wilcoxon_one_sided_greater_p"])},
            {"metric": f"{tag}_frac_above_diag", "value": float(r["fraction_above_diagonal"])},
            {"metric": f"{tag}_spearman_rho", "value": float(r["spearman_rho"])},
        ]
    kn = pd.DataFrame(rows)
    kn.to_csv(C.TABLES / "fig1_key_numbers.csv", index=False)
    kn.to_csv(C.WORK / "fig1_key_numbers.csv", index=False)
    C.log("Key numbers:\n" + kn.to_string(index=False))



if __name__ == "__main__":
    main()
