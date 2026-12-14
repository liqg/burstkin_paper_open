#!/usr/bin/env python3
"""Per-cluster marker analysis for the NASC-seq2 fibroblast object.

Reads the frozen ``results/nasc_velo.h5ad`` dense expression layer (CP10K
log1p), computes Wilcoxon markers for every ``cluster8`` group and mean /
detection of a curated fibroblast-lineage marker panel.  The output supports
biological naming of C0-C7; it does not retrain or modify the velocity field.

Outputs
-------
results/tables/cluster8_top_markers_all.csv
results/tables/cluster8_marker_panel_mean.csv
results/tables/cluster8_summary.csv
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

PROJECT = Path(__file__).resolve().parents[1]
OBJECT = PROJECT / "results" / "nasc_velo.h5ad"
OUT = PROJECT / "results" / "tables"

PANEL = {
    "fibro_progenitor": [
        "Pi16", "Dpp4", "Cd34", "Ly6a", "Pdgfra", "Pdgfrb", "Col15a1",
        "Dcn", "Lum", "Sfrp2", "Pi15", "Postn", "Col1a1", "Col1a2",
        "Col3a1", "Fn1", "Loxl1", "Loxl2", "Cd248", "Slit2", "Akap12",
        "Twist2",
    ],
    "adipogenic_FAP": [
        "Pparg", "Aldh1a3", "Fabp4", "Plin1", "Adipoq", "Cebpa", "Cebpb",
        "Lpl", "Gpd1", "Tbx15", "Dlk1",
    ],
    "myofibroblast_SMC": [
        "Acta2", "Tagln", "Myh11", "Cnn1", "Myl9", "Actg2", "Tpm1",
        "Tpm2", "Mylk", "Fhl1", "Nexn", "Des", "Smtn", "Myocd", "Srf",
        "Tgfb2", "Inhba",
    ],
    "tenocyte": [
        "Scx", "Mkx", "Tnmd", "Prg4", "Spp1", "Anxa8", "Htra1", "Edil3",
        "Gja1", "Fmod", "Thbs4", "Col12a1", "Col14a1", "Egr1",
    ],
    "inflammatory_secretory": [
        "Saa3", "Ccl2", "Cxcl1", "Ccl7", "Cxcl5", "Ccl8", "Il6", "Cxcl2",
        "Ccn2", "Timp3", "Thbs1", "F3", "Ankrd1", "Nfkbia", "Nfkb1",
    ],
    "pericyte_mural": [
        "Dkk3", "Csrp2", "Podnl1", "Itga11", "Adgrf5", "Glipr1", "Rgs5",
        "Pdgfrb", "Kcnj8", "Abcc9", "Notch3", "Cspg4", "Des", "Acta2",
    ],
    "cycling": [
        "Mki67", "Top2a", "Pclaf", "Cdk1", "Birc5", "Ccna2", "Ccnb1",
        "Tk1", "Ube2c",
    ],
    "immune": [
        "Ptprc", "Cd68", "Adgre1", "Csf1r", "Lyz2", "H2-Ab1", "Cd3e",
        "Nkg7",
    ],
    "endothelial": ["Pecam1", "Cdh5", "Emcn", "Esam", "Kdr"],
}


def main():
    adata = ad.read_h5ad(OBJECT, backed="r")
    X = np.asarray(adata.layers["dense_expr"][:], dtype=np.float32)
    obs = adata.obs[["cluster8", "library_size", "expr_gene_pcnt"]].copy()
    obs["cluster8"] = obs["cluster8"].astype(str)
    work = ad.AnnData(
        X=X,
        obs=obs,
        var=pd.DataFrame(index=pd.Index(adata.var_names, name="gene")),
    )
    work.obs["cluster8"] = pd.Categorical(work.obs["cluster8"],
                                          categories=[f"C{i}" for i in range(8)])

    print("Clusters:", work.obs["cluster8"].value_counts().to_dict())

    # ---- Wilcoxon markers ------------------------------------------------
    sc.tl.rank_genes_groups(
        work, "cluster8", method="wilcoxon", n_genes=50, pts=True)
    rows = []
    for group in work.obs["cluster8"].cat.categories:
        res = sc.get.rank_genes_groups_df(work, group=group)
        res["cluster8"] = group
        rows.append(res.head(30))
    top = pd.concat(rows, ignore_index=True)
    top = top.rename(columns={
        "names": "gene",
        "logfoldchanges": "lfc",
        "pvals_adj": "padj",
        "scores": "wilcoxon_score",
        "pct_nz_group": "pct_group",
        "pct_nz_reference": "pct_rest",
    })
    OUT.mkdir(parents=True, exist_ok=True)
    top.to_csv(OUT / "cluster8_top_markers_all.csv", index=False)

    # ---- Curated marker panel -------------------------------------------
    panel_rows = []
    for group, genes in PANEL.items():
        present = [g for g in genes if g in work.var_names]
        missing = sorted(set(genes) - set(present))
        if missing:
            print(f"{group}: missing {missing}")
        if not present:
            continue
        sub = work[:, present].X
        for ci, cluster in enumerate(work.obs["cluster8"].cat.categories):
            mask = (work.obs["cluster8"] == cluster).to_numpy()
            vals = sub[mask]
            for j, gene in enumerate(present):
                panel_rows.append({
                    "group": group,
                    "gene": gene,
                    "cluster8": cluster,
                    "mean_log_expr": float(vals[:, j].mean()),
                    "pct_detected": float((vals[:, j] > 0).mean()),
                })
    panel = pd.DataFrame(panel_rows)
    panel.to_csv(OUT / "cluster8_marker_panel_mean.csv", index=False)

    # ---- Cluster summary -------------------------------------------------
    summary = (
        work.obs.groupby("cluster8", observed=True)
        .agg(
            n_cells=("library_size", "size"),
            median_library_size=("library_size", "median"),
            median_genes_detected=("expr_gene_pcnt", "median"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "cluster8_summary.csv", index=False)

    # ---- Console summary -------------------------------------------------
    for cluster in work.obs["cluster8"].cat.categories:
        print(f"\n=== {cluster} ===")
        sub = top[top.cluster8 == cluster].head(15)
        print(sub[["gene", "lfc", "padj", "pct_group", "pct_rest"]]
              .to_string(index=False))
        print("marker panel (mean log expr):")
        p = panel[panel.cluster8 == cluster]
        for group in PANEL:
            q = p[p.group == group].sort_values("mean_log_expr",
                                                ascending=False).head(4)
            if len(q):
                print(f"  {group:22s} " + ", ".join(
                    f"{r.gene}={r.mean_log_expr:.2f}" for r in q.itertuples()))

    print("\nwrote:")
    for name in ("cluster8_top_markers_all.csv",
                 "cluster8_marker_panel_mean.csv",
                 "cluster8_summary.csv"):
        print(f"  {OUT / name}")


if __name__ == "__main__":
    main()
