#!/usr/bin/env python3
"""Export the E14 mESC heterogeneity panels used in Supplementary Fig. S1.

This script only reads the canonical E14 object and writes frozen CSV tables.
The figure itself is assembled by ``paper/scripts/build_si_figures.py``.

Input:
    analysis/denoising_preprocess/results/processed/e14.h5ad

Outputs:
    analysis/fig2/results/tables/fig2_e14_heterogeneity_umap.csv
    analysis/fig2/results/tables/fig2_e14_heterogeneity_heatmap.csv
    analysis/fig2/results/tables/fig2_e14_cluster_markers.csv
    analysis/fig2/results/tables/fig2_e14_cluster_summary.csv

The cluster labels are display-only.  They are not used by the NB2D fit, and
the canonical object already contains the expression UMAP and the Leiden
labels produced by the shared preprocessing pipeline.
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "analysis/denoising_preprocess/results/processed/e14.h5ad"
OUT = ROOT / "analysis/fig2/results/tables"
OUT.mkdir(parents=True, exist_ok=True)

# One representative marker block per canonical cluster.  The first two genes
# of each block are top Wilcoxon markers; the remaining genes are known E14
# state markers that make the cluster identities easier to read.
MARKER_PANEL = {
    "0": ["Dppa3", "Rhox6", "Rhox9", "Gjb3"],
    "1": ["Car2", "Epcam", "Pou3f1", "Dnmt3b"],
    "2": ["Hspb1", "Hspd1", "Hspe1", "Hsd17b14"],
    "3": ["Cbx1", "Prrc1", "Map1b", "Ina"],
    "4": ["Tbx3", "Calcoco2", "Gabarapl2", "Uqcr10"],
}


def main() -> None:
    adata = ad.read_h5ad(DATA)
    if adata.n_obs != 1526:
        raise ValueError(f"expected 1,526 E14 cells, found {adata.n_obs}")
    if "cluster" not in adata.obs:
        raise KeyError("canonical E14 object has no 'cluster' column")

    clusters = [str(x) for x in adata.obs["cluster"].astype(str)]
    cluster_order = sorted(set(clusters), key=int)
    if cluster_order != list(MARKER_PANEL):
        raise ValueError(
            f"unexpected E14 clusters {cluster_order}; update MARKER_PANEL"
        )

    # The canonical X layer is already median-normalised and log1p-transformed.
    # Keep it as the expression readout used for the display heatmap.
    x = adata.X
    if hasattr(x, "toarray"):
        x = x.toarray()
    x = np.asarray(x, dtype=np.float32)

    genes = [g for block in MARKER_PANEL.values() for g in block]
    missing = [g for g in genes if g not in adata.var_names]
    if missing:
        raise KeyError(f"marker genes absent from the E14 object: {missing}")
    gene_idx = [adata.var_names.get_loc(g) for g in genes]
    marker_expr = x[:, gene_idx]
    marker_mean = marker_expr.mean(axis=0)
    marker_sd = marker_expr.std(axis=0)
    marker_sd[marker_sd == 0] = 1.0
    marker_z = (marker_expr - marker_mean) / marker_sd
    marker_z = np.clip(marker_z, -2.0, 2.0)

    # Cell order: cluster block, then UMAP x coordinate within the block.
    umap = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
    cells = np.asarray(adata.obs_names.astype(str))
    cell_table = pd.DataFrame({
        "cell": cells,
        "umap_1": umap[:, 0],
        "umap_2": umap[:, 1],
        "cluster": clusters,
    })
    cell_table["cluster_order"] = cell_table["cluster"].astype(int)
    cell_table = cell_table.sort_values(
        ["cluster_order", "umap_1", "cell"], kind="mergesort"
    ).reset_index(drop=True)
    cell_table["cell_order"] = np.arange(len(cell_table), dtype=int)
    cell_table.to_csv(OUT / "fig2_e14_heterogeneity_umap.csv", index=False)

    gene_order = {g: i for i, g in enumerate(genes)}
    cell_order = dict(zip(cell_table["cell"], cell_table["cell_order"]))
    long_rows = []
    for j, gene in enumerate(genes):
        cluster = next(
            c for c, block in MARKER_PANEL.items() if gene in block
        )
        for i, cell in enumerate(cells):
            long_rows.append({
                "cell": cell,
                "cell_order": cell_order[cell],
                "cluster": clusters[i],
                "gene": gene,
                "gene_order": gene_order[gene],
                "z": float(marker_z[i, j]),
            })
    heatmap = pd.DataFrame(long_rows)
    heatmap.to_csv(
        OUT / "fig2_e14_heterogeneity_heatmap.csv", index=False
    )

    # Top Wilcoxon markers provide an auditable record of the marker panel.
    work = adata.copy()
    work.X = work.layers["counts"].copy()
    sc.pp.normalize_total(work, target_sum=1e4)
    sc.pp.log1p(work)
    work.obs["cluster"] = pd.Categorical(
        work.obs["cluster"].astype(str),
        categories=cluster_order,
        ordered=True,
    )
    sc.tl.rank_genes_groups(
        work, "cluster", method="wilcoxon", n_genes=20, pts=True
    )
    marker_rows = []
    for cluster in cluster_order:
        names = work.uns["rank_genes_groups"]["names"][cluster]
        lfc = work.uns["rank_genes_groups"]["logfoldchanges"][cluster]
        pval = work.uns["rank_genes_groups"]["pvals"][cluster]
        padj = work.uns["rank_genes_groups"]["pvals_adj"][cluster]
        pct = work.uns["rank_genes_groups"]["pts"][cluster]
        pct_ref = work.uns["rank_genes_groups"]["pts_rest"][cluster]
        for rank, gene in enumerate(names, start=1):
            marker_rows.append({
                "cluster": cluster,
                "rank": rank,
                "gene": str(gene),
                "logfoldchange": float(lfc[rank - 1]),
                "pval": float(pval[rank - 1]),
                "pval_adj": float(padj[rank - 1]),
                "pct_cluster": float(pct[gene]),
                "pct_rest": float(pct_ref[gene]),
            })
    pd.DataFrame(marker_rows).to_csv(
        OUT / "fig2_e14_cluster_markers.csv", index=False
    )

    summary = (
        cell_table.groupby("cluster", sort=False)
        .agg(n_cells=("cell", "size"))
        .reset_index()
    )
    qc = (
        adata.obs.assign(cluster=adata.obs["cluster"].astype(str))
        .groupby("cluster", sort=False)
        .agg(
            median_library_size=("library_size", "median"),
            median_n_genes=("n_genes", "median"),
            median_mt_pct=("mt_pct", "median"),
        )
        .reset_index()
    )
    summary = summary.merge(qc, on="cluster", how="left")
    summary.to_csv(
        OUT / "fig2_e14_cluster_summary.csv", index=False
    )

    print(f"[e14] cells: {adata.n_obs}; clusters: {cluster_order}")
    print(summary.to_string(index=False))
    print(f"[e14] marker genes: {len(genes)}")
    print(f"[e14] wrote tables under {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
