"""Select the Fig. 1b marker panel for clusters C0-C5.

C6 and C7 are excluded: they are not shown in the heatmap and no markers are
selected for them.  The panel is a fixed 15-gene marker set for the six
fibroblast clusters:

    C0 Fib-prog, C1 MyoFib, C2 Ten, C3 Sec-Fib, C4 Cyc, C5 Cyc-Ten

The markers distinguish the six fibroblast programmes; the cycling clusters
use canonical proliferation genes.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

LFC_MIN = 0.5
PADJ_MAX = 0.05

# Fixed 15-gene panel (canonical cluster, gene, source, reference cluster).
# Markers follow the 2026-11-20 cluster annotation; reference genes that
# mislabelled the clusters are replaced.  Canonical clusters are the Fig. 3
# renumbered labels.
PANEL = [
    ("C0", "Cd248", "data_driven", "C2"),
    ("C0", "Postn", "data_driven", "C2"),
    ("C1", "Acta2", "data_driven", "C1"),
    ("C1", "Tagln", "data_driven", "C1"),
    ("C1", "Cnn1", "data_driven", "C1"),
    ("C2", "Scx", "data_driven", "C4"),
    ("C2", "Mkx", "data_driven", "C4"),
    ("C2", "Prg4", "data_driven", "C4"),
    ("C3", "Efemp2", "data_driven", "C0"),
    ("C3", "Sned1", "data_driven", "C0"),
    ("C3", "Bgn", "data_driven", "C0"),
    ("C4", "Pclaf", "data_driven", "C3"),
    ("C4", "Cdk1", "old_known", "C3"),
    ("C5", "Mki67", "old_known", "C5"),
    ("C5", "Birc5", "data_driven", "C5"),
]


def main():
    t0 = time.time()
    a = ad.read_h5ad(C.DERIVED_H5AD)
    counts = a.layers["counts"]
    counts = counts.tocsr() if sp.issparse(counts) else sp.csr_matrix(counts)
    b = ad.AnnData(
        X=counts.copy(),
        obs=pd.DataFrame({"cluster8": a.obs["cluster8"].astype(str).values},
                         index=a.obs_names),
    )
    b.var_names = a.var_names
    sc.pp.normalize_total(b, target_sum=1e4)
    sc.pp.log1p(b)

    cl = b.obs["cluster8"].astype(str)
    C.log("Cells per cluster:\n" + cl.value_counts().sort_index().to_string())
    C.log("Label provenance: C3 = secretory cluster; C4 = cycling cluster")

    # ---- Wilcoxon markers, C0-C5 only (C6/C7 are never requested) --------
    groups = C.MARKER_CLUSTERS
    sc.tl.rank_genes_groups(b, "cluster8", groups=groups, reference="rest",
                            method="wilcoxon", key_added="rank_markers")
    full = sc.get.rank_genes_groups_df(b, group=None, key="rank_markers")
    full["cluster8"] = full["group"].astype(str)
    full = full.rename(columns={"names": "gene",
                                "logfoldchanges": "lfc",
                                "pvals_adj": "padj",
                                "scores": "wilcoxon_score"})
    full = full[["cluster8", "gene", "lfc", "padj", "wilcoxon_score"]]
    full["cluster_source"] = C.CLUSTERING_SOURCE
    full.to_csv(C.TABLES / "cluster8_top_markers_wilcoxon.csv", index=False)
    C.log("Top Wilcoxon markers (C0-C5):")
    for g in groups:
        d = full[(full["cluster8"] == g) & (full["lfc"] >= LFC_MIN)
                 & (full["padj"] < PADJ_MAX)].head(10)
        C.log(f"  {g}: " + ", ".join(f"{r.gene}({r.lfc:.2f})"
                                     for r in d.itertuples()))

    # ---- fixed 15-gene panel ---------------------------------------------
    genes = [g for _, g, _, _ in PANEL]
    missing = [g for g in genes if g not in set(b.var_names)]
    if missing:
        raise SystemExit(f"ERROR: panel genes missing from object: {missing}")
    assert len(PANEL) == 15, len(PANEL)
    assert len(set(genes)) == len(genes), "duplicate panel gene"

    # descriptive mean (CP10k, log1p) for every panel gene in its cluster
    Xp = b[:, genes].X
    Xp = Xp.toarray() if sp.issparse(Xp) else np.asarray(Xp)
    mp = pd.DataFrame(Xp, columns=genes)
    mp["cluster8"] = cl.values
    mp = mp.groupby("cluster8").mean()

    rows = []
    for g, gene, source, _ in PANEL:
        hit = full[(full["cluster8"] == g) & (full["gene"] == gene)]
        rows.append({
            "cluster8": g, "gene": gene, "source": source,
            "wilcoxon_score": float(hit["wilcoxon_score"].iloc[0])
            if len(hit) else np.nan,
            "lfc": float(hit["lfc"].iloc[0]) if len(hit) else np.nan,
            "padj": float(hit["padj"].iloc[0]) if len(hit) else np.nan,
            "mean_expr": float(mp.loc[g, gene]),
            "cluster_source": C.CLUSTERING_SOURCE,
        })
    panel = pd.DataFrame(rows)
    panel.to_csv(C.TABLES / "fig1_marker_panel.csv", index=False)
    C.log(f"Panel: {len(panel)} genes "
          f"({(panel['source'] == 'old_known').sum()} old, "
          f"{(panel['source'] == 'data_driven').sum()} data-driven)")
    C.log(panel.to_string(index=False))
    C.log(f"Done ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
