#!/usr/bin/env python3
"""Export the canonical Fig. 1 result table used by the manuscript note.

Reads existing frozen tables only; does not recompute or redraw anything.
Output:
    results/tables/fig1_results.csv
Columns:
    panel, claim, metric, value, n, comparison, source_file, notes
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
TABLES = HERE / "results" / "tables"
ML = HERE / "results" / "work_ml_c4"
ANNOT = (HERE.parent / "fig3" / "nasc" / "results" / "tables" /
         "cluster8_annotation.csv")
OUT = TABLES / "fig1_results.csv"


def read_qa(path):
    df = pd.read_csv(path)
    return dict(zip(df["metric"].astype(str), df["value"]))


def value(metric, default=""):
    v = qa.get(metric, default)
    if pd.isna(v):
        return ""
    return v


def main():
    sizes = pd.read_csv(TABLES / "cluster8_sizes.csv")
    panel = pd.read_csv(TABLES / "fig1_marker_panel.csv")
    ml = pd.read_csv(ML / "ml_comparison_summary.csv")
    key = pd.read_csv(TABLES / "fig1_key_numbers.csv")
    key = dict(zip(key["metric"].astype(str), key["value"]))
    qa_local = read_qa(TABLES / "fig1_fig2_qa.csv")

    labels = {}
    if ANNOT.exists():
        a = pd.read_csv(ANNOT)
        labels = dict(zip(a["cluster"], a["label"]))

    rows = []

    def add(panel_id, claim, metric, val, n="", comparison="",
            source="", notes=""):
        rows.append({
            "panel": panel_id,
            "claim": claim,
            "metric": metric,
            "value": str(val),
            "n": str(n),
            "comparison": comparison,
            "source_file": source,
            "notes": notes,
        })

    # a: canonical clustering ------------------------------------------------
    cluster_sizes = "; ".join(
        f"{r.cluster8}={int(r.n)}" for r in sizes.itertuples())
    add("a", "Canonical NASC-seq2 clustering",
        "cells", int(sizes["n"].sum()),
        n=int(sizes["n"].sum()),
        comparison=cluster_sizes,
        source="results/tables/cluster8_sizes.csv",
        notes="8 clusters; C6/C7 excluded from marker/ML panels")
    add("a", "Canonical NASC-seq2 clustering",
        "clusters", len(sizes), n=len(sizes),
        comparison=cluster_sizes,
        source="results/tables/cluster8_sizes.csv",
        notes="Leiden res=0.55 on Fig3 exact30 graph; renumbered by size")

    # b: marker panel --------------------------------------------------------
    for cluster in [f"C{i}" for i in range(6)]:
        sub = panel[panel["cluster8"] == cluster]
        if len(sub) == 0:
            continue
        genes = "; ".join(sub["gene"].tolist())
        add("b", "Cluster marker panel",
            f"{cluster} markers", genes,
            n=len(sub),
            comparison=labels.get(cluster, ""),
            source="results/tables/fig1_marker_panel.csv",
            notes="15-gene panel updated 2026-11-20")

    # c: Moran / scatter -----------------------------------------------------
    add("c", "Moran's I separates structured from unstructured genes",
        "Spearman rho", f"{float(key['spearman_rho']):.4f}",
        n=int(float(key["spearman_n"])),
        comparison="Moran vs burst-frequency scatter",
        source="results/tables/fig1_key_numbers.csv",
        notes="pooled ML scatter")
    add("c", "Moran's I separates structured from unstructured genes",
        "Spearman p", f"{float(key['spearman_p']):.3e}",
        n=int(float(key["spearman_n"])),
        comparison="Moran vs burst-frequency scatter",
        source="results/tables/fig1_key_numbers.csv",
        notes="")
    add("c", "Moran's I separates structured from unstructured genes",
        "genes with Moran > 0.4", int(float(key["scatter_moran_gt_0.4"])),
        n=int(float(key["scatter_moran_gt_0.4"])),
        comparison="density contour",
        source="results/tables/fig1_key_numbers.csv",
        notes="")

    # d: Mki67 vs Zfp420 -----------------------------------------------------
    for gene in ("Mki67", "Zfp420", "Top2a"):
        add("d", "Spatial structure of representative genes",
            f"Moran's I {gene}", f"{float(key[f'moran_{gene}']):.4f}",
            n=int(float(qa_local["n_cells"])),
            comparison="canonical exact30 graph",
            source="results/tables/fig1_key_numbers.csv",
            notes="Mki67 structured; Zfp420 unstructured")

    # e/f: C4 ML refit -------------------------------------------------------
    for panel_id, comp in (("e", "burst frequency"), ("f", "burst size")):
        r = ml[ml["comparison"] == comp].iloc[0]
        add(panel_id, f"C4 ML refit: {comp}",
            "median ratio (C4 / pooled)", f"{r['median_ratio_cluster_over_pooled']:.4f}",
            n=int(r["n"]),
            comparison="C4 vs pooled",
            source="results/work_ml_c4/ml_comparison_summary.csv",
            notes="C4 ML refit")
        add(panel_id, f"C4 ML refit: {comp}",
            "fraction above diagonal", f"{r['fraction_above_diagonal']:.4f}",
            n=int(r["n"]),
            comparison="C4 vs pooled",
            source="results/work_ml_c4/ml_comparison_summary.csv",
            notes="")
        add(panel_id, f"C4 ML refit: {comp}",
            "one-sided Wilcoxon p", f"{r['wilcoxon_one_sided_greater_p']:.3e}",
            n=int(r["n"]),
            comparison="C4 > pooled",
            source="results/work_ml_c4/ml_comparison_summary.csv",
            notes="")
        add(panel_id, f"C4 ML refit: {comp}",
            "Spearman rho", f"{r['spearman_rho']:.4f}",
            n=int(r["n"]),
            comparison="C4 vs pooled",
            source="results/work_ml_c4/ml_comparison_summary.csv",
            notes="")

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"Wrote {OUT} ({len(out)} rows)")
    print(out[["panel", "metric", "value", "n"]].to_string(index=False))


if __name__ == "__main__":
    main()
