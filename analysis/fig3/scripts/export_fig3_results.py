#!/usr/bin/env python3
"""Export the canonical Fig. 3 result tables for the manuscript.

Reads frozen NASC tables and official-protocol per-dataset/pooled scores; does
not recompute the figure.
Outputs:
    results/tables/fig3_results.csv       panel-level summary
    results/tables/fig3_rank_matrix.csv   per-dataset ranks (8 methods x 5)
Columns for fig3_results.csv:
    panel, claim, metric, value, n, comparison, source_file, notes
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]   # analysis/fig3
OUT = HERE / "results" / "tables" / "fig3_results.csv"
RANK_OUT = HERE / "results" / "tables" / "fig3_rank_matrix.csv"
NASC_TABLES = HERE / "nasc" / "results" / "tables"
NASC_PAGA = HERE / "nasc" / "tables" / "paga_edges_direction_t0.05.csv"
FINAL = HERE.parents[0] / "benchmark" / "tables" / "final"
POOLED = FINAL / "pooled_macro.csv"
AUC_BY = FINAL / "auc_by_dataset.csv"
CBDIR_BY = FINAL / "cbdir_by_dataset.csv"

DATASETS = ["pancreas", "dentategyrus", "erythroid", "gastrulation",
            "bonemarrow"]
EDGE_ORDER = [
    ("C0", "C1"), ("C0", "C3"), ("C3", "C1"), ("C5", "C2"), ("C4", "C0"),
]


def edge_values(paga, a, b):
    row = paga[((paga.cluster_a == a) & (paga.cluster_b == b)) |
               ((paga.cluster_a == b) & (paga.cluster_b == a))].iloc[0]
    if row.cluster_a == a:
        e_ab, e_ba = float(row.E_ab), float(row.E_ba)
    else:
        e_ab, e_ba = float(row.E_ba), float(row.E_ab)
    delta = abs(e_ab - e_ba)
    ratio = max(e_ab, e_ba) / min(e_ab, e_ba)
    return e_ab, e_ba, delta, ratio


def rank_rows(data, metric):
    wide = data.set_index("dataset").loc[DATASETS]
    ranks = wide.rank(axis=1, ascending=False, method="min")
    ties = wide.apply(lambda row: row.duplicated(keep=False), axis=1)
    rows = []
    for ds in DATASETS:
        for method in wide.columns:
            rows.append(dict(
                metric=metric,
                dataset=ds,
                method=method,
                value=float(wide.loc[ds, method]),
                rank_min=int(ranks.loc[ds, method]),
                tied=bool(ties.loc[ds, method]),
                missing=("31/32" if (metric == "CBDir" and
                                     ds == "bonemarrow" and
                                     method == "cell2fate") else ""),
            ))
    return pd.DataFrame(rows)


def main():
    clusters = pd.read_csv(NASC_TABLES / "cluster8_summary.csv")
    paga = pd.read_csv(NASC_PAGA)
    pooled = pd.read_csv(POOLED)
    pooled = pooled[pooled["scope"].astype(str).str.lower() == "pooled"].copy()
    auc = pd.read_csv(AUC_BY)
    cbdir = pd.read_csv(CBDIR_BY)
    if len(pooled) != 8:
        raise RuntimeError(f"expected 8 pooled methods, got {len(pooled)}")

    rank = pd.concat([rank_rows(cbdir, "CBDir"), rank_rows(auc, "AUC")],
                     ignore_index=True)
    RANK_OUT.parent.mkdir(parents=True, exist_ok=True)
    rank.to_csv(RANK_OUT, index=False)

    rows = []

    def add(panel, claim, metric, value, n="", comparison="",
            source="", notes=""):
        rows.append(dict(panel=panel, claim=claim, metric=metric,
                         value=str(value), n=str(n), comparison=comparison,
                         source_file=source, notes=notes))

    # a: clustering
    add("a", "NASC-seq2 canonical clustering", "cells",
        int(clusters["n_cells"].sum()), n=int(clusters["n_cells"].sum()),
        comparison="8 clusters",
        source="nasc/results/tables/cluster8_summary.csv",
        notes="C0-C5 analysed; C6 pericytes and C7 low-quality excluded")
    add("a", "NASC-seq2 canonical clustering", "clusters", len(clusters),
        n=len(clusters),
        comparison="; ".join(f"{r.cluster8}={int(r.n_cells)}"
                             for r in clusters.itertuples()),
        source="nasc/results/tables/cluster8_summary.csv",
        notes="cluster sizes")

    # b: five edges
    for a, b in EDGE_ORDER:
        e_ab, e_ba, delta, ratio = edge_values(paga, a, b)
        add("b", "PAGA edges oriented by velocity", f"{a}->{b}",
            f"E_ab={e_ab:.4f}; E_ba={e_ba:.4f}; "
            f"dE={delta:.4f}; ratio={ratio:.3f}",
            comparison=f"{a}->{b}",
            source="nasc/tables/paga_edges_direction_t0.05.csv",
            notes=("weak: dE<0.1, not one of the four main edges"
                   if delta <= 0.1 else "main directed edge; dE>0.1"))

    # c/e: rank matrix summaries
    add("c", "Per-dataset CBDir ranks", "CBDir rank matrix",
        "8 methods x 5 datasets", n=40,
        comparison="rank 1-8 within each dataset; ties *",
        source="results/tables/fig3_rank_matrix.csv",
        notes="cell2fate bonemarrow CBDir 31/32; cell text = rank + value")
    add("e", "Per-dataset AUC ranks", "AUC rank matrix",
        "8 methods x 5 datasets", n=40,
        comparison="rank 1-8 within each dataset; ties *",
        source="results/tables/fig3_rank_matrix.csv",
        notes="cell text = rank + value")

    # d/f: pooled bars
    for panel, col, claim, n_col in (
        ("d", "CBDir", "Pooled CBDir bar", "n_edges_cbdir_evaluable"),
        ("f", "auc", "Pooled AUC bar", "n_edges"),
    ):
        d = pooled.sort_values(col, ascending=False).reset_index(drop=True)
        for k, r in enumerate(d.itertuples(), 1):
            n = int(getattr(r, n_col)) if n_col in d.columns else ""
            add(panel, claim, f"pooled {col}",
                f"{float(getattr(r, col)):.4f}", n=n,
                comparison=f"{r.method} (rank {k})",
                source="../benchmark/tables/final/pooled_macro.csv",
                notes="pooled only; no macro value in Fig3")

    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"Wrote {OUT} ({len(out)} rows)")
    print(f"Wrote {RANK_OUT} ({len(rank)} rows)")
    print(out[["panel", "metric", "value", "n", "comparison"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
