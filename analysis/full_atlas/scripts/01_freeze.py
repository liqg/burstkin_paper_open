#!/usr/bin/env python3
"""Freeze the full-atlas sensitivity tables for Supplementary Fig. 4.

The velocity field is the current BurstKin 0.2.0 full-atlas run in
``analysis/full_gastrulation_0.2.0``.  This script does not fit a model.  It
reads the full-atlas metrics and edge calls, the current sub300 known29
table and the atlas stage/celltype labels, and writes the small tables used
by the SI figure.

The full run used BurstKin 0.2.0 (commit b76f17a plus the recorded working-
tree diff) and a 3,669-gene velocity field.  The sub300 primary uses the
same 0.2.0 protocol and a 2,935-gene field.  The comparison remains a
descriptive sensitivity of the full-atlas composition, not a substitute for
the sub300 method-comparison scale.
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FULL = ROOT / "analysis/full_gastrulation_0.2.0"
TAB = ROOT / "analysis/full_atlas/tables"
TAB.mkdir(parents=True, exist_ok=True)
ATLAS = ROOT.parent / "download/Gastrulation/gastrulation.h5ad"


def status_from_ratio(forward: float, reverse: float, min_ratio: float = 1.3,
                      min_diff: float = 0.05) -> str:
    if not np.isfinite(forward) or not np.isfinite(reverse):
        return "undirected"
    ratio = max(forward, reverse) / max(min(forward, reverse), 1e-12)
    if ratio < min_ratio or abs(forward - reverse) <= min_diff:
        return "undirected"
    return "correct" if forward > reverse else "reverse"


def headline() -> pd.DataFrame:
    metrics = pd.read_json(FULL / "tables/full_metrics_0.2.0.json",
                           typ="series")
    calls = pd.read_csv(FULL / "tables/paga54_full_calls_0.2.0.csv")
    current = pd.read_csv(
        ROOT / "analysis/fig4/results/tables/fig4_methods.csv")
    current = current[current.method == "BurstKin_2935"].iloc[0]
    row = {
        "scope": "full_atlas_89k",
        "source_run": "full_gastrulation_0.2.0",
        "source_code": "BurstKin 0.2.0; commit b76f17a + recorded diff",
        "n_cells": int(metrics["n_cells"]),
        "n_velocity_genes": int(metrics["n_velocity_genes"]),
        "coherence": np.nan,
        "root_E_forward": float(metrics["root_E_ab"]),
        "root_E_reverse": float(metrics["root_E_ba"]),
        "root_E_ratio": float(metrics["root_ratio"]),
        "root_status_t1p3": metrics["root_status"],
        "T1_correct": int(metrics["T1_correct"]),
        "T1_reverse": int(metrics["T1_reverse"]),
        "T1_undirected": int(metrics["T1_undirected"]),
        "T1_paired_auc": np.nan,
        "early_six": np.nan,
        "PAGA54_directed": int(calls["directed"].sum()),
        "known29_correct_sub300": int(current.known_correct),
        "known29_reverse_sub300": int(current.known_reverse),
        "known29_undirected_sub300": int(current.known_undirected),
    }
    return pd.DataFrame([row])


def known_edges() -> tuple[pd.DataFrame, pd.DataFrame]:
    truth = pd.read_csv(ROOT / "analysis/paga_truth/tables/"
                        "edge_truth_54.csv")
    truth = truth[truth.role.isin(["primary", "secondary"])].copy()
    full = pd.read_csv(FULL / "tables/paga54_full_calls_0.2.0.csv")
    by_pair = {
        frozenset((str(row.a), str(row.b))): row
        for row in full.itertuples(index=False)
    }
    sub = pd.read_csv(ROOT / "analysis/fig4/validation/tables/"
                      "known_edge_bootstrap.csv")
    sub = sub.set_index("edge_id", drop=False)
    rows = []
    for row in truth.itertuples():
        key = frozenset((str(row.a), str(row.b)))
        source = by_pair[key]
        if str(source.a) == str(row.truth_src):
            fwd, rev = source.E_ab, source.E_ba
        else:
            fwd, rev = source.E_ba, source.E_ab
        s = sub.loc[int(row.edge_id)]
        rows.append(dict(
            edge_id=int(row.edge_id), a=row.a, b=row.b, role=row.role,
            truth_src=row.truth_src, truth_dst=row.truth_dst,
            E_forward_full=float(fwd), E_reverse_full=float(rev),
            ratio_full=float(fwd / max(rev, 1e-12)),
            status_full=status_from_ratio(float(fwd), float(rev)),
            ratio_sub300=float(s.point_ratio),
            status_sub300=s.eval_status,
        ))
    d = pd.DataFrame(rows)
    d["concordant"] = d.status_full == d.status_sub300
    summary = (d.groupby(["status_full", "status_sub300"])
               .size().rename("n").reset_index())
    return d, summary


def composition() -> tuple[pd.DataFrame, pd.DataFrame]:
    atlas = ad.read_h5ad(ATLAS, backed="r")
    idx = np.load(FULL / "cache/sub_idx_in_full.npy")
    labels = atlas.obs[["stage", "celltype"]].copy()
    sub = labels.iloc[idx]
    atlas.file.close()
    stage = pd.concat([
        labels["stage"].value_counts().rename("full_count"),
        sub["stage"].value_counts().rename("sub300_count"),
    ], axis=1).fillna(0).astype(int)
    stage["full_frac"] = stage.full_count / stage.full_count.sum()
    stage["sub300_frac"] = stage.sub300_count / stage.sub300_count.sum()
    stage = stage.reset_index().rename(columns={"index": "stage"})
    cell = pd.concat([
        labels["celltype"].value_counts().rename("full_count"),
        sub["celltype"].value_counts().rename("sub300_count"),
    ], axis=1).fillna(0).astype(int)
    cell["full_frac"] = cell.full_count / cell.full_count.sum()
    cell["sub300_frac"] = cell.sub300_count / cell.sub300_count.sum()
    cell = cell.reset_index().rename(columns={"index": "celltype"})
    return stage, cell


def main() -> None:
    head = headline()
    edges, edge_summary = known_edges()
    for status in ("correct", "reverse", "undirected"):
        head[f"known29_{status}"] = int(
            (edges.status_full == status).sum())
    stage, cell = composition()
    head.to_csv(TAB / "full_atlas_headline.csv", index=False)
    edges.to_csv(TAB / "known29_full_vs_sub300.csv", index=False)
    edge_summary.to_csv(TAB / "known29_status_concordance.csv", index=False)
    stage.to_csv(TAB / "stage_composition_full_vs_sub300.csv", index=False)
    cell.to_csv(TAB / "celltype_composition_full_vs_sub300.csv", index=False)
    print(head.to_string(index=False))
    print("known29:", edges.status_full.value_counts().to_dict(),
          edges.status_sub300.value_counts().to_dict(),
          "concordant", int(edges.concordant.sum()), "/", len(edges))
    print("wrote", TAB.relative_to(ROOT))


if __name__ == "__main__":
    main()
