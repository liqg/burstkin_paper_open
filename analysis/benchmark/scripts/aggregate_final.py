#!/usr/bin/env python3
"""Aggregate the official-protocol method summaries into final tables.

scVelo is represented by its official stochastic run plus the separately
standardized deterministic and dynamical modes (``external/scvelo_modes``).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "tables"

SOURCES = {
    "BurstKin": TAB / "summary_BurstKin.csv",
    "scVelo": ROOT / "external/scvelo/tables/summary_scVelo.csv",
    "scVelo_deterministic": ROOT / "external/scvelo_modes/tables/"
                                   "summary_scVelo_deterministic.csv",
    "scVelo_dynamical": ROOT / "external/scvelo_modes/tables/"
                               "summary_scVelo_dynamical.csv",
    "velocyto": ROOT / "external/velocyto/tables/summary_velocyto.csv",
    "UniTVelo": ROOT / "external/unitvelo/tables/summary_UniTVelo.csv",
    "cell2fate": ROOT / "external/cell2fate/tables/summary_cell2fate.csv",
    "TopicVelo": TAB / "summary_TopicVelo.csv",
}

COMMON = [
    "dataset", "method", "scope", "n_edges", "auc", "correct", "reverse",
    "undirected", "missing", "CBDir", "n_edges_cbdir_evaluable",
    "n_velocity_genes", "graph_source", "umap_source", "deviations",
]


def _norm(df, method):
    df = df.copy()
    if "cbdir" in df.columns:
        df["CBDir"] = df["cbdir"]
    if "n_cbdir_edges" in df.columns and "n_edges_cbdir_evaluable" not in df.columns:
        df["n_edges_cbdir_evaluable"] = df["n_cbdir_edges"]
    df["method"] = method
    if "scope" not in df.columns:
        df["scope"] = np.where(df["dataset"].isin(["POOLED", "MACRO"]),
                               df["dataset"].str.lower(), "per_dataset")
    for col in COMMON:
        if col not in df.columns:
            df[col] = np.nan
    return df[COMMON]


rows = []
for method, path in SOURCES.items():
    if not path.exists():
        raise FileNotFoundError(path)
    rows.append(_norm(pd.read_csv(path), method))
all_df = pd.concat(rows, ignore_index=True)

# Keep only finite (dataset, method) results; pooled/macro rows are separate.
per = all_df[all_df["scope"] == "per_dataset"].copy()
per.to_csv(TAB / "summary_all_methods.csv", index=False)

auc = per.pivot(index="dataset", columns="method", values="auc")
cbdir = per.pivot(index="dataset", columns="method", values="CBDir")
auc.to_csv(TAB / "auc_matrix.csv")
cbdir.to_csv(TAB / "cbdir_matrix.csv")

summary = all_df[all_df["scope"].isin(["pooled", "macro"])].copy()
summary.to_csv(TAB / "summary_pooled_macro.csv", index=False)

# TopicVelo native transition-matrix sensitivity (separate scale).
tv = pd.read_csv(SOURCES["TopicVelo"])
tm = tv[["dataset", "n_edges", "auc_TM", "correct_TM", "reverse_TM",
         "undirected_TM", "missing_TM", "CBDir_TM",
         "n_edges_cbdir_evaluable_TM"]].copy()
tm = tm.rename(columns={
    "auc_TM": "auc", "correct_TM": "correct", "reverse_TM": "reverse",
    "undirected_TM": "undirected", "missing_TM": "missing",
    "CBDir_TM": "CBDir",
    "n_edges_cbdir_evaluable_TM": "n_edges_cbdir_evaluable"})
tm.insert(1, "method", "TopicVelo_TM")
tm.to_csv(TAB / "summary_TopicVelo_TM.csv", index=False)

print("per-dataset rows:", len(per))
print(auc.round(4).to_string())
print("\nCBDir")
print(cbdir.round(4).to_string())
print("\npooled/macro")
print(summary[["method", "dataset", "auc", "CBDir",
               "correct", "reverse", "undirected"]].round(4).to_string(index=False))
