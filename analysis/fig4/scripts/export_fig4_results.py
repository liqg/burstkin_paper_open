#!/usr/bin/env python3
"""Export the panel-level numbers used by Fig4.

The figure uses the 2935-gene sub300 field only.  Full 89k values, when
present, are kept as SI/sensitivity columns and are not used for the
main-figure claims.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[3]
PKG = BASE
FIELD = (PKG / "analysis/edge_protocol/results/"
         "sub300_burstkin_nb2d_exact30_seed0_field.npz")
METHODS = (PKG / "analysis/sub300_native/tables/"
           "method_metrics_native.csv")
UNIFIED = PKG / "analysis/paga_truth/tables/paga54_unified_scores.csv"
CAND = (PKG / "analysis/fig4/validation/tables/"
        "candidate_edge_evidence.csv")
OUT = PKG / "analysis/fig4/results/tables"
OUT.mkdir(parents=True, exist_ok=True)


def load_field():
    z = np.load(FIELD, allow_pickle=True)
    clusters = np.asarray([str(c) for c in z["clusters"]])
    stages = np.asarray([str(s) for s in z["stage"]])
    cats = list(pd.Categorical(clusters).categories)
    return dict(n_cells=len(clusters), n_cell_types=len(cats),
                n_stages=len(set(stages)))


def main():
    f = load_field()

    # ---- methods table: 29 putative known edges only -------------------
    # T1/T2 are retained only in the supplementary by-tier table; the main
    # figure and fig4_methods.csv treat all 29 edges as one known set.
    d = pd.read_csv(METHODS)
    unified = pd.read_csv(UNIFIED).set_index("method")
    known_rows = []
    for method in ["BurstKin_2935"] + list(d["method"]):
        u = unified.loc[method]
        source = ("edge_protocol"
                  if method == "BurstKin_2935"
                  else "sub300_native")
        known_rows.append(dict(
            method=method,
            known_correct=int(u.T1T2_correct),
            known_reverse=int(u.T1T2_reverse),
            known_undirected=int(u.T1T2_undirected),
            source=source,
        ))
    methods = pd.DataFrame(known_rows)
    methods.to_csv(OUT / "fig4_methods.csv", index=False)
    bk = methods.set_index("method").loc["BurstKin_2935"]

    # Tier provenance is supplementary only: a compact edge list, not a
    # second performance table.  The main figure never distinguishes T1/T2.
    truth = pd.read_csv(
        PKG / "analysis/paga_truth/tables/edge_truth_54.csv")
    tier = truth[truth["role"].isin(["primary", "secondary"])].copy()
    tier = tier.sort_values("edge_id")[
        ["edge_id", "a", "b", "role", "truth_src", "truth_dst",
         "citation", "note"]]
    tier.to_csv(OUT / "fig4_known_edges_by_tier.csv", index=False)

    # ---- candidate edges ----------------------------------------------
    c = pd.read_csv(CAND)
    evidence = {
        ("Nascent mesoderm", "Intermediate mesoderm"):
            ("T-GFPCreER (Taguchi 2014)", "strong", "main"),
        ("Primitive Streak", "Def. endoderm"):
            ("Probst 2021 (DE in PS)", "strong", "main"),
        ("Caudal epiblast", "Intermediate mesoderm"):
            ("NMP->IM indirect (Hayashi 2021)", "indirect",
             "main_indirect"),
    }
    rows = []
    for (a, b), (ev, strength, placement) in evidence.items():
        r = c[(c.source == a) & (c.target == b)].iloc[0]
        same, opp, und = [int(x) for x in r.ext2935.split("/")]
        rows.append(dict(
            source=a, target=b,
            E_ratio_2935=float(r.ratio_2935),
            E_ratio_full=float(r.ratio_full),  # SI only
            external_same_2935=same,
            external_opp_2935=opp,
            external_undir_2935=und,
            in_PAGA54=bool(r.in_PAGA54),
            experimental_evidence=ev,
            evidence_strength=strength,
            placement=placement,
        ))
    cand = pd.DataFrame(rows)
    cand.to_csv(OUT / "fig4_candidate_edges.csv", index=False)

    rows = [
        ("a", "n_cells", f["n_cells"], "cells", "sub300 2935 field"),
        ("a", "n_cell_types", f["n_cell_types"], "types",
         "sub300 2935 field"),
        ("a", "n_stages", f["n_stages"], "stages", "sub300 2935 field"),
        ("c", "n_known_edges", 29, "edges", "paga_truth"),
        ("c", "known_correct", int(bk.known_correct), "edges",
         "paga_truth"),
        ("c", "known_reverse", int(bk.known_reverse), "edges",
         "paga_truth"),
        ("c", "known_undirected", int(bk.known_undirected), "edges",
         "paga_truth"),
        ("d", "known_edges", 29, "edges", "paga_truth"),
        ("e", "n_methods", len(methods), "methods", "fig4_methods.csv"),
        ("f", "NM_IM_E_ratio_2935",
         float(cand.loc[cand.source == "Nascent mesoderm",
                        "E_ratio_2935"].iloc[0]), "ratio",
         "fig4_candidate_edges.csv"),
        ("f", "PS_DE_E_ratio_2935",
         float(cand.loc[cand.source == "Primitive Streak",
                        "E_ratio_2935"].iloc[0]), "ratio",
         "fig4_candidate_edges.csv"),
        ("f", "CE_IM_E_ratio_2935",
         float(cand.loc[cand.source == "Caudal epiblast",
                        "E_ratio_2935"].iloc[0]), "ratio",
         "fig4_candidate_edges.csv"),
    ]
    pd.DataFrame(rows, columns=["panel", "item", "value", "unit",
                                "source"]).to_csv(
        OUT / "fig4_results.csv", index=False)

    print(methods.to_string(index=False))
    print(cand.to_string(index=False))
    print(f"wrote {OUT}/fig4_*.csv")


if __name__ == "__main__":
    sys.exit(main())
