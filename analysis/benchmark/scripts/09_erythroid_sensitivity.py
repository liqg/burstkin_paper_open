#!/usr/bin/env python3
"""Five-benchmark sensitivity excluding erythroid-lineage edges.

Variants
--------
full                  all 32 truth edges (primary result)
drop_erythroid_dataset
                      remove the 10x erythroid dataset (4 edges)
drop_erythroid_edges  remove the erythroid dataset edges and the two
                      bonemarrow erythroid edges (edge_id 1 and 5)

Pooled AUC is the paired AUC over the concatenated per-edge log ratios;
pooled CBDir is the mean over evaluable edges.  Macro values average the
per-dataset metrics.  The full variant must match ``pooled_macro.csv``.

Output
------
tables/final/sensitivity_no_erythroid.csv
logs/09_erythroid_sensitivity.log
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parents[1]
FIN = HERE / "tables/final"
LOG = HERE / "logs"
LOG.mkdir(parents=True, exist_ok=True)
SCORES = FIN / "per_edge_scores.csv"
OUT = FIN / "sensitivity_no_erythroid.csv"

ERY_DATASET = "erythroid"
ERY_BONEMARROW_EDGES = (1, 5)
ERY_DATASET_EDGES = (51, 52, 53, 54)


def paired_auc(scores: np.ndarray) -> float:
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return float("nan")
    y = np.r_[np.ones(s.size), np.zeros(s.size)]
    return float(roc_auc_score(y, np.r_[s, -s]))


def summarize(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    rows = []
    for method, g in df.groupby("method", sort=True):
        pooled_auc = paired_auc(g["log_ratio"])
        eval_cb = g["cbdir_evaluable"].fillna(False).astype(bool)
        pooled_cb = g.loc[eval_cb, "cbdir"].mean()
        per_auc, per_cb = [], []
        for _, h in g.groupby("dataset"):
            per_auc.append(paired_auc(h["log_ratio"]))
            ev = h["cbdir_evaluable"].fillna(False).astype(bool)
            per_cb.append(h.loc[ev, "cbdir"].mean())
        rows.append(dict(
            method=method, variant=variant,
            pooled_auc=pooled_auc, pooled_cbdir=pooled_cb,
            macro_auc=float(np.nanmean(per_auc)),
            macro_cbdir=float(np.nanmean(per_cb)),
            n_edges=int(g["edge_id"].nunique()),
            n_edges_cbdir_evaluable=int(
                g.loc[eval_cb, ["dataset", "edge_id"]]
                .drop_duplicates().shape[0])))
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    d = pd.read_csv(SCORES)
    full = d.copy()
    no_ds = d[d["dataset"] != ERY_DATASET].copy()
    ery_mask = (
        ((d["dataset"] == ERY_DATASET)
         & d["edge_id"].isin(ERY_DATASET_EDGES))
        | ((d["dataset"] == "bonemarrow")
           & d["edge_id"].isin(ERY_BONEMARROW_EDGES)))
    no_edges = d[~ery_mask].copy()
    out = pd.concat([
        summarize(full, "full"),
        summarize(no_ds, "drop_erythroid_dataset"),
        summarize(no_edges, "drop_erythroid_edges"),
    ], ignore_index=True)
    out.to_csv(OUT, index=False)

    # Verify the full variant against the frozen pooled/macro table.
    ref = pd.read_csv(FIN / "pooled_macro.csv")
    ref = ref[ref["dataset"].isin(["POOLED", "MACRO"])]
    chk = []
    for variant in ("full",):
        for _, r in ref.iterrows():
            got = out[(out["method"] == r["method"])
                      & (out["variant"] == variant)]
            if got.empty:
                continue
            got = got.iloc[0]
            col = ("pooled_auc" if r["dataset"] == "POOLED"
                   else "macro_auc")
            val, ref_val = float(got[col]), float(r["auc"])
            if np.isfinite(val) and np.isfinite(ref_val):
                chk.append(abs(val - ref_val))
    max_diff = max(chk) if chk else float("nan")

    with open(LOG / "09_erythroid_sensitivity.log", "w",
              encoding="utf-8") as fh:
        fh.write(f"inputs: {SCORES}\n")
        fh.write(f"max |full - frozen AUC|: {max_diff:.3g}\n\n")
        fh.write(out.to_string(index=False))
        fh.write("\n")
    print(out.to_string(index=False))
    print(f"[09_erythroid_sensitivity] max |full - frozen AUC| = "
          f"{max_diff:.3g}")
    print(f"[09_erythroid_sensitivity] wrote {OUT} in "
          f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
