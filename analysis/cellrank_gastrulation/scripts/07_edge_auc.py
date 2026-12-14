#!/usr/bin/env python3
"""Threshold-free paired AUC on the 29 T1+T2 edges for CellRank kernels.

Input: frozen truth-oriented per-edge E in
``results/tables/cellrank_unified_truth_calls.csv`` (produced by
``06_rescore_unified_truth.py``).  Score ``s = log((E_ab + eps)/(E_ba + eps))``
on the truth orientation; paired AUC = P(s_i + s_j > 0).  Uncertainty uses
1,000 edge-bootstrap draws (seed 20261120).

Output
------
results/tables/cellrank_edge_auc.csv
logs/07_edge_auc.log
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parents[1]
TAB = HERE / "results/tables"
LOG = HERE / "logs"
CALLS = TAB / "cellrank_unified_truth_calls.csv"
OUT = TAB / "cellrank_edge_auc.csv"
LOG.mkdir(parents=True, exist_ok=True)

EPS = 1e-12
N_BOOT = 1000
SEED = 20261120
ROLES = ("primary", "secondary")


def paired_auc(scores: np.ndarray) -> float:
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return float("nan")
    y = np.r_[np.ones(s.size), np.zeros(s.size)]
    return float(roc_auc_score(y, np.r_[s, -s]))


def boot_ci(scores: np.ndarray) -> tuple[float, float]:
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    rng = np.random.default_rng(SEED)
    vals = np.empty(N_BOOT)
    for k in range(N_BOOT):
        idx = rng.integers(0, s.size, s.size)
        vals[k] = paired_auc(s[idx])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    t0 = time.time()
    d = pd.read_csv(CALLS)
    d = d[d["role"].isin(ROLES)].copy()
    rows = []
    for (method, arm), g in d.groupby(["method", "arm"], sort=True):
        s = np.log(
            (g["E_ab_truth_oriented"].to_numpy(dtype=float) + EPS)
            / (g["E_ba_truth_oriented"].to_numpy(dtype=float) + EPS))
        vc = g["score_status"].value_counts()
        c = int(vc.get("correct", 0))
        r = int(vc.get("reverse", 0))
        u = int(vc.get("undirected", 0))
        lo, hi = boot_ci(s)
        rows.append(dict(method=method, arm=arm, n_edges=int(len(g)),
                         auc=paired_auc(s), auc_lo=lo, auc_hi=hi,
                         correct=c, reverse=r, undirected=u,
                         precision=(c / (c + r)) if (c + r) else np.nan,
                         coverage=(c + r) / len(g)))
    out = pd.DataFrame(rows).sort_values(["method", "arm"])
    out.to_csv(OUT, index=False)
    with open(LOG / "07_edge_auc.log", "w", encoding="utf-8") as fh:
        fh.write(f"inputs: {CALLS}\n")
        fh.write(f"n_edges per kernel: {int(d.groupby(['method', 'arm']).size().iloc[0])}\n")
        fh.write(f"bootstrap: {N_BOOT} edge draws, seed {SEED}\n\n")
        fh.write(out.to_string(index=False))
        fh.write("\n")
    print(out.to_string(index=False))
    print(f"[07_edge_auc] wrote {OUT} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
