#!/usr/bin/env python3
"""Paired AUC for the Arabidopsis CellRank edge evaluations.

Inputs
------
results/tables/cellrank_qc.csv     5 QC arrows per kernel
results/tables/cellrank_mem18.csv  18 MEM edges (15 primary) per kernel

Score ``s = log((E_ab + eps) / (E_ba + eps))`` on the truth-oriented E;
paired AUC = P(s_i + s_j > 0).  Uncertainty: 1,000 edge-bootstrap draws
(seed 20261120).

Output
------
results/tables/cellrank_arabidopsis_edge_auc.csv
logs/05_edge_auc.log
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
LOG.mkdir(parents=True, exist_ok=True)
OUT = TAB / "cellrank_arabidopsis_edge_auc.csv"

EPS = 1e-6
N_BOOT = 1000
SEED = 20261120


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


def log_scores(eab: np.ndarray, eba: np.ndarray) -> np.ndarray:
    return np.log((np.asarray(eab, dtype=float) + EPS)
                  / (np.asarray(eba, dtype=float) + EPS))


def summarize(eab, eba, status, method, arm, edge_set) -> dict:
    s = log_scores(eab, eba)
    vc = pd.Series(status).value_counts()
    c = int(vc.get("correct", 0))
    r = int(vc.get("reverse", 0))
    u = int(vc.get("undirected", 0))
    lo, hi = boot_ci(s)
    return dict(method=method, arm=arm, edge_set=edge_set,
                n_edges=int(len(s)), auc=paired_auc(s),
                auc_lo=lo, auc_hi=hi, correct=c, reverse=r,
                undirected=u,
                precision=(c / (c + r)) if (c + r) else np.nan)


def main() -> None:
    t0 = time.time()
    mem = pd.read_csv(TAB / "cellrank_mem18.csv")
    qc = pd.read_csv(TAB / "cellrank_qc.csv")
    rows = []
    for (method, arm), g in mem.groupby(["method", "arm"], sort=True):
        rows.append(summarize(g["E_ab"], g["E_ba"], g["status"],
                              method, arm, "MEM18"))
        g15 = g[g["primary"].astype(bool)]
        rows.append(summarize(g15["E_ab"], g15["E_ba"], g15["status"],
                              method, arm, "MEM15"))
        q = qc[(qc["method"] == method) & (qc["arm"] == arm)]
        rows.append(summarize(q["E_qt"], q["E_tq"], q["status"],
                              method, arm, "QC"))
    out = pd.DataFrame(rows).sort_values(
        ["edge_set", "auc"], ascending=[True, False])
    out.to_csv(OUT, index=False)
    with open(LOG / "05_edge_auc.log", "w", encoding="utf-8") as fh:
        fh.write(f"bootstrap: {N_BOOT} edge draws, seed {SEED}\n")
        fh.write("QC: 5 arrows; MEM18: 18 edges; MEM15: 15 primary edges\n\n")
        fh.write(out.to_string(index=False))
        fh.write("\n")
    print(out.to_string(index=False))
    print(f"[05_edge_auc] wrote {OUT} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
