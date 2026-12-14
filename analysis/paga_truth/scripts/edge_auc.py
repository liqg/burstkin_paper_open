#!/usr/bin/env python3
"""Threshold-free paired AUC on the 29 T1+T2 gastrulation edges.

For each method, truth-oriented E is taken from
``tables/paga54_unified_calls.csv`` (E_ab/E_ba are stored in a,b order and
are swapped when (a, b) is opposite to (truth_src, truth_dst)).  The per-edge
score is ``s = log((E_ab_truth + eps) / (E_ba_truth + eps))`` and the paired
AUC is ``P(s_i + s_j > 0)`` over all edge pairs, i.e. the probability that a
truth-oriented score beats its reverse.  This is the same paired-AUC
definition used by the benchmark evaluation.

Uncertainty: 1,000 edge-bootstrap draws (seed 20261120).

Output
------
tables/paga54_edge_auc.csv
logs/edge_auc.log
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parents[1]
TAB = HERE / "tables"
LOG = HERE / "logs"
CALLS = TAB / "paga54_unified_calls.csv"
OUT = TAB / "paga54_edge_auc.csv"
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
    flip = ~((d["a"].astype(str) == d["truth_src"].astype(str))
             & (d["b"].astype(str) == d["truth_dst"].astype(str)))
    d["E_ab_truth"] = np.where(flip, d["E_ba"], d["E_ab"])
    d["E_ba_truth"] = np.where(flip, d["E_ab"], d["E_ba"])
    rows = []
    for method, g in d.groupby("method", sort=True):
        s = np.log((g["E_ab_truth"].to_numpy(dtype=float) + EPS)
                   / (g["E_ba_truth"].to_numpy(dtype=float) + EPS))
        vc = g["eval_status"].value_counts()
        c = int(vc.get("correct", 0))
        r = int(vc.get("reverse", 0))
        u = int(vc.get("undirected", 0))
        lo, hi = boot_ci(s)
        rows.append(dict(method=method, n_edges=int(len(g)),
                         auc=paired_auc(s), auc_lo=lo, auc_hi=hi,
                         correct=c, reverse=r, undirected=u,
                         precision=(c / (c + r)) if (c + r) else np.nan,
                         coverage=(c + r) / len(g)))
    out = pd.DataFrame(rows).sort_values("auc", ascending=False)
    out.to_csv(OUT, index=False)
    with open(LOG / "edge_auc.log", "w", encoding="utf-8") as fh:
        fh.write(f"inputs: {CALLS}\n")
        fh.write(f"n_edges per method: {int(d.groupby('method').size().iloc[0])}\n")
        fh.write(f"bootstrap: {N_BOOT} edge draws, seed {SEED}\n\n")
        fh.write(out.to_string(index=False))
        fh.write("\n")
    print(out.to_string(index=False))
    print(f"[edge_auc] wrote {OUT} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
