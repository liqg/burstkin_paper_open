#!/usr/bin/env python3
"""Erythroid boundary analysis on the 29 literature edges.

Compares the full T1+T2 set with the same set after removing the two
erythroid maturation edges (edge 9 Erythroid2->Erythroid3 and edge 10
Erythroid1->Erythroid2).  The full set is the primary result; the
erythroid-excluded set is a boundary analysis only.

Output
------
tables/paga54_erythroid_boundary.csv
logs/erythroid_boundary.log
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
LOG.mkdir(parents=True, exist_ok=True)
CALLS = TAB / "paga54_unified_calls.csv"
OUT = TAB / "paga54_erythroid_boundary.csv"

EPS = 1e-12
N_BOOT = 1000
SEED = 20261120
ROLES = ("primary", "secondary")
ERYTHROID = (9, 10)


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


def status(eab: float, eba: float) -> str:
    hi, lo = max(eab, eba), min(eab, eba)
    ratio = hi / lo if lo > 0 else np.inf
    if ratio < 1.3 or abs(eab - eba) <= 0.05:
        return "undirected"
    return "correct" if eab > eba else "reverse"


def summarize(g: pd.DataFrame, prefix: str) -> dict:
    eab = g["E_ab_truth"].to_numpy(dtype=float)
    eba = g["E_ba_truth"].to_numpy(dtype=float)
    st = pd.Series([status(a, b) for a, b in zip(eab, eba)])
    vc = st.value_counts()
    c = int(vc.get("correct", 0))
    r = int(vc.get("reverse", 0))
    u = int(vc.get("undirected", 0))
    s = np.log((eab + EPS) / (eba + EPS))
    lo, hi = boot_ci(s)
    return {
        f"n_{prefix}": int(len(g)),
        f"correct_{prefix}": c,
        f"reverse_{prefix}": r,
        f"undirected_{prefix}": u,
        f"precision_{prefix}": (c / (c + r)) if (c + r) else np.nan,
        f"auc_{prefix}": paired_auc(s),
        f"auc_{prefix}_lo": lo,
        f"auc_{prefix}_hi": hi,
    }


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
        full = summarize(g, "full")
        noery = summarize(g[~g["edge_id"].isin(ERYTHROID)], "noerythroid")
        rows.append(dict(method=method, **full, **noery))
    out = pd.DataFrame(rows).sort_values("auc_full", ascending=False)
    out.to_csv(OUT, index=False)
    with open(LOG / "erythroid_boundary.log", "w", encoding="utf-8") as fh:
        fh.write(f"inputs: {CALLS}\n")
        fh.write(f"erythroid edges removed: {ERYTHROID}\n")
        fh.write(f"bootstrap: {N_BOOT} edge draws, seed {SEED}\n\n")
        fh.write(out.to_string(index=False))
        fh.write("\n")
    print(out.to_string(index=False))
    print(f"[erythroid_boundary] wrote {OUT} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
