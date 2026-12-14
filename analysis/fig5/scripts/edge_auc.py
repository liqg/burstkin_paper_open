#!/usr/bin/env python3
"""Paired AUC for all Arabidopsis root edge evaluations.

Edge sets
---------
MEM18   18 MEM edges (15 primary + 3 secondary)
MEM15   15 primary MEM edges
QC      5 QC-to-neighbour arrows (per-cell scale)

Sources
-------
fig5_mem18_edges.csv          MEM18 / MEM15, BurstKin axis
fig5_qc_percell_methods.csv   QC arrows (wide table)
fig5_zone_source_edges.csv    MEM18 / MEM15 per DPT axis source
                              (the non-MEM CortexAmb row is excluded)

The score is ``s = log((E_ab + eps) / (E_ba + eps))`` on the truth-oriented
E; paired AUC = P(s_i + s_j > 0).  Uncertainty uses 1,000 edge-bootstrap
draws (seed 20261120).

Output
------
results/tables/fig5_edge_auc.csv
logs/edge_auc.log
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
OUT = TAB / "fig5_edge_auc.csv"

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


def summarize(eab, eba, status, method, edge_set, zone_source) -> dict:
    s = log_scores(eab, eba)
    vc = pd.Series(status).value_counts()
    c = int(vc.get("correct", 0))
    r = int(vc.get("reverse", 0))
    u = int(vc.get("undirected", 0))
    lo, hi = boot_ci(s)
    return dict(method=method, edge_set=edge_set,
                zone_source=zone_source, n_edges=int(len(s)),
                auc=paired_auc(s), auc_lo=lo, auc_hi=hi,
                correct=c, reverse=r, undirected=u,
                precision=(c / (c + r)) if (c + r) else np.nan)


def main() -> None:
    t0 = time.time()
    rows = []

    # Canonical MEM18/MEM15.
    mem = pd.read_csv(TAB / "fig5_mem18_edges.csv")
    for method, g in mem.groupby("method", sort=True):
        rows.append(summarize(g["E_ab"], g["E_ba"], g["status"],
                              method, "MEM18", "BurstKin"))
        g15 = g[g["primary"].astype(bool)]
        rows.append(summarize(g15["E_ab"], g15["E_ba"], g15["status"],
                              method, "MEM15", "BurstKin"))

    # QC arrows (5 per method).
    qc = pd.read_csv(TAB / "fig5_qc_percell_methods.csv")
    qt_cols = [c for c in qc.columns if c.startswith("E_qt_")]
    tq_cols = [c.replace("E_qt_", "E_tq_") for c in qt_cols]
    for _, r in qc.iterrows():
        eqt = r[qt_cols].to_numpy(dtype=float)
        etq = r[tq_cols].to_numpy(dtype=float)
        s = log_scores(eqt, etq)
        # QC status columns are per-arrow; derive from the same rule.
        status = []
        for a, b in zip(eqt, etq):
            hi, lo = max(a, b), min(a, b)
            ratio = hi / lo if lo > 0 else np.inf
            if ratio < 1.3 or abs(a - b) <= 0.05:
                status.append("undirected")
            else:
                status.append("correct" if a > b else "reverse")
        row = summarize(eqt, etq, status, r["method"], "QC", "BurstKin")
        rows.append(row)

    # Axis-source MEM18/MEM15 (CortexAmb is not part of MEM18).
    z = pd.read_csv(TAB / "fig5_zone_source_edges.csv")
    z = z[z["group"] != "CortexAmb"]
    for (method, source), g in z.groupby(["method", "zone_source"],
                                         sort=True):
        if source == "BurstKin":
            continue  # BurstKin rows come from fig5_mem18_edges.csv
        if len(g) != 18:
            raise RuntimeError(
                f"{method}/{source}: {len(g)} MEM edges, expected 18")
        rows.append(summarize(g["E_ab"], g["E_ba"], g["status"],
                              method, "MEM18", source))
        g15 = g[g["primary"].astype(bool)]
        rows.append(summarize(g15["E_ab"], g15["E_ba"], g15["status"],
                              method, "MEM15", source))

    out = pd.DataFrame(rows).sort_values(
        ["edge_set", "zone_source", "auc"], ascending=[True, True, False])
    # The axis-source status columns use a different historical scale;
    # report AUC only there and keep counts in the fairness table.
    axis = out["zone_source"] != "BurstKin"
    out.loc[axis, ["correct", "reverse", "undirected", "precision"]] = np.nan
    out.to_csv(OUT, index=False)
    with open(LOG / "edge_auc.log", "w", encoding="utf-8") as fh:
        fh.write(f"bootstrap: {N_BOOT} edge draws, seed {SEED}\n")
        fh.write("QC: 5 arrows; MEM18: 18 edges; MEM15: 15 primary edges\n\n")
        fh.write(out.to_string(index=False))
        fh.write("\n")
    print(out.to_string(index=False))
    print(f"[edge_auc] wrote {OUT} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
