#!/usr/bin/env python3
"""Stage-augmented sensitivity: 29 literature edges + 12 stage-only edges.

The 29 T1+T2 edges use their literature direction (``edge_truth_54.csv``).
The 12 extra edges have no literature direction but are ``stage_decisive``;
their direction is taken from the full-atlas stage axis
(``stage_axis_54.csv``, ``auc_ab`` = P(a later than b), so ``auc_ab > 0.5``
means b -> a).  These 12 edges are **not** independent lineage truth; the
41-edge set is a sensitivity analysis only.

Scoring uses the paper rule: directed iff ratio >= 1.3 and |dE| > 0.05;
correct if the truth-oriented E_ab exceeds E_ba, reverse otherwise.
Paired AUC is computed on the 41 truth-oriented log E ratios; uncertainty is
1,000 edge-bootstrap draws (seed 20261120).

Outputs
-------
tables/paga54_stage41_calls.csv
tables/paga54_stage41_scores.csv
logs/stage_augmented_eval.log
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

TRUTH = TAB / "edge_truth_54.csv"
STAGE = TAB / "stage_axis_54.csv"
CALLS = TAB / "paga54_unified_calls.csv"
OUT_CALLS = TAB / "paga54_stage41_calls.csv"
OUT_SCORES = TAB / "paga54_stage41_scores.csv"

EPS = 1e-12
N_BOOT = 1000
SEED = 20261120
RATIO = 1.3
ABS_DELTA = 0.05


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


def build_edge_set() -> pd.DataFrame:
    truth = pd.read_csv(TRUTH)
    stage = pd.read_csv(STAGE)[
        ["edge_id", "auc_ab", "set_category", "stage_decisive"]]
    d = truth.merge(stage, on="edge_id", how="left",
                    suffixes=("", "_stage"))
    lit = d["role"].isin(["primary", "secondary"]).to_numpy()
    no_dir = d["truth_direction"].isna() | (
        d["truth_direction"].astype(str).str.lower().isin(
            ["none", "nan", ""]))
    stage_only = ((~lit) & no_dir & d["stage_decisive_stage"].fillna(False)
                  ).to_numpy()
    if int(lit.sum()) != 29 or int(stage_only.sum()) != 12:
        raise RuntimeError(
            f"expected 29 literature + 12 stage-only, got "
            f"{int(lit.sum())} + {int(stage_only.sum())}")
    d["edge_set"] = np.where(lit, "literature", "stage_only")
    d["truth_source"] = np.where(lit, "literature", "stage")
    # Literature direction.
    src = d["truth_src"].astype(object)
    dst = d["truth_dst"].astype(object)
    # Stage direction: auc_ab > 0.5 -> b -> a.
    stage_src = np.where(d["auc_ab"] > 0.5, d["b"], d["a"])
    stage_dst = np.where(d["auc_ab"] > 0.5, d["a"], d["b"])
    src = np.where(lit, src, stage_src)
    dst = np.where(lit, dst, stage_dst)
    d["eval_src"] = src
    d["eval_dst"] = dst
    d = d[lit | stage_only].copy()
    if d["eval_src"].isna().any() or d["eval_dst"].isna().any():
        raise RuntimeError("missing direction for an evaluated edge")
    return d


def status_row(eab: float, eba: float) -> tuple[str, float, float]:
    hi, lo = max(eab, eba), min(eab, eba)
    ratio = hi / lo if lo > 0 else np.inf
    if ratio < RATIO or abs(eab - eba) <= ABS_DELTA:
        return "undirected", ratio, abs(eab - eba)
    return ("correct" if eab > eba else "reverse"), ratio, abs(eab - eba)


def main() -> None:
    t0 = time.time()
    edges = build_edge_set()
    calls = pd.read_csv(CALLS)
    call_rows = []

    for method, g in calls.groupby("method", sort=True):
        sub = edges.merge(
            g[["edge_id", "E_ab", "E_ba"]], on="edge_id", how="inner",
            validate="one_to_one")
        if len(sub) != 41:
            raise RuntimeError(f"{method}: {len(sub)} edges, expected 41")
        flip = ~((sub["a"].astype(str) == sub["eval_src"].astype(str))
                 & (sub["b"].astype(str) == sub["eval_dst"].astype(str)))
        eab = np.where(flip, sub["E_ba"], sub["E_ab"]).astype(float)
        eba = np.where(flip, sub["E_ab"], sub["E_ba"]).astype(float)
        for i, row in enumerate(sub.itertuples(index=False)):
            st, ratio, delta = status_row(eab[i], eba[i])
            call_rows.append(dict(
                method=method, edge_id=int(row.edge_id),
                a=row.a, b=row.b, edge_set=row.edge_set,
                eval_src=row.eval_src, eval_dst=row.eval_dst,
                E_ab=float(eab[i]), E_ba=float(eba[i]),
                ratio=ratio, abs_diff=delta, status=st))
    all_calls = pd.DataFrame(call_rows)
    all_calls.to_csv(OUT_CALLS, index=False)

    score_rows = []
    for method, g in all_calls.groupby("method", sort=True):
        s = np.log((g["E_ab"].to_numpy(float) + EPS)
                   / (g["E_ba"].to_numpy(float) + EPS))
        vc = g["status"].value_counts()
        c = int(vc.get("correct", 0))
        r = int(vc.get("reverse", 0))
        u = int(vc.get("undirected", 0))
        lo, hi = boot_ci(s)
        score_rows.append(dict(
            method=method, n_edges=int(len(g)), auc=paired_auc(s),
            auc_lo=lo, auc_hi=hi, correct=c, reverse=r, undirected=u,
            precision=(c / (c + r)) if (c + r) else np.nan,
            coverage=(c + r) / len(g)))
    scores = pd.DataFrame(score_rows).sort_values("auc", ascending=False)
    scores.to_csv(OUT_SCORES, index=False)

    with open(LOG / "stage_augmented_eval.log", "w", encoding="utf-8") as fh:
        fh.write("edge set: 29 literature (T1+T2) + 12 stage-only "
                 "(stage_decisive, no literature direction)\n")
        fh.write("stage-only edges are a sensitivity set, not independent "
                 "lineage truth\n")
        fh.write(f"bootstrap: {N_BOOT} edge draws, seed {SEED}\n\n")
        fh.write(scores.to_string(index=False))
        fh.write("\n")
    print(scores.to_string(index=False))
    print(f"[stage_augmented_eval] wrote {OUT_CALLS} and {OUT_SCORES} "
          f"in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
