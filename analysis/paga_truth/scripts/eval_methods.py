#!/usr/bin/env python3
"""Re-score all velocity methods against the unified PAGA54 truth table.

Only the frozen direct E_ab/E_ba tables are read.  No velocity field is
recomputed and no method-specific truth is used.  Every method uses the same
status rule and the same edge set.

Primary: 29 curated known edges.  Edges without a curated direction are
excluded from scoring. Stage is an independent full-atlas sensitivity axis,
not truth.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PKG = HERE.parents[1]
TABLES = HERE / "tables"
INPUTS = HERE / "inputs"
LOGS = HERE / "logs"

TRUTH = TABLES / "edge_truth_54.csv"
BK = (PKG / "analysis/edge_protocol/tables/"
      "paga54_sub300_burstkin_nb2d_exact30_seed0.csv")
EXT = (PKG / "analysis/sub300_native/tables/"
       "paga54_native.csv")

EXTERNAL = [
    "scVelo_stochastic", "scVelo_deterministic", "scVelo_dynamical",
    "velocyto", "UniTVelo", "cell2fate", "TopicVelo",
]
METHODS = ["BurstKin_2935"] + EXTERNAL
ROLES = ["primary", "secondary", "excluded"]
STAGE_AGAINST = 0.65
DIR_RATIO = 1.3
DIR_ABS = 0.05


def load_truth() -> pd.DataFrame:
    truth = pd.read_csv(TRUTH)
    if len(truth) != 54:
        raise RuntimeError("truth table is not 54 rows")
    if truth["edge_id"].tolist() != list(range(1, 55)):
        raise RuntimeError("truth edge_id is not 1..54")
    counts = truth["role"].value_counts().to_dict()
    if counts != {"primary": 29, "excluded": 25}:
        raise RuntimeError(f"unexpected truth roles: {counts}")
    return truth


def load_method_frame(method: str, truth: pd.DataFrame):
    if method == "BurstKin_2935":
        d = pd.read_csv(BK)
        source = str(BK)
    else:
        ext = pd.read_csv(EXT)
        d = ext[ext["method"] == method].copy()
        source = str(EXT)
    d = d.sort_values("edge_id").reset_index(drop=True)
    if len(d) != 54:
        raise RuntimeError(f"{method}: expected 54 rows, got {len(d)}")
    if d["edge_id"].tolist() != list(range(1, 55)):
        raise RuntimeError(f"{method}: edge_id is not 1..54")
    if not (d[["a", "b"]].values == truth[["a", "b"]].values).all():
        raise RuntimeError(f"{method}: edge endpoints differ from truth")
    return d, source


def edge_status(eab: float, eba: float):
    if not (np.isfinite(eab) and np.isfinite(eba)):
        return np.nan, np.nan, False
    hi, lo = max(eab, eba), min(eab, eba)
    ratio = hi / lo if lo > 0 else np.inf
    directed = bool(ratio >= DIR_RATIO and abs(eab - eba) > DIR_ABS)
    return ratio, abs(eab - eba), directed


def build_calls(method: str, d: pd.DataFrame, truth: pd.DataFrame):
    rows = []
    for r, t in zip(d.itertuples(index=False), truth.itertuples(index=False)):
        ratio, abs_diff, directed = edge_status(float(r.E_ab),
                                                float(r.E_ba))
        if directed:
            src, dst = ((r.a, r.b) if r.E_ab > r.E_ba
                        else (r.b, r.a))
        else:
            src = dst = ""
        truth_edge = t.role in ("primary", "secondary")
        if truth_edge:
            if not np.isfinite(ratio):
                eval_status = "not_testable"
            elif not directed:
                eval_status = "undirected"
            elif (src, dst) == (t.truth_src, t.truth_dst):
                eval_status = "correct"
            else:
                eval_status = "reverse"
        else:
            eval_status = "not_scored" if np.isfinite(ratio) else "not_testable"

        stage_auc_method = np.nan
        stage_against_method = np.nan
        if truth_edge and directed and np.isfinite(t.stage_auc_oriented):
            if (src, dst) == (t.truth_src, t.truth_dst):
                stage_auc_method = float(t.stage_auc_oriented)
            else:
                stage_auc_method = 1.0 - float(t.stage_auc_oriented)
            stage_against_method = float(stage_auc_method >= STAGE_AGAINST)

        rows.append({
            "method": method,
            "edge_id": int(t.edge_id),
            "a": t.a,
            "b": t.b,
            "role": t.role,
            "truth_src": t.truth_src if truth_edge else "",
            "truth_dst": t.truth_dst if truth_edge else "",
            "E_ab": float(r.E_ab),
            "E_ba": float(r.E_ba),
            "ratio": ratio,
            "abs_diff": abs_diff,
            "directed": bool(directed),
            "orientation_src": src,
            "orientation_dst": dst,
            "eval_status": eval_status,
            "stage_decisive": bool(t.stage_decisive),
            "stage_auc_truth": (float(t.stage_auc_oriented)
                                if truth_edge else np.nan),
            "stage_against_truth": (float(t.stage_against)
                                    if truth_edge else np.nan),
            "stage_auc_method": stage_auc_method,
            "stage_against_method": stage_against_method,
        })
    return pd.DataFrame(rows)


def score_block(df: pd.DataFrame) -> dict:
    n = len(df)
    vc = df["eval_status"].value_counts()
    correct = int(vc.get("correct", 0))
    reverse = int(vc.get("reverse", 0))
    undirected = int(vc.get("undirected", 0))
    not_testable = int(vc.get("not_testable", 0))
    directed = correct + reverse
    return dict(
        n=n,
        correct=correct,
        reverse=reverse,
        undirected=undirected,
        directed=directed,
        not_testable=not_testable,
        precision=(correct / directed if directed else np.nan),
        coverage=(directed / n if n else np.nan),
    )


def stage_block(df: pd.DataFrame) -> dict:
    d = df[df["directed"]]
    against = int(d["stage_against_method"].fillna(0).sum())
    out = dict(
        directed=len(d),
        against=against,
        against_rate=(against / len(d) if len(d) else np.nan),
    )
    for name, mask in [
            ("decisive", df["stage_decisive"]),
            ("ambiguous", ~df["stage_decisive"])]:
        q = df[mask]
        out[f"{name}_n"] = len(q)
        out[f"{name}_correct"] = int((q["eval_status"] == "correct").sum())
        out[f"{name}_directed"] = int(q["directed"].sum())
    return out


def main() -> None:
    truth = load_truth()
    calls = []
    audit = []
    for method in METHODS:
        d, source = load_method_frame(method, truth)
        c = build_calls(method, d, truth)
        calls.append(c)
        audit.append(dict(
            method=method,
            source=source,
            n_rows=len(d),
            edge_order_match=bool(
                (d[["a", "b"]].values == truth[["a", "b"]].values).all()),
            n_nonfinite_E=int((~np.isfinite(d["E_ab"]) |
                               ~np.isfinite(d["E_ba"])).sum()),
        ))
    calls = pd.concat(calls, ignore_index=True)

    rows = []
    for method in METHODS:
        df = calls[calls["method"] == method]
        r = {"method": method}
        for prefix, mask in [
                ("T1", df["role"] == "primary"),
                ("T2", df["role"] == "secondary"),
                ("T1T2", df["role"].isin(["primary", "secondary"]))]:
            for k, v in score_block(df[mask]).items():
                r[f"{prefix}_{k}"] = v
        for prefix, mask in [
                ("T1", df["role"] == "primary"),
                ("T1T2", df["role"].isin(["primary", "secondary"]))]:
            for k, v in stage_block(df[mask]).items():
                r[f"{prefix}_stage_{k}"] = v
        rows.append(r)
    scores = pd.DataFrame(rows)

    # Hard check: the unified rule must reproduce the current direct T1 call.
    bk = scores.set_index("method").loc["BurstKin_2935"]
    got = (int(bk["T1_correct"]), int(bk["T1_reverse"]),
           int(bk["T1_undirected"]))
    if got != (22, 2, 5):
        raise RuntimeError(f"BurstKin 29-edge gate failed: {got} != (22,2,5)")

    calls.to_csv(TABLES / "paga54_unified_calls.csv", index=False)
    scores.to_csv(TABLES / "paga54_unified_scores.csv", index=False)
    calls[calls["role"] == "primary"].to_csv(
        TABLES / "paga54_t1_edges.csv", index=False)
    calls[calls["role"].isin(["primary", "secondary"])].to_csv(
        TABLES / "paga54_t1t2_edges.csv", index=False)
    calls[calls["role"] == "secondary"].to_csv(
        TABLES / "paga54_t2_edges.csv", index=False)
    calls[calls["role"] == "excluded"].to_csv(
        TABLES / "paga54_excluded_edges.csv", index=False)
    scores[[
        "method",
        "T1_stage_directed", "T1_stage_against",
        "T1_stage_against_rate",
        "T1_stage_decisive_n", "T1_stage_decisive_correct",
        "T1_stage_ambiguous_n", "T1_stage_ambiguous_correct",
        "T1T2_stage_directed", "T1T2_stage_against",
        "T1T2_stage_against_rate",
        "T1T2_stage_decisive_n", "T1T2_stage_decisive_correct",
        "T1T2_stage_ambiguous_n", "T1T2_stage_ambiguous_correct",
    ]].to_csv(TABLES / "paga54_stage_sensitivity.csv", index=False)
    pd.DataFrame(audit).to_csv(TABLES / "input_audit.csv", index=False)

    print("BurstKin T1 gate:", got, "OK")
    show = ["method", "T1_correct", "T1_reverse", "T1_undirected",
            "T1_precision", "T1T2_correct", "T1T2_reverse",
            "T1T2_undirected", "T1T2_precision"]
    print(scores[show].to_string(index=False))


if __name__ == "__main__":
    main()
