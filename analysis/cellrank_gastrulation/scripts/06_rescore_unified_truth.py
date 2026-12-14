#!/usr/bin/env python3
"""Step 06 (M4): re-score frozen CellRank calls against the unified truth.

The frozen per-edge table ``cellrank_edges.csv`` has two blocks per kernel:

* ``edge_set == "T1"``: 20 primary truth edges, already truth-oriented.  Its
  ``edge_id`` 1..20 is the T1 order, not the truth-table order, so this block
  is never joined to the truth table on ``edge_id``.  It is used only to
  reproduce the frozen T1 ``truth_status`` (300/300).
* ``edge_set == "PAGA54"``: all 54 PAGA edges, joined to
  ``edge_truth_54.csv`` on ``edge_id`` 1..54 after checking that ``a``/``b``
  match exactly.  For the 29 scored edges, ``E_ab``/``E_ba`` are swapped when
  the truth orientation is ``b -> a``.  The frozen ``truth_status`` /
  ``reference_status`` of this block is circular for BurstKin and is never
  used.

Status rule (identical to
``analysis/paga_truth/scripts/eval_methods.py``):
``directed`` iff ratio >= 1.3 and |E_ab - E_ba| > 0.05; on truth-oriented E,
``correct`` if E_ab > E_ba, ``reverse`` if E_ab < E_ba, otherwise
``undirected``.  Precision = C / (C + R); coverage = (C + R) / 29.

No CellRank kernel is rerun and no velocity field is recomputed.

Outputs
-------
results/tables/cellrank_unified_truth_scores.csv
results/tables/cellrank_unified_truth_calls.csv
results/tables/SupplementaryTable8_cellrank_M4.csv
logs/06_rescore_unified_truth.log
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PKG = HERE.parents[1]
TAB = HERE / "results/tables"
LOG = HERE / "logs"

EDGES = TAB / "cellrank_edges.csv"
TRUTH = PKG / "analysis/paga_truth/tables/edge_truth_54.csv"
DIRECT = PKG / "analysis/paga_truth/tables/paga54_unified_scores.csv"

OUT_SCORES = TAB / "cellrank_unified_truth_scores.csv"
OUT_CALLS = TAB / "cellrank_unified_truth_calls.csv"
OUT_SI = TAB / "SupplementaryTable8_cellrank_M4.csv"
OUT_LOG = LOG / "06_rescore_unified_truth.log"

DIR_RATIO = 1.3
DIR_ABS = 0.05
STAGE_AGAINST = 0.65
N_SCORED = 29
N_KERNELS = 15
N_EDGES_PER_KERNEL = 74
EXPECTED_ROLES = {"primary": 20, "secondary": 9, "excluded": 25}
SCORED_ROLES = ("primary", "secondary")


class Tee:
    """Print to stdout and append the same line to the step log."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, "w", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


def check(cond: bool, msg: str) -> None:
    """Abort the step on a failed gate."""
    if not cond:
        raise RuntimeError(f"GATE FAILED: {msg}")


def edge_status(eab: float, eba: float):
    """Frozen direction rule on truth-oriented E.

    Returns ``(status, ratio, abs_diff)`` with status in
    ``correct`` / ``reverse`` / ``undirected`` / ``not_testable``.
    """
    if not (np.isfinite(eab) and np.isfinite(eba)):
        return "not_testable", np.nan, np.nan
    hi, lo = max(eab, eba), min(eab, eba)
    ratio = hi / lo if lo > 0 else np.inf
    abs_diff = abs(eab - eba)
    if ratio < DIR_RATIO or abs_diff <= DIR_ABS:
        return "undirected", ratio, abs_diff
    return ("correct" if eab > eba else "reverse"), ratio, abs_diff


def fmt_counts(c: int, r: int, u: int) -> str:
    return f"{c}/{r}/{u}"


def main() -> None:
    tee = Tee(OUT_LOG)
    tee("command: python3 analysis/cellrank_gastrulation/scripts/"
        "06_rescore_unified_truth.py")
    tee("M4: unified-truth re-score of frozen CellRank calls "
        "(no kernel rerun)")

    # ------------------------------------------------------------------
    # Inputs and structural gates
    # ------------------------------------------------------------------
    edges = pd.read_csv(EDGES)
    truth = pd.read_csv(TRUTH)

    required = {"method", "arm", "kernel", "edge_set", "edge_id", "a", "b",
                "E_ab", "E_ba", "truth_status"}
    check(required <= set(edges.columns),
          "cellrank_edges.csv missing columns: "
          f"{sorted(required - set(edges.columns))}")
    check(len(truth) == 54, f"truth table has {len(truth)} rows, expected 54")
    check(truth["edge_id"].tolist() == list(range(1, 55)),
          "truth edge_id is not 1..54")
    roles = truth["role"].value_counts().to_dict()
    check(roles == EXPECTED_ROLES, f"unexpected truth roles: {roles}")

    scored_truth = truth[truth["role"].isin(SCORED_ROLES)]
    check(len(scored_truth) == N_SCORED,
          f"scored truth rows {len(scored_truth)} != {N_SCORED}")
    check(scored_truth["truth_src"].notna().all()
          and scored_truth["truth_dst"].notna().all(),
          "scored truth rows have missing truth_src/truth_dst")
    check(truth.loc[truth["role"] == "excluded", "truth_src"].isna().all(),
          "excluded truth rows unexpectedly carry a truth_src")

    kernels = edges[["method", "arm", "kernel"]].drop_duplicates()
    check(len(kernels) == N_KERNELS,
          f"expected {N_KERNELS} kernels, got {len(kernels)}")
    sizes = edges.groupby(["method", "arm", "kernel"], sort=False).size()
    check((sizes == N_EDGES_PER_KERNEL).all(),
          f"per-kernel row counts are not all {N_EDGES_PER_KERNEL}")
    check(set(edges["edge_set"]) == {"T1", "PAGA54"},
          f"unexpected edge_set values: {sorted(set(edges['edge_set']))}")
    block_sizes = (edges.groupby(["method", "arm", "kernel", "edge_set"])
                   .size().unstack(fill_value=0))
    check((block_sizes["T1"] == 20).all()
          and (block_sizes["PAGA54"] == 54).all(),
          "per-kernel T1/PAGA54 block sizes are not 20/54")
    id_ok = edges.groupby(
        ["method", "arm", "kernel", "edge_set"])["edge_id"].apply(
            lambda s: s.tolist() == list(range(1, len(s) + 1)))
    check(bool(id_ok.all()), "edge_id is not 1..n inside every kernel block")

    n_nonfinite = int((~np.isfinite(edges["E_ab"])
                       | ~np.isfinite(edges["E_ba"])).sum())
    check(n_nonfinite == 0,
          f"{n_nonfinite} non-finite E values in frozen table")
    tee(f"inputs: {len(edges)} frozen calls = {len(kernels)} kernels x "
        f"{N_EDGES_PER_KERNEL} edges; truth roles {roles}; "
        f"non-finite E = 0")

    # ------------------------------------------------------------------
    # T1 block: truth-oriented validation only (never joined on edge_id)
    # ------------------------------------------------------------------
    t1 = edges[edges["edge_set"] == "T1"].copy()
    primary = truth[truth["role"] == "primary"]
    primary_pairs = set(zip(primary["truth_src"], primary["truth_dst"]))
    check(len(primary_pairs) == 20,
          f"{len(primary_pairs)} primary truth pairs")
    t1_pairs = set(zip(t1["a"], t1["b"]))
    check(t1_pairs == primary_pairs,
          "T1 block (a, b) pairs are not exactly the primary truth "
          "(truth_src, truth_dst) pairs")
    t1["status_recomputed"] = [
        edge_status(eab, eba)[0]
        for eab, eba in zip(t1["E_ab"], t1["E_ba"])
    ]
    t1_repro = int((t1["status_recomputed"] == t1["truth_status"]).sum())
    check(t1_repro == 300,
          f"T1 frozen truth_status reproduction {t1_repro}/300")
    check(not (t1["status_recomputed"] == "not_testable").any(),
          "T1 validation produced not_testable calls")
    tee("T1 validation: 300/300 frozen truth_status reproduced; "
        "edge_id 1..20 is T1 order and is not joined to the truth table")

    # ------------------------------------------------------------------
    # PAGA54 block: join on edge_id 1..54 and check endpoints
    # ------------------------------------------------------------------
    paga = edges[edges["edge_set"] == "PAGA54"].copy()
    truth_cols = ["edge_id", "a", "b", "role", "truth_src", "truth_dst",
                  "stage_auc_oriented", "stage_decisive", "stage_against"]
    tt = truth[truth_cols].rename(columns={"a": "truth_a", "b": "truth_b"})
    paga = paga.merge(tt, on="edge_id", how="left", validate="many_to_one")
    check(len(paga) == 810, f"PAGA54 join produced {len(paga)} rows")
    check(paga["role"].notna().all(), "PAGA54 join left missing truth rows")
    a_mismatch = int((paga["a"] != paga["truth_a"]).sum())
    b_mismatch = int((paga["b"] != paga["truth_b"]).sum())
    check(a_mismatch == 0 and b_mismatch == 0,
          f"PAGA54 endpoint mismatch: a={a_mismatch}, b={b_mismatch}")
    paga = paga.drop(columns=["truth_a", "truth_b"])
    tee("PAGA54 join: edge_id 1..54 -> truth table; "
        "a/b mismatches 0/0")

    # ------------------------------------------------------------------
    # Truth-orient E for scored edges
    # ------------------------------------------------------------------
    oriented = []
    for row in paga.itertuples(index=False):
        if pd.isna(row.truth_src):
            oriented.append((row.E_ab, row.E_ba, False))
        elif (row.truth_src, row.truth_dst) == (row.a, row.b):
            oriented.append((row.E_ab, row.E_ba, False))
        elif (row.truth_src, row.truth_dst) == (row.b, row.a):
            oriented.append((row.E_ba, row.E_ab, True))
        else:
            raise RuntimeError(
                f"edge_id {row.edge_id} ({row.method}, {row.arm}): truth "
                f"orientation {(row.truth_src, row.truth_dst)} matches "
                f"neither a/b nor b/a")
    paga["E_ab_truth_oriented"] = [x[0] for x in oriented]
    paga["E_ba_truth_oriented"] = [x[1] for x in oriented]
    paga["truth_flip"] = [x[2] for x in oriented]

    flips = paga.groupby(["method", "arm"], sort=False)["truth_flip"].sum()
    check((flips == 12).all(),
          f"truth-orientation flips are not 12 per kernel: {flips.to_dict()}")
    tee("truth orientation: 12/29 scored edges stored b->a; "
        "E flipped for those (15 x 12 = 180 flips)")

    statuses, ratios, abs_diffs = [], [], []
    orientations = []
    for row in paga.itertuples(index=False):
        status, ratio, abs_diff = edge_status(
            row.E_ab_truth_oriented, row.E_ba_truth_oriented)
        statuses.append(status)
        ratios.append(ratio)
        abs_diffs.append(abs_diff)
        # Orientation is reported in real cell-type terms.  For a truth-flipped
        # edge, E_ab_truth_oriented is the b -> a value, so the raw (a, b)
        # labels would be inverted; derive the label from the truth instead.
        if row.role in SCORED_ROLES and status == "correct":
            src, dst = row.truth_src, row.truth_dst
        elif row.role in SCORED_ROLES and status == "reverse":
            src, dst = row.truth_dst, row.truth_src
        else:
            src = dst = ""
        orientations.append((src, dst))
    paga["ratio"] = ratios
    paga["abs_diff"] = abs_diffs
    paga["directed"] = [s in ("correct", "reverse") for s in statuses]
    paga["orientation_src"] = [x[0] for x in orientations]
    paga["orientation_dst"] = [x[1] for x in orientations]
    paga["score_status"] = [
        s if r in SCORED_ROLES else "not_scored"
        for s, r in zip(statuses, paga["role"])
    ]

    # Stage-order diagnostic (optional, same convention as eval_methods.py).
    stage_auc_method, stage_against_method = [], []
    for row in paga.itertuples(index=False):
        auc = np.nan
        against = np.nan
        if (row.role in SCORED_ROLES
                and row.score_status in ("correct", "reverse")
                and np.isfinite(row.stage_auc_oriented)):
            if (row.orientation_src, row.orientation_dst) == (
                    row.truth_src, row.truth_dst):
                auc = float(row.stage_auc_oriented)
            else:
                auc = 1.0 - float(row.stage_auc_oriented)
            against = float(auc >= STAGE_AGAINST)
        stage_auc_method.append(auc)
        stage_against_method.append(against)
    paga["stage_auc_method"] = stage_auc_method
    paga["stage_against_method"] = stage_against_method

    scored_calls = paga[paga["role"].isin(SCORED_ROLES)].copy()
    check(len(scored_calls) == N_KERNELS * N_SCORED,
          f"{len(scored_calls)} scored calls, expected "
          f"{N_KERNELS * N_SCORED}")
    check(not (scored_calls["score_status"] == "not_scored").any(),
          "scored block contains not_scored rows")
    check(not (scored_calls["score_status"] == "not_testable").any(),
          "scored block contains not_testable rows")

    # Orientation-label gate: recompute the frozen CellRank-vs-direct relation
    # from the truth-oriented labels.  This catches any inversion introduced by
    # the b -> a truth flips (the counts alone are insensitive to it).
    direct_directed = scored_calls["direct_directed"].to_numpy(dtype=bool)
    cr_directed = scored_calls["directed"].to_numpy(dtype=bool)
    same_label = (
        (scored_calls["orientation_src"].to_numpy()
         == scored_calls["direct_src"].to_numpy())
        & (scored_calls["orientation_dst"].to_numpy()
           == scored_calls["direct_dst"].to_numpy()))
    expected_rel = np.where(
        ~direct_directed & ~cr_directed, "both_undirected",
        np.where(direct_directed & ~cr_directed, "lost",
                 np.where(~direct_directed & cr_directed, "new",
                          np.where(same_label, "same", "opposite"))))
    frozen_rel = scored_calls["relation"].to_numpy()
    n_rel_bad = int((expected_rel != frozen_rel).sum())
    check(n_rel_bad == 0,
          f"{n_rel_bad} scored orientation labels disagree with the frozen "
          "CellRank-vs-direct relation")
    tee("orientation gate: truth-oriented labels reproduce the frozen "
        "CellRank-vs-direct relation for all "
        f"{len(scored_calls)} scored calls")

    # ------------------------------------------------------------------
    # Per-kernel counts
    # ------------------------------------------------------------------
    rows = []
    for (method, arm, kernel), d in scored_calls.groupby(
            ["method", "arm", "kernel"], sort=False):
        row = {"method": method, "arm": arm, "kernel": kernel}
        for prefix, mask in [
                ("T1", d["role"] == "primary"),
                ("T2", d["role"] == "secondary"),
                ("T1T2", d["role"].isin(SCORED_ROLES))]:
            vc = d.loc[mask, "score_status"].value_counts()
            c = int(vc.get("correct", 0))
            r = int(vc.get("reverse", 0))
            u = int(vc.get("undirected", 0))
            row[f"{prefix}_correct"] = c
            row[f"{prefix}_reverse"] = r
            row[f"{prefix}_undirected"] = u
        directed = (row["T1T2_correct"] + row["T1T2_reverse"])
        row["T1T2_precision"] = (
            row["T1T2_correct"] / directed if directed else np.nan)
        row["T1T2_coverage"] = directed / N_SCORED
        stage_directed = d[d["score_status"].isin(["correct", "reverse"])]
        against = int(stage_directed["stage_against_method"].fillna(0).sum())
        row["T1T2_stage_directed"] = len(stage_directed)
        row["T1T2_stage_against"] = against
        row["T1T2_stage_against_rate"] = (
            against / len(stage_directed) if len(stage_directed) else np.nan)
        rows.append(row)
    scores = pd.DataFrame(rows)
    check(len(scores) == N_KERNELS, f"scores has {len(scores)} rows")

    # ------------------------------------------------------------------
    # Hard gates
    # ------------------------------------------------------------------
    smap = {(r.method, r.arm): r for r in scores.itertuples(index=False)}

    bk_common = smap[("BurstKin", "common")]
    got = (int(bk_common.T1_correct), int(bk_common.T1_reverse),
           int(bk_common.T1_undirected))
    check(got == (15, 3, 2), f"BurstKin common T1 gate: {got} != (15,3,2)")

    got = (int(bk_common.T1T2_correct), int(bk_common.T1T2_reverse),
           int(bk_common.T1T2_undirected))
    check(got == (21, 3, 5),
          f"BurstKin common T1T2 gate: {got} != (21,3,5)")

    bk_native = smap[("BurstKin", "native")]
    got = (int(bk_native.T1T2_correct), int(bk_native.T1T2_reverse),
           int(bk_native.T1T2_undirected))
    check(got == (20, 3, 6),
          f"BurstKin native T1T2 gate: {got} != (20,3,6)")

    scv_det = smap[("scVelo_deterministic", "common")]
    got = (int(scv_det.T1T2_correct), int(scv_det.T1T2_reverse),
           int(scv_det.T1T2_undirected))
    check(got == (21, 1, 7),
          f"scVelo deterministic common T1T2 gate: {got} != (21,1,7)")

    # The T1 block and the PAGA54 primary rows must agree for every kernel.
    for (method, arm, kernel), g in t1.groupby(
            ["method", "arm", "kernel"], sort=False):
        vc = g["status_recomputed"].value_counts()
        t1_counts = (int(vc.get("correct", 0)),
                     int(vc.get("reverse", 0)),
                     int(vc.get("undirected", 0)))
        s = smap[(method, arm)]
        paga_counts = (int(s.T1_correct), int(s.T1_reverse),
                       int(s.T1_undirected))
        check(t1_counts == paga_counts,
              f"{method}/{arm}: T1 block {t1_counts} != PAGA54 primary "
              f"{paga_counts}")

    # Direct reference row from the frozen unified-truth table.
    direct = pd.read_csv(DIRECT)
    check("BurstKin_2935" in set(direct["method"]),
          "BurstKin_2935 is absent from the frozen direct unified table")
    drow = direct.set_index("method").loc["BurstKin_2935"]
    d_t1 = (int(drow["T1_correct"]), int(drow["T1_reverse"]),
            int(drow["T1_undirected"]))
    d_t1t2 = (int(drow["T1T2_correct"]), int(drow["T1T2_reverse"]),
              int(drow["T1T2_undirected"]))
    check(d_t1 == (15, 2, 3), f"direct BurstKin T1 gate: {d_t1} != (15,2,3)")
    check(d_t1t2 == (22, 2, 5),
          f"direct BurstKin T1T2 gate: {d_t1t2} != (22,2,5)")
    tee("gates: 15 kernels; 54 rows/kernel; a/b 0 mismatches; "
        "T1 300/300; BurstKin common T1 15/3/2; "
        "BurstKin common T1T2 21/3/5; "
        "BurstKin native T1T2 20/3/6; "
        "scVelo deterministic common T1T2 21/1/7; "
        f"direct BurstKin_2935 T1T2 {d_t1t2[0]}/{d_t1t2[1]}/{d_t1t2[2]}")

    # ------------------------------------------------------------------
    # Outputs
    # ------------------------------------------------------------------
    score_cols = [
        "method", "arm", "kernel",
        "T1_correct", "T1_reverse", "T1_undirected",
        "T2_correct", "T2_reverse", "T2_undirected",
        "T1T2_correct", "T1T2_reverse", "T1T2_undirected",
        "T1T2_precision", "T1T2_coverage",
        "T1T2_stage_directed", "T1T2_stage_against",
        "T1T2_stage_against_rate",
    ]
    scores = scores[score_cols]
    scores.to_csv(OUT_SCORES, index=False)

    call_cols = [
        "method", "arm", "kernel", "edge_id", "a", "b", "role",
        "truth_src", "truth_dst",
        "E_ab", "E_ba",
        "E_ab_truth_oriented", "E_ba_truth_oriented", "truth_flip",
        "ratio", "abs_diff", "directed",
        "orientation_src", "orientation_dst", "score_status",
        "stage_auc_oriented", "stage_auc_method", "stage_against_method",
    ]
    calls_out = scored_calls[call_cols].rename(
        columns={"E_ab": "E_ab_raw", "E_ba": "E_ba_raw"})
    calls_out.to_csv(OUT_CALLS, index=False)

    si = scores.merge(
        pd.read_csv(TAB / "cellrank_plan.csv")[
            ["method", "arm", "kernel", "graph_defined", "graph_proxy",
             "note"]],
        on=["method", "arm", "kernel"], how="left", validate="one_to_one")
    check(len(si) == N_KERNELS, f"SI merge has {len(si)} rows")
    si["claim_role"] = [
        "primary" if arm == "common"
        else ("proxy" if m == "cell2fate"
              else ("auxiliary" if m == "TopicVelo" else "sensitivity"))
        for m, arm in zip(si["method"], si["arm"])
    ]
    si = si[[
        "method", "arm", "kernel", "claim_role",
        "T1T2_correct", "T1T2_reverse", "T1T2_undirected",
        "T1T2_precision", "T1T2_coverage",
        "T1_correct", "T1_reverse", "T1_undirected",
        "T2_correct", "T2_reverse", "T2_undirected",
        "T1T2_stage_against", "T1T2_stage_against_rate",
        "graph_defined", "graph_proxy", "note",
    ]].copy()
    for col in ("T1T2_precision", "T1T2_coverage",
                "T1T2_stage_against_rate"):
        si[col] = si[col].round(6)
    si.to_csv(OUT_SI, index=False)

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    tee("")
    tee(f"{'method':<22}{'arm':<8}{'T1 C/R/U':<12}{'T2 C/R/U':<12}"
        f"{'T1T2 C/R/U':<14}{'prec':>7}{'cov':>8}{'stage_against':>15}")
    for r in scores.itertuples(index=False):
        t1t2 = fmt_counts(r.T1T2_correct, r.T1T2_reverse,
                          r.T1T2_undirected)
        tee(f"{r.method:<22}{r.arm:<8}"
            f"{fmt_counts(r.T1_correct, r.T1_reverse, r.T1_undirected):<12}"
            f"{fmt_counts(r.T2_correct, r.T2_reverse, r.T2_undirected):<12}"
            f"{t1t2:<14}"
            f"{r.T1T2_precision:>7.4f}{r.T1T2_coverage:>8.4f}"
            f"{r.T1T2_stage_against:>8}/{r.T1T2_stage_directed:<6}")
    tee("")
    tee(f"reference direct BurstKin_2935: T1 {d_t1[0]}/{d_t1[1]}/{d_t1[2]}; "
        f"T1T2 {d_t1t2[0]}/{d_t1t2[1]}/{d_t1t2[2]}; "
        f"precision {drow['T1T2_precision']:.4f}; "
        f"coverage {drow['T1T2_coverage']:.4f}")
    tee(f"wrote {OUT_SCORES} ({len(scores)} rows)")
    tee(f"wrote {OUT_CALLS} ({len(calls_out)} rows)")
    tee(f"wrote {OUT_SI} ({len(si)} rows)")
    tee("DONE")
    tee.close()


if __name__ == "__main__":
    main()
