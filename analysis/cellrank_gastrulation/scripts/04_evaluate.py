#!/usr/bin/env python3
"""Step 04: aggregate CellRank transition matrices and score direction edges.

Status rule (frozen):
  directed iff ratio >= 1.3 AND |E_ab - E_ba| > 0.05;
  correct if E_ab > E_ba, reverse if E_ab < E_ba, else undirected.
No max(E) >= 1 floor.

Outputs:
  results/tables/cellrank_edges.csv
  results/tables/cellrank_summary.csv
  results/tables/cellrank_vs_direct.csv
  results/tables/cellrank_common_vs_native.csv
  results/tables/cellrank_burstkin_vs_external.csv
  results/tables/direct_reproduction_check.csv
  results/tables/cellrank_run_diagnostics.csv (rebuilt from JSON)
  cache/E34_<method>_<arm>.npy, cache/M34_<method>_<arm>.npy
  logs/04_evaluate.log
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402


def relation_counts(df: pd.DataFrame) -> dict:
    vc = df["relation"].value_counts()
    return dict(
        same=int(vc.get("same", 0)),
        opposite=int(vc.get("opposite", 0)),
        lost=int(vc.get("lost", 0)),
        new=int(vc.get("new", 0)),
        both_undirected=int(vc.get("both_undirected", 0)),
        not_testable=int(vc.get("not_testable", 0)),
    )


def main():
    tee = C.Tee(C.LOG / "04_evaluate.log")
    tee("command: python3 scripts/04_evaluate.py")
    f = C.load_field()
    ncat = len(f["cats"])
    codes = f["codes"]
    frac = f["frac"]
    pos = f["pos"]
    stage_cats = list(pd.Categorical(f["stage"]).categories)
    stage_codes = pd.Categorical(f["stage"],
                                 categories=stage_cats).codes.astype(int)
    stage_auc = C.stage_auc_matrix(stage_codes, codes, ncat,
                                   len(stage_cats))
    t1 = pd.read_csv(C.T1_CSV)
    if "edge_id" not in t1.columns:
        t1["edge_id"] = np.arange(1, len(t1) + 1)
    plan = pd.read_csv(C.TAB / "cellrank_plan.csv")
    diag = pd.read_csv(C.TAB / "cellrank_run_diagnostics.csv")

    # ---- direct BurstKin -------------------------------------------------
    E_bk, _ = C.direct_burstkin_E()
    np.save(C.CACHE / "E34_direct_BurstKin.npy", E_bk)
    t1n = C.load_direct_t1()
    p54n = C.load_direct_paga()
    fig4 = pd.read_csv(C.FIG4_METHODS).set_index("method")

    def direct_t1_row(method, a, b, E_ab, E_ba):
        st = C.direction_status(E_ab, E_ba)
        src, dst = C.orientation_label(a, b, E_ab, E_ba)
        return dict(E_ab=float(E_ab), E_ba=float(E_ba), status=st,
                    directed=(st != "undirected"), src=src, dst=dst)

    direct_t1 = {}
    direct_paga = {}
    for m in C.METHODS:
        if m == "BurstKin":
            for r in t1.itertuples(index=False):
                i, j = pos[r.source], pos[r.target]
                direct_t1[(m, r.source, r.target)] = direct_t1_row(
                    m, r.source, r.target, E_bk[i, j], E_bk[j, i])
            ref_tmp = C.paga_reference(E_bk, f)
            for r in ref_tmp.itertuples(index=False):
                direct_paga[(m, r.a, r.b)] = direct_t1_row(
                    m, r.a, r.b, r.E_ab, r.E_ba)
        else:
            d = t1n[t1n.method == m]
            if len(d) != 20:
                raise RuntimeError(f"{m}: direct T1 rows {len(d)}")
            for r in d.itertuples(index=False):
                direct_t1[(m, r.source, r.target)] = direct_t1_row(
                    m, r.source, r.target, r.E_ab, r.E_ba)
            q = p54n[p54n.method == m]
            if len(q) != 54:
                raise RuntimeError(f"{m}: direct PAGA rows {len(q)}")
            for r in q.itertuples(index=False):
                direct_paga[(m, r.a, r.b)] = direct_t1_row(
                    m, r.a, r.b, r.E_ab, r.E_ba)

    # ---- PAGA reference --------------------------------------------------
    ref = C.paga_reference(E_bk, f)
    ref_defined = int((ref.source_status != "undirected").sum())
    if ref_defined != 44:
        raise RuntimeError(f"PAGA reference defined {ref_defined} != 44")
    ref_map = {}
    for r in ref.itertuples(index=False):
        ref_map[(r.a, r.b)] = r

    def reference_status(src, dst, directed, r):
        if r.source_status == "undirected":
            return "undefined"
        if not directed:
            return "undirected"
        return "correct" if (src, dst) == (r.source_src, r.source_dst) \
            else "reverse"

    # ---- score every kernel ---------------------------------------------
    edge_rows = []
    summary_rows = []
    diag_map = {(r.method, r.arm): r for r in diag.itertuples(index=False)}
    for _, prow in plan.iterrows():
        m, arm = prow["method"], prow["arm"]
        tag = f"{m}_{arm}"
        Tpath = C.CACHE / f"T_{tag}.npz"
        if not Tpath.exists():
            raise RuntimeError(f"missing transition matrix {Tpath}")
        import scipy.sparse as sp
        T = sp.load_npz(Tpath)
        M, E, zero_rows = C.aggregate_transition(T, codes, ncat, frac)
        np.save(C.CACHE / f"E34_{tag}.npy", E)
        np.save(C.CACHE / f"M34_{tag}.npy", M)
        if not np.isfinite(E).all():
            raise RuntimeError(f"{tag}: non-finite E")

        t1_status = []
        e6_status = []
        for r in t1.itertuples(index=False):
            a, b = r.source, r.target
            i, j = pos[a], pos[b]
            eab, eba = float(E[i, j]), float(E[j, i])
            st = C.direction_status(eab, eba)
            src, dst = C.orientation_label(a, b, eab, eba)
            d = direct_t1[(m, a, b)]
            rel = C.edge_relation(
                d["directed"], d["src"], d["dst"],
                st != "undirected", src, dst)
            is_early = (a, b) in C.EARLY_SIX
            edge_rows.append(dict(
                method=m, arm=arm, kernel=prow["kernel"],
                edge_set="T1", edge_id=int(r.edge_id),
                a=a, b=b, in_early_six=is_early,
                is_root=bool((a, b) == C.ROOT),
                E_ab=eab, E_ba=eba,
                ratio=C.direction_ratio(eab, eba),
                abs_diff=abs(eab - eba), directed=(st != "undirected"),
                status_ab=st, orientation_src=src, orientation_dst=dst,
                truth_status=st, reference_status="",
                against_stage_order=False, against_auc=np.nan,
                direct_directed=d["directed"],
                direct_src=d["src"], direct_dst=d["dst"],
                direct_status=d["status"],
                direct_correct=(d["status"] == "correct"),
                cellrank_correct=(st == "correct"),
                relation=rel,
            ))
            t1_status.append(st)
            if is_early:
                e6_status.append(st)

        p54_rows = []
        for key, rr in ref_map.items():
            a, b = key
            i, j = pos[a], pos[b]
            eab, eba = float(E[i, j]), float(E[j, i])
            st = C.direction_status(eab, eba)
            src, dst = C.orientation_label(a, b, eab, eba)
            ref_st = reference_status(src, dst, st != "undirected", rr)
            against, auc = (False, np.nan)
            if st != "undirected":
                against, auc = C.paga_against(src, dst, rr, stage_auc, f)
            d = direct_paga[(m, a, b)]
            d_ref_st = reference_status(
                d["src"], d["dst"], d["directed"], rr)
            rel = C.edge_relation(
                d["directed"], d["src"], d["dst"],
                st != "undirected", src, dst)
            row = dict(
                method=m, arm=arm, kernel=prow["kernel"],
                edge_set="PAGA54", edge_id=int(rr.edge_id),
                a=a, b=b, in_early_six=bool((a, b) in C.EARLY_SIX),
                is_root=bool((a, b) == C.ROOT),
                E_ab=eab, E_ba=eba,
                ratio=C.direction_ratio(eab, eba),
                abs_diff=abs(eab - eba), directed=(st != "undirected"),
                status_ab=st, orientation_src=src, orientation_dst=dst,
                truth_status=ref_st, reference_status=ref_st,
                against_stage_order=bool(against), against_auc=float(auc),
                direct_directed=d["directed"],
                direct_src=d["src"], direct_dst=d["dst"],
                direct_status=d["status"],
                direct_correct=(d_ref_st == "correct"),
                cellrank_correct=(ref_st == "correct"),
                relation=rel,
            )
            p54_rows.append(row)
            edge_rows.append(row)

        t1vc = pd.Series(t1_status).value_counts()
        e6vc = pd.Series(e6_status).value_counts()
        p54df = pd.DataFrame(p54_rows)
        rvc = p54df["reference_status"].value_counts()
        directed54 = int((p54df.status_ab != "undirected").sum())
        against54 = int(p54df.against_stage_order.sum())
        root_status = ""
        for row in edge_rows:
            if row["method"] == m and row["arm"] == arm and \
                    row["edge_set"] == "T1" and row["is_root"]:
                root_status = row["truth_status"]
                break
        drow = diag_map.get((m, arm))
        summary_rows.append(dict(
            method=m, arm=arm, kernel=prow["kernel"],
            n_cells=35605, n_genes=int(prow["n_genes"]),
            graph_kind=prow["graph_kind"],
            graph_defined=bool(prow["graph_defined"]),
            graph_proxy=bool(prow["graph_proxy"]),
            ms_source=prow["ms_source"], ms_defined=bool(prow["ms_defined"]),
            velocity_source=prow["velocity_source"],
            mask_kind=prow["mask_kind"],
            T1_correct=int(t1vc.get("correct", 0)),
            T1_reverse=int(t1vc.get("reverse", 0)),
            T1_undirected=int(t1vc.get("undirected", 0)),
            T1_directed=int(t1vc.get("correct", 0) + t1vc.get("reverse", 0)),
            early6_correct=int(e6vc.get("correct", 0)),
            early6_reverse=int(e6vc.get("reverse", 0)),
            early6_undirected=int(e6vc.get("undirected", 0)),
            root_status=root_status,
            paga54_directed=directed54,
            paga54_undirected=int(54 - directed54),
            paga54_ref_correct=int(rvc.get("correct", 0)),
            paga54_ref_reverse=int(rvc.get("reverse", 0)),
            paga54_ref_undirected=int(rvc.get("undirected", 0)),
            paga54_ref_undefined=int(rvc.get("undefined", 0)),
            paga54_against=against54,
            paga54_against_fraction=(against54 / directed54
                                     if directed54 else np.nan),
            softmax_scale=(np.nan if drow is None or
                           pd.isna(drow.softmax_scale) else
                           float(drow.softmax_scale)),
            transition_nnz=int(drow.transition_nnz),
            rowsum_maxdev=float(drow.rowsum_maxdev),
            zero_rows=int(drow.zero_rows),
            runtime_s=float(drow.runtime_s),
            note=prow["note"] if isinstance(prow["note"], str) else "",
        ))
        tee(f"{tag}: T1 {summary_rows[-1]['T1_correct']}/"
            f"{summary_rows[-1]['T1_reverse']}/"
            f"{summary_rows[-1]['T1_undirected']}; "
            f"early6 {summary_rows[-1]['early6_correct']}/6; "
            f"PAGA54 {directed54} directed, {against54} against, "
            f"ref C/R/U/U {int(rvc.get('correct', 0))}/"
            f"{int(rvc.get('reverse', 0))}/{int(rvc.get('undirected', 0))}/"
            f"{int(rvc.get('undefined', 0))}")

    edges = pd.DataFrame(edge_rows)
    summary = pd.DataFrame(summary_rows)
    edges.to_csv(C.TAB / "cellrank_edges.csv", index=False)
    summary.to_csv(C.TAB / "cellrank_summary.csv", index=False)

    # ---- CellRank vs direct ---------------------------------------------
    rows = []
    for _, s in summary.iterrows():
        m, arm = s.method, s.arm
        sub = edges[(edges.method == m) & (edges.arm == arm)]
        for eset in ["T1", "early6", "PAGA54"]:
            if eset == "PAGA54":
                d = sub[sub.edge_set == "PAGA54"]
                n_edges = 54
            else:
                d = sub[sub.edge_set == "T1"]
                if eset == "early6":
                    d = d[d.in_early_six]
                n_edges = 6 if eset == "early6" else 20
            rc = relation_counts(d)
            rows.append(dict(
                method=m, arm=arm, edge_set=eset, n_edges=n_edges,
                direct_directed=int(d.direct_directed.sum()),
                cellrank_directed=int(d.directed.sum()),
                direct_correct=int(d.direct_correct.sum()),
                cellrank_correct=int(d.cellrank_correct.sum()),
                delta_correct=int(d.cellrank_correct.sum()
                                  - d.direct_correct.sum()),
                **{f"rel_{k}": v for k, v in rc.items()},
            ))
    cellrank_vs_direct = pd.DataFrame(rows)
    cellrank_vs_direct.to_csv(C.TAB / "cellrank_vs_direct.csv", index=False)

    # ---- BurstKin vs external (same arm) --------------------------------
    rows = []
    for _, s in summary.iterrows():
        m, arm = s.method, s.arm
        if m == "BurstKin":
            continue
        bk = edges[(edges.method == "BurstKin") & (edges.arm == arm)]
        ext = edges[(edges.method == m) & (edges.arm == arm)]
        for eset in ["T1", "early6", "PAGA54"]:
            if eset == "PAGA54":
                b = bk[bk.edge_set == "PAGA54"]
                e = ext[ext.edge_set == "PAGA54"]
                n_edges = 54
            else:
                b = bk[bk.edge_set == "T1"]
                e = ext[ext.edge_set == "T1"]
                if eset == "early6":
                    b = b[b.in_early_six]
                    e = e[e.in_early_six]
                n_edges = 6 if eset == "early6" else 20
            key = ["edge_set", "edge_id"]
            b = b.set_index(key)
            e = e.set_index(key)
            common_idx = b.index.intersection(e.index)
            b = b.loc[common_idx]
            e = e.loc[common_idx]
            rels = [C.edge_relation(
                bool(rb.directed), str(rb.orientation_src),
                str(rb.orientation_dst), bool(re.directed),
                str(re.orientation_src), str(re.orientation_dst))
                for rb, re in zip(b.itertuples(), e.itertuples())]
            vc = pd.Series(rels).value_counts()
            rows.append(dict(
                method=m, arm=arm, edge_set=eset, n_edges=n_edges,
                burstkin_directed=int(b.directed.sum()),
                external_directed=int(e.directed.sum()),
                burstkin_correct=int(b.cellrank_correct.sum()),
                external_correct=int(e.cellrank_correct.sum()),
                delta_correct=int(e.cellrank_correct.sum()
                                  - b.cellrank_correct.sum()),
                same=int(vc.get("same", 0)),
                opposite=int(vc.get("opposite", 0)),
                lost=int(vc.get("lost", 0)),
                new=int(vc.get("new", 0)),
                both_undirected=int(vc.get("both_undirected", 0)),
                not_testable=int(vc.get("not_testable", 0)),
            ))
    pd.DataFrame(rows).to_csv(
        C.TAB / "cellrank_burstkin_vs_external.csv", index=False)

    # ---- common vs native ------------------------------------------------
    rows = []
    for m in C.V_METHODS:
        c = edges[(edges.method == m) & (edges.arm == "common")]
        n = edges[(edges.method == m) & (edges.arm == "native")]
        s = summary[summary.method == m].set_index("arm")
        for eset in ["T1", "early6", "PAGA54"]:
            if eset == "PAGA54":
                cc = c[c.edge_set == "PAGA54"]
                nn = n[n.edge_set == "PAGA54"]
                n_edges = 54
            else:
                cc = c[c.edge_set == "T1"]
                nn = n[n.edge_set == "T1"]
                if eset == "early6":
                    cc = cc[cc.in_early_six]
                    nn = nn[nn.in_early_six]
                n_edges = 6 if eset == "early6" else 20
            key = ["edge_set", "edge_id"]
            cc = cc.set_index(key).loc[
                cc.set_index(key).index.intersection(
                    nn.set_index(key).index)]
            nn = nn.set_index(key).loc[cc.index]
            rels = [C.edge_relation(
                bool(rc.directed), str(rc.orientation_src),
                str(rc.orientation_dst), bool(rn.directed),
                str(rn.orientation_src), str(rn.orientation_dst))
                for rc, rn in zip(cc.itertuples(), nn.itertuples())]
            vc = pd.Series(rels).value_counts()
            rows.append(dict(
                method=m, edge_set=eset, n_edges=n_edges,
                common_directed=int(cc.directed.sum()),
                native_directed=int(nn.directed.sum()),
                common_correct=int(cc.cellrank_correct.sum()),
                native_correct=int(nn.cellrank_correct.sum()),
                delta_native_minus_common=int(
                    nn.cellrank_correct.sum() - cc.cellrank_correct.sum()),
                same=int(vc.get("same", 0)),
                opposite=int(vc.get("opposite", 0)),
                lost=int(vc.get("lost", 0)),
                new=int(vc.get("new", 0)),
                both_undirected=int(vc.get("both_undirected", 0)),
                not_testable=int(vc.get("not_testable", 0)),
                native_graph_defined=bool(
                    s.loc["native", "graph_defined"]),
                native_graph_proxy=bool(s.loc["native", "graph_proxy"]),
                common_ms=s.loc["common", "ms_source"],
                native_ms=s.loc["native", "ms_source"],
            ))
    pd.DataFrame(rows).to_csv(
        C.TAB / "cellrank_common_vs_native.csv", index=False)

    # ---- direct reproduction check --------------------------------------
    rows = []
    bk_direct_status = [direct_t1[("BurstKin", r.source, r.target)]["status"]
                        for r in t1.itertuples(index=False)]
    dvc = pd.Series(bk_direct_status).value_counts()
    bk_c = int(dvc.get("correct", 0))
    bk_r = int(dvc.get("reverse", 0))
    bk_u = int(dvc.get("undirected", 0))
    rows.append(dict(item="BurstKin_direct_T1", check="15/2/3",
                     observed=f"{bk_c}/{bk_r}/{bk_u}",
                     pass_=bool((bk_c, bk_r, bk_u) == (15, 2, 3))))
    # Direct BurstKin PAGA / against
    bk_p54 = []
    for key, rr in ref_map.items():
        d = direct_paga[("BurstKin", key[0], key[1])]
        against = False
        if d["directed"]:
            against, _ = C.paga_against(d["src"], d["dst"], rr,
                                        stage_auc, f)
        bk_p54.append(dict(directed=d["directed"], against=against))
    bk54 = pd.DataFrame(bk_p54)
    rows.append(dict(item="BurstKin_direct_PAGA54_directed", check="44",
                     observed=str(int(bk54.directed.sum())),
                     pass_=bool(int(bk54.directed.sum()) == 44)))
    rows.append(dict(item="BurstKin_direct_PAGA54_against", check="6",
                     observed=str(int((bk54.directed
                                       & bk54.against).sum())),
                     pass_=bool(int((bk54.directed
                                     & bk54.against).sum()) == 6)))
    for m in C.EXTERNAL_V + ["TopicVelo"]:
        d = t1n[t1n.method == m]
        vc = d.status_new.value_counts()
        q = p54n[p54n.method == m]
        qd = int((q.status_new != "undirected").sum())
        qa = int(((q.status_new != "undirected")
                  & (q.against_stage_order.astype(bool))).sum())
        r = fig4.loc[m]
        ok = (int(vc.get("correct", 0)) == int(r.T1_correct)
              and int(vc.get("reverse", 0)) == int(r.T1_reverse)
              and int(vc.get("undirected", 0)) == int(r.T1_undirected)
              and qd == int(r.paga54_directed)
              and qa == int(r.paga54_against))
        rows.append(dict(
            item=f"{m}_direct_vs_fig4", check=(
                f"T1 {r.T1_correct}/{r.T1_reverse}/{r.T1_undirected}; "
                f"PAGA {r.paga54_directed}/{r.paga54_against}"),
            observed=(f"T1 {int(vc.get('correct', 0))}/"
                      f"{int(vc.get('reverse', 0))}/"
                      f"{int(vc.get('undirected', 0))}; "
                      f"PAGA {qd}/{qa}"),
            pass_=bool(ok)))
    rep = pd.DataFrame(rows)
    rep.to_csv(C.TAB / "direct_reproduction_check.csv", index=False)
    if not rep.pass_.all():
        raise RuntimeError("direct reproduction check failed")
    tee("direct reproduction check passed")
    tee(f"wrote {C.TAB / 'cellrank_edges.csv'} ({len(edges)} rows)")
    tee(f"wrote {C.TAB / 'cellrank_summary.csv'} ({len(summary)} rows)")
    tee(f"wrote {C.TAB / 'cellrank_vs_direct.csv'}")
    tee(f"wrote {C.TAB / 'cellrank_common_vs_native.csv'}")
    tee(f"wrote {C.TAB / 'cellrank_burstkin_vs_external.csv'}")
    tee("DONE")
    tee.close()


if __name__ == "__main__":
    main()
