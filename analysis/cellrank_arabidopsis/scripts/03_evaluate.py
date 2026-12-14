#!/usr/bin/env python3
"""Step 03: aggregate CellRank transition matrices and score direction edges.

Status rule (frozen):
  directed iff ratio >= 1.3 AND |E_ab - E_ba| > 0.05;
  correct if E_ab > E_ba, reverse if E_ab < E_ba, otherwise undirected.
No max(E) >= 1 floor.

Edge sets:
  QC        5 cell-type QC-niche -> target edges
  MEM18     18 state group|zone edges (15 primary + 3 sensitivity)
  MEM15     the 15 primary MEM edges

Outputs:
  results/tables/cellrank_qc.csv
  results/tables/cellrank_mem18.csv
  results/tables/cellrank_summary.csv
  results/tables/cellrank_vs_direct.csv
  results/tables/cellrank_common_vs_native.csv
  results/tables/cellrank_burstkin_vs_external.csv
  results/tables/topicvelo_positive_control.csv
  results/tables/run_diagnostics.csv (rebuilt from per-kernel JSON)
  cache/E16_<tag>.npy, cache/M16_<tag>.npy,
  cache/E33_<tag>.npy, cache/M33_<tag>.npy
  logs/03_evaluate.log
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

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


def direct_qc_cell_scale(G, cell_labels: pd.DataFrame, qc: np.ndarray):
    """Per-source-cell QC score (CellRank aggregation scale)."""
    G = sp.csr_matrix(G, dtype=np.float64)
    rs = np.asarray(G.sum(1)).ravel()
    rs[rs == 0] = 1.0
    Gn = sp.diags(1.0 / rs) @ G
    n = G.shape[0]
    ct = cell_labels["cell_type"].astype(str).values
    f_qc = len(qc) / n
    rows = []
    for t in C.QC_TARGETS:
        idx = np.where(ct == t)[0]
        f_t = len(idx) / n
        e_qt = (float(Gn[qc][:, idx].sum()) / len(qc)) / f_t
        e_tq = (float(Gn[idx][:, qc].sum()) / len(idx)) / f_qc
        rows.append(dict(target=t, E_qt=e_qt, E_tq=e_tq,
                         ratio=C.direction_ratio(e_qt, e_tq),
                         status=C.direction_status(e_qt, e_tq)))
    return pd.DataFrame(rows)


def main():
    tee = C.Tee(C.LOG / "03_evaluate.log")
    tee("command: python3 scripts/03_evaluate.py")
    f = C.load_field()
    cell_labels, state_labels, obs = C.load_annotations(f["cells"])
    qcl = C.qc_classes(cell_labels)
    ml = C.mem_labels(state_labels, obs)
    plan = pd.read_csv(C.TAB / "cellrank_plan.csv")
    qc_ref, mem_ref, mem_sum = C.load_direct_tables()

    # expected direction (source  target) for every edge
    # QC: QC niche  target ; MEM: group|z1  group|z2
    # ---- direct reference maps -----------------------------------------
    direct_qc = {}
    for m in C.METHODS:
        sub = qc_ref[qc_ref.method == m].set_index("target")
        for t in C.QC_TARGETS:
            r = sub.loc[t]
            st = str(r.status)
            directed = st != "undirected"
            src, dst = (C.QC_SOURCE, t) if st == "correct" else \
                ((t, C.QC_SOURCE) if st == "reverse" else ("", ""))
            direct_qc[(m, t)] = dict(
                status=st, directed=directed, src=src, dst=dst,
                E_qt=float(r.E_qt), E_tq=float(r.E_tq))
    direct_mem = {}
    for m in C.METHODS:
        sub = mem_ref[mem_ref.method == m].set_index(["group", "edge"])
        for k, (g, z1, z2, primary) in enumerate(C.MEM_EDGES):
            r = sub.loc[(g, f"{z1}->{z2}")]
            st = str(r.status)
            a, b = f"{g}|{z1}", f"{g}|{z2}"
            directed = st != "undirected"
            src, dst = ((a, b) if st == "correct" else
                        ((b, a) if st == "reverse" else ("", "")))
            direct_mem[(m, k)] = dict(
                status=st, directed=directed, src=src, dst=dst,
                E_ab=float(r.E_ab), E_ba=float(r.E_ba))
    # TopicVelo_TM direct rows (positive control)
    direct_tm = {}
    for k, (g, z1, z2, primary) in enumerate(C.MEM_EDGES):
        r = mem_ref[(mem_ref.method == "TopicVelo_TM")
                    & (mem_ref.group == g)
                    & (mem_ref.edge == f"{z1}->{z2}")].iloc[0]
        direct_tm[k] = dict(status=str(r.status), E_ab=float(r.E_ab),
                            E_ba=float(r.E_ba))

    # direct QC on the CellRank scale (scale sensitivity)
    qc_cell_scale = {}
    qc_cell_direct_rows = []
    for m in C.METHODS:
        if m == "TopicVelo":
            G = sp.load_npz(C.CACHE / "T_topicvelo_input.npz").tocsr()
        elif m == "BurstKin":
            G = C.field_graph(f["z"])
        elif m.startswith("scVelo_"):
            mode = m.split("scVelo_")[1]
            G = sp.load_npz(C.CACHE / f"direct_scvelo_{mode}_graph.npz")
        else:
            G = C.npz_graph(C.EXT_NPZ[m])
        d = direct_qc_cell_scale(G, cell_labels, qcl["qc"])
        for r in d.itertuples(index=False):
            qc_cell_scale[(m, r.target)] = str(r.status)
            qc_cell_direct_rows.append(dict(
                method=m, target=r.target, E_qt_cell_scale=r.E_qt,
                E_tq_cell_scale=r.E_tq, ratio_cell_scale=r.ratio,
                status_cell_scale=r.status,
                status_fig5_scale=direct_qc[(m, r.target)]["status"]))

    # The Fig5 QC score uses total transition mass; CellRank uses
    # per-source-cell mass.  Record the direct QC under both scales.
    qcs = pd.DataFrame(qc_cell_direct_rows)
    qcs.to_csv(C.TAB / "direct_qc_scale_check.csv", index=False)
    tee("direct QC cell-scale status counts: " +
        str(qcs.status_cell_scale.value_counts().to_dict()))

    # ---- score every kernel --------------------------------------------
    qc_rows, mem_rows, summary_rows = [], [], []
    diag_from_json = []
    for _, prow in plan.iterrows():
        m, arm = prow["method"], prow["arm"]
        tag = f"{m}_{arm}"
        tpath = C.CACHE / f"T_{tag}.npz"
        if not tpath.exists():
            raise RuntimeError(f"missing transition matrix {tpath}")
        T = sp.load_npz(tpath)
        M16, E16, zr16 = C.aggregate_transition(
            T, qcl["codes"], len(qcl["cats"]), qcl["frac"])
        M33, E33, zr33 = C.aggregate_transition(
            T, ml["codes"], len(ml["cats"]), ml["frac"])
        np.save(C.CACHE / f"E16_{tag}.npy", E16)
        np.save(C.CACHE / f"M16_{tag}.npy", M16)
        np.save(C.CACHE / f"E33_{tag}.npy", E33)
        np.save(C.CACHE / f"M33_{tag}.npy", M33)
        if not (np.isfinite(E16).all() and np.isfinite(E33).all()):
            raise RuntimeError(f"{tag}: non-finite E")
        meta = C.load_json(C.CACHE / f"cellrank_run_{tag}.json")
        diag_from_json.append(meta)

        # ---- QC -----------------------------------------------------
        qstat = []
        i_qc = qcl["pos"][C.QC_SOURCE]
        for t in C.QC_TARGETS:
            i_t = qcl["pos"][t]
            e_qt, e_tq = float(E16[i_qc, i_t]), float(E16[i_t, i_qc])
            st = C.direction_status(e_qt, e_tq)
            src, dst = C.orientation_label(C.QC_SOURCE, t, e_qt, e_tq)
            d = direct_qc[(m, t)]
            rel = C.edge_relation(d["directed"], d["src"], d["dst"],
                                  st != "undirected", src, dst)
            qc_rows.append(dict(
                method=m, arm=arm, kernel=prow["kernel"],
                edge_id=C.QC_TARGETS.index(t) + 1, target=t,
                n_source=len(qcl["qc"]),
                n_target=int((qcl["ct"] == t).sum()),
                E_qt=e_qt, E_tq=e_tq,
                ratio=C.direction_ratio(e_qt, e_tq),
                abs_diff=abs(e_qt - e_tq), directed=(st != "undirected"),
                status=st, orientation_src=src, orientation_dst=dst,
                direct_status=d["status"], direct_directed=d["directed"],
                direct_src=d["src"], direct_dst=d["dst"],
                direct_E_qt=d["E_qt"], direct_E_tq=d["E_tq"],
                direct_status_cell_scale=qc_cell_scale[(m, t)],
                relation=rel,
                cellrank_correct=(st == "correct"),
                direct_correct=(d["status"] == "correct"),
            ))
            qstat.append(st)

        # ---- MEM18 --------------------------------------------------
        mstat = []
        for k, (g, z1, z2, primary) in enumerate(C.MEM_EDGES):
            a, b = f"{g}|{z1}", f"{g}|{z2}"
            if a not in ml["pos"] or b not in ml["pos"]:
                st = "not_testable"
                eab = eba = np.nan
                src, dst = "", ""
            else:
                ia, ib = ml["pos"][a], ml["pos"][b]
                eab, eba = float(E33[ia, ib]), float(E33[ib, ia])
                st = C.direction_status(eab, eba)
                src, dst = C.orientation_label(a, b, eab, eba)
            d = direct_mem[(m, k)]
            rel = C.edge_relation(d["directed"], d["src"], d["dst"],
                                  st != "undirected", src, dst)
            mem_rows.append(dict(
                method=m, arm=arm, kernel=prow["kernel"],
                edge_id=k + 1, group=g, edge=f"{z1}->{z2}",
                primary=bool(primary),
                n_a=int((ml["labels"] == a).sum()),
                n_b=int((ml["labels"] == b).sum()),
                E_ab=eab, E_ba=eba,
                ratio=C.direction_ratio(eab, eba),
                abs_diff=abs(eab - eba), directed=(st != "undirected"),
                status=st, orientation_src=src, orientation_dst=dst,
                direct_status=d["status"], direct_directed=d["directed"],
                direct_src=d["src"], direct_dst=d["dst"],
                direct_E_ab=d["E_ab"], direct_E_ba=d["E_ba"],
                relation=rel,
                cellrank_correct=(st == "correct"),
                direct_correct=(d["status"] == "correct"),
            ))
            mstat.append(st)

        qvc = pd.Series(qstat).value_counts()
        mvc = pd.Series(mstat).value_counts()
        sub = pd.DataFrame(mem_rows[-18:])
        pvc = sub[sub.primary].status.value_counts()
        summary_rows.append(dict(
            method=m, arm=arm, kernel=prow["kernel"],
            n_cells=C.N_CELLS, n_genes=int(prow["n_genes"]),
            graph_kind=prow["graph_kind"],
            graph_defined=bool(prow["graph_defined"]),
            graph_proxy=bool(prow["graph_proxy"]),
            graph_nnz=int(meta["graph_nnz"]),
            ms_source=prow["ms_source"], ms_defined=bool(prow["ms_defined"]),
            velocity_source=prow["velocity_source"],
            mask_kind=prow["mask_kind"],
            qc_correct=int(qvc.get("correct", 0)),
            qc_reverse=int(qvc.get("reverse", 0)),
            qc_undirected=int(qvc.get("undirected", 0)),
            qc_not_testable=int(qvc.get("not_testable", 0)),
            mem18_correct=int(mvc.get("correct", 0)),
            mem18_reverse=int(mvc.get("reverse", 0)),
            mem18_undirected=int(mvc.get("undirected", 0)),
            mem18_not_testable=int(mvc.get("not_testable", 0)),
            mem15_correct=int(pvc.get("correct", 0)),
            mem15_reverse=int(pvc.get("reverse", 0)),
            mem15_undirected=int(pvc.get("undirected", 0)),
            softmax_scale=(np.nan if meta["softmax_scale"] is None
                           else float(meta["softmax_scale"])),
            transition_nnz=int(meta["transition_nnz"]),
            rowsum_maxdev=float(meta["rowsum_maxdev"]),
            zero_rows=int(meta["zero_rows"]),
            agg_zero_rows_E16=int(zr16), agg_zero_rows_E33=int(zr33),
            runtime_s=float(meta["runtime_s"]),
            note=meta.get("note", ""),
        ))
        tee(f"{tag}: QC C/R/U {summary_rows[-1]['qc_correct']}/"
            f"{summary_rows[-1]['qc_reverse']}/"
            f"{summary_rows[-1]['qc_undirected']}; "
            f"MEM18 {summary_rows[-1]['mem18_correct']}/"
            f"{summary_rows[-1]['mem18_reverse']}/"
            f"{summary_rows[-1]['mem18_undirected']}; "
            f"MEM15 {summary_rows[-1]['mem15_correct']}/"
            f"{summary_rows[-1]['mem15_reverse']}/"
            f"{summary_rows[-1]['mem15_undirected']}")

    qc_df = pd.DataFrame(qc_rows)
    mem_df = pd.DataFrame(mem_rows)
    summary = pd.DataFrame(summary_rows)
    qc_df.to_csv(C.TAB / "cellrank_qc.csv", index=False)
    mem_df.to_csv(C.TAB / "cellrank_mem18.csv", index=False)
    summary.to_csv(C.TAB / "cellrank_summary.csv", index=False)
    pd.DataFrame(diag_from_json).to_csv(C.TAB / "run_diagnostics.csv",
                                        index=False)

    # ---- CellRank vs direct --------------------------------------------
    rows = []
    for _, s in summary.iterrows():
        m, arm = s.method, s.arm
        q = qc_df[(qc_df.method == m) & (qc_df.arm == arm)]
        mm = mem_df[(mem_df.method == m) & (mem_df.arm == arm)]
        for eset, d in [("QC", q), ("MEM18", mm),
                        ("MEM15", mm[mm.primary])]:
            rc = relation_counts(d)
            rows.append(dict(
                method=m, arm=arm, edge_set=eset, n_edges=len(d),
                direct_directed=int(d.direct_directed.sum()),
                cellrank_directed=int(d.directed.sum()),
                direct_correct=int(d.direct_correct.sum()),
                cellrank_correct=int(d.cellrank_correct.sum()),
                delta_correct=int(d.cellrank_correct.sum()
                                  - d.direct_correct.sum()),
                **{f"rel_{k}": v for k, v in rc.items()},
            ))
    vd = pd.DataFrame(rows)
    vd.to_csv(C.TAB / "cellrank_vs_direct.csv", index=False)

    # ---- BurstKin vs external (same arm) -------------------------------
    rows = []
    for _, s in summary.iterrows():
        m, arm = s.method, s.arm
        if m == "BurstKin":
            continue
        bk_q = qc_df[(qc_df.method == "BurstKin") & (qc_df.arm == arm)]
        ex_q = qc_df[(qc_df.method == m) & (qc_df.arm == arm)]
        bk_m = mem_df[(mem_df.method == "BurstKin") & (mem_df.arm == arm)]
        ex_m = mem_df[(mem_df.method == m) & (mem_df.arm == arm)]
        for eset, b, e in [("QC", bk_q, ex_q), ("MEM18", bk_m, ex_m),
                           ("MEM15", bk_m[bk_m.primary], ex_m[ex_m.primary])]:
            b = b.set_index("edge_id")
            e = e.set_index("edge_id")
            idx = b.index.intersection(e.index)
            b, e = b.loc[idx], e.loc[idx]
            rels = [C.edge_relation(
                bool(rb.directed), str(rb.orientation_src),
                str(rb.orientation_dst), bool(re.directed),
                str(re.orientation_src), str(re.orientation_dst))
                for rb, re in zip(b.itertuples(), e.itertuples())]
            vc = pd.Series(rels).value_counts()
            rows.append(dict(
                method=m, arm=arm, edge_set=eset, n_edges=len(idx),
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

    # ---- common vs native ----------------------------------------------
    rows = []
    for m in C.V_METHODS:
        c = {"QC": qc_df[(qc_df.method == m) & (qc_df.arm == "common")],
             "MEM18": mem_df[(mem_df.method == m) & (mem_df.arm == "common")]}
        n = {"QC": qc_df[(qc_df.method == m) & (qc_df.arm == "native")],
             "MEM18": mem_df[(mem_df.method == m) & (mem_df.arm == "native")]}
        s = summary[summary.method == m].set_index("arm")
        for eset in ["QC", "MEM18", "MEM15"]:
            key = "MEM18" if eset == "MEM15" else eset
            cc, nn = c[key], n[key]
            if eset == "MEM15":
                cc = cc[cc.primary]
                nn = nn[nn.primary]
            cc = cc.set_index("edge_id")
            nn = nn.set_index("edge_id")
            idx = cc.index.intersection(nn.index)
            cc, nn = cc.loc[idx], nn.loc[idx]
            rels = [C.edge_relation(
                bool(rc.directed), str(rc.orientation_src),
                str(rc.orientation_dst), bool(rn.directed),
                str(rn.orientation_src), str(rn.orientation_dst))
                for rc, rn in zip(cc.itertuples(), nn.itertuples())]
            vc = pd.Series(rels).value_counts()
            rows.append(dict(
                method=m, edge_set=eset, n_edges=len(idx),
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
    cn = pd.DataFrame(rows)
    cn.to_csv(C.TAB / "cellrank_common_vs_native.csv", index=False)

    # ---- TopicVelo positive control ------------------------------------
    rows = []
    tv_mem = mem_df[(mem_df.method == "TopicVelo")
                    & (mem_df.arm == "native")].set_index("edge_id")
    for k in range(1, 19):
        r = tv_mem.loc[k]
        d = direct_tm[k - 1]
        rel = ("same" if r.status == d["status"] else "differ")
        rows.append(dict(
            method="TopicVelo", edge_set="MEM18", edge_id=k,
            group=C.MEM_EDGES[k - 1][0], edge=r.edge,
            cellrank_status=r.status, direct_TM_status=d["status"],
            cellrank_E_ab=r.E_ab, direct_TM_E_ab=d["E_ab"],
            cellrank_E_ba=r.E_ba, direct_TM_E_ba=d["E_ba"],
            abs_E_diff=float(max(abs(r.E_ab - d["E_ab"]),
                                 abs(r.E_ba - d["E_ba"]))),
            relation=rel))
    tv_qc = qc_df[(qc_df.method == "TopicVelo")
                  & (qc_df.arm == "native")].set_index("target")
    tm_cell = direct_qc_cell_scale(
        sp.load_npz(C.CACHE / "T_topicvelo_input.npz").tocsr(),
        cell_labels, qcl["qc"]).set_index("target")
    for t in C.QC_TARGETS:
        rows.append(dict(
            method="TopicVelo", edge_set="QC", edge_id=0, group="QC",
            edge=t, cellrank_status=tv_qc.loc[t, "status"],
            direct_TM_status=tm_cell.loc[t, "status"],
            cellrank_E_ab=tv_qc.loc[t, "E_qt"],
            direct_TM_E_ab=tm_cell.loc[t, "E_qt"],
            cellrank_E_ba=tv_qc.loc[t, "E_tq"],
            direct_TM_E_ba=tm_cell.loc[t, "E_tq"],
            abs_E_diff=float(max(abs(tv_qc.loc[t, "E_qt"]
                                     - tm_cell.loc[t, "E_qt"]),
                                 abs(tv_qc.loc[t, "E_tq"]
                                     - tm_cell.loc[t, "E_tq"]))),
            relation=("same" if tv_qc.loc[t, "status"]
                      == tm_cell.loc[t, "status"] else "differ")))
    pc = pd.DataFrame(rows)
    pc.to_csv(C.TAB / "topicvelo_positive_control.csv", index=False)
    tv_mem_rel = pc[pc.edge_set == "MEM18"].relation.value_counts()
    tv_qc_rel = pc[pc.edge_set == "QC"].relation.value_counts()
    tee(f"TopicVelo positive control: MEM18 {dict(tv_mem_rel)}; "
        f"QC {dict(tv_qc_rel)}")

    tee(f"wrote {C.TAB / 'cellrank_qc.csv'} ({len(qc_df)} rows)")
    tee(f"wrote {C.TAB / 'cellrank_mem18.csv'} ({len(mem_df)} rows)")
    tee(f"wrote {C.TAB / 'cellrank_summary.csv'} ({len(summary)} rows)")
    tee(f"wrote {C.TAB / 'cellrank_vs_direct.csv'} ({len(vd)} rows)")
    tee(f"wrote {C.TAB / 'cellrank_burstkin_vs_external.csv'}")
    tee(f"wrote {C.TAB / 'cellrank_common_vs_native.csv'} ({len(cn)} rows)")
    tee("DONE")
    tee.close()


if __name__ == "__main__":
    main()
