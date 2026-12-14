#!/usr/bin/env python3
"""Step 00: audit all inputs and freeze the input manifest.

Checks:
  * current 2935-gene field: cells, genes, annotation, 34 types, 9 stages;
  * obs.csv is element-wise identical to the field annotation;
  * external velocity caches: cells, genes, masks, finiteness;
  * exact-30 Ms cache: shape and gene-order compatibility;
  * TopicVelo native transition matrix: shape, row sums, zero rows;
  * T1 truth (20) and PAGA54 topology (54);
  * direct BurstKin and external direct counts reproduce the current Fig4
    methods table under the final status rule (no max(E) >= 1 floor).

Outputs:
  cache/input_manifest.json
  results/tables/input_audit.csv
  logs/00_audit_inputs.log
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


def main():
    tee = C.Tee(C.LOG / "00_audit_inputs.log")
    tee("command: python3 scripts/00_audit_inputs.py")
    rows = []

    def check(item, value, status="ok", note=""):
        rows.append(dict(item=item, value=str(value), status=status,
                         note=note))

    # ---- current field -------------------------------------------------
    f = C.load_field()
    fld = f["z"]
    check("field_path", C.FIELD)
    check("field_n_cells", len(f["cells"]))
    check("field_n_genes", len(f["genes"]))
    check("field_n_celltypes", len(f["cats"]))
    check("field_n_stages", len(set(f["stage"])))
    if len(f["cells"]) != 35605 or len(f["genes"]) != 2935:
        raise RuntimeError("field is not the current 35605 x 2935 field")
    if len(f["cats"]) != 34 or len(set(f["stage"])) != 9:
        raise RuntimeError("field annotation is not 34 types x 9 stages")
    check("field_V_shape", fld["V"].shape)
    check("field_Ms_shape", fld["Ms"].shape)
    check("field_knn_shape", fld["knn30"].shape)
    check("field_V_finite", bool(np.isfinite(fld["V"]).all()))
    check("field_Ms_finite", bool(np.isfinite(fld["Ms"]).all()))

    meta = C.load_json(C.FIELD_META)
    check("meta_model", meta.get("model"))
    check("meta_n_gate_pass", meta.get("n_gate_pass"))
    check("meta_n_velocity_genes", meta.get("n_velocity_genes"))
    if int(meta.get("n_gate_pass", -1)) != 2935:
        raise RuntimeError("metadata is not the 2935-gene current field")

    # ---- annotation ----------------------------------------------------
    obs = C.load_obs()
    check("obs_shape", obs.shape)
    same_cells = np.array_equal(obs["cell"].astype(str).values, f["cells"])
    same_ct = np.array_equal(obs["celltype_cat"].astype(str).values,
                             f["clusters"])
    same_st = np.array_equal(obs["stage_cat"].astype(str).values, f["stage"])
    check("obs_cells_equal_field", same_cells)
    check("obs_celltype_equal_field", same_ct)
    check("obs_stage_equal_field", same_st)
    if not (same_cells and same_ct and same_st):
        raise RuntimeError("obs.csv does not match the current field")

    # ---- common kNN ----------------------------------------------------
    knn = C.load_knn_common()
    check("common_knn_shape", knn.shape)
    field_knn = np.asarray(fld["knn30"], dtype=np.int64)
    if field_knn.shape != knn.shape:
        raise RuntimeError("field knn30 and published exact30 shapes differ")
    ov = np.array([len(set(field_knn[i]) & set(knn[i]))
                   for i in range(knn.shape[0])])
    check("field_vs_published_exact30_mean_overlap", float(ov.mean()))
    check("field_vs_published_exact30_identical_rows",
          float((ov == 30).mean()))
    check("field_vs_published_exact30_min_overlap", int(ov.min()))

    # ---- exact-30 Ms ---------------------------------------------------
    ms = np.load(C.MS_FULL, mmap_mode="r")
    bp = C.load_bp_genes()
    check("ms_full_shape", ms.shape)
    check("bp_universe_genes", len(bp))
    check("bp_unique_genes", len(set(bp)))
    if ms.shape != (35605, 25608) or len(bp) != 25608:
        raise RuntimeError("Ms cache or bp gene universe has wrong shape")
    check("ms_finite_block", bool(np.isfinite(np.asarray(ms[:200])).all()))

    # ---- external velocity caches -------------------------------------
    ext_info = {}
    for m in C.EXTERNAL_V:
        V, genes, mask = C.load_vel(m)
        cells = np.load(C.PN / "cache" / C.VEL_SPEC[m][2], allow_pickle=True)
        cells = np.array([str(c) for c in cells])
        same = np.array_equal(cells, f["cells"])
        finite = bool(np.isfinite(V).all())
        subset = bool(set(genes) <= set(bp))
        nz = int((np.abs(V).sum(0) > 0).sum())
        check(f"{m}_V_shape", V.shape)
        check(f"{m}_cells_equal_field", same)
        check(f"{m}_genes_in_bp", subset)
        check(f"{m}_mask_genes", int(mask.sum()))
        check(f"{m}_nonzero_genes", nz)
        check(f"{m}_finite", finite)
        if not (same and subset and finite):
            raise RuntimeError(f"{m}: external field audit failed")
        ext_info[m] = dict(shape=list(V.shape), n_mask=int(mask.sum()),
                           n_nonzero=int(nz), cells_equal=bool(same),
                           finite=finite, genes_in_bp=subset)

    # ---- TopicVelo native transition matrix ---------------------------
    T_tv = sp.load_npz(C.TV_T).tocsr()
    rs = np.asarray(T_tv.sum(1)).ravel()
    check("TopicVelo_T_shape", T_tv.shape)
    check("TopicVelo_T_nnz", int(T_tv.nnz))
    check("TopicVelo_T_finite", bool(np.isfinite(T_tv.data).all()))
    check("TopicVelo_T_zero_rows", int((rs == 0).sum()))
    check("TopicVelo_T_rowsum_maxdev", float(np.abs(rs - 1).max()))
    if T_tv.shape != (35605, 35605):
        raise RuntimeError("TopicVelo T shape mismatch")

    # ---- truth ---------------------------------------------------------
    t1 = pd.read_csv(C.T1_CSV)
    check("T1_n_edges", len(t1))
    check("T1_n_unique", len(t1[["source", "target"]].drop_duplicates()))
    if len(t1) != 20:
        raise RuntimeError("T1 truth is not 20 edges")
    t1_pairs = set(map(tuple, t1[["source", "target"]].values))
    missing_early = [e for e in C.EARLY_SIX if e not in t1_pairs]
    check("early_six_in_T1", "yes" if not missing_early else missing_early)
    if missing_early:
        raise RuntimeError(f"early-six edges missing from T1: {missing_early}")

    paga = pd.read_csv(C.PAGA54_CSV)
    check("PAGA54_n_edges", len(paga))
    check("PAGA54_n_unique", len(paga[["a", "b"]].drop_duplicates()))
    if len(paga) != 54:
        raise RuntimeError("PAGA54 topology is not 54 edges")
    orient = pd.read_csv(C.PAGA_ORIENT)
    ob = orient[orient["method"] == "BurstKin"]
    check("PAGA_orientation_BK_rows", len(ob))
    check("PAGA_orientation_methods", ",".join(sorted(orient.method.unique())))
    if set(map(tuple, ob[["a", "b"]].values)) != set(
            map(tuple, paga[["a", "b"]].values)):
        raise RuntimeError("PAGA topology and orientation table disagree")

    # ---- direct BurstKin reproduction ---------------------------------
    E_bk, _ = C.direct_burstkin_E()
    t1_status = [C.direction_status(E_bk[f["pos"][a], f["pos"][b]],
                                    E_bk[f["pos"][b], f["pos"][a]])
                 for a, b in zip(t1.source, t1.target)]
    vc = pd.Series(t1_status).value_counts()
    bk = dict(T1_correct=int(vc.get("correct", 0)),
              T1_reverse=int(vc.get("reverse", 0)),
              T1_undirected=int(vc.get("undirected", 0)))
    check("BK_direct_T1", f"{bk['T1_correct']}/{bk['T1_reverse']}/"
                          f"{bk['T1_undirected']}")
    if (bk["T1_correct"], bk["T1_reverse"], bk["T1_undirected"]) != (15, 2, 3):
        raise RuntimeError("direct BurstKin T1 does not reproduce 15/2/3")
    ref = C.paga_reference(E_bk, f)
    directed = int((ref.source_status != "undirected").sum())
    check("BK_direct_PAGA54_directed", directed)
    if directed != 44:
        raise RuntimeError("direct BurstKin PAGA54 directed != 44")
    ref_table_defined = int(((ref.ref_src != "")
                             & (ref.ref_dst != "")).sum())
    ref_final_defined = int((ref.source_status != "undirected").sum())
    check("PAGA54_orientation_table_defined", ref_table_defined,
          note="src/dst available in the orientation table")
    check("PAGA54_final_rule_reference_defined", ref_final_defined,
          note="direct BurstKin 2935 orientation under the final rule")
    check("PAGA54_final_rule_reference_undefined",
          54 - ref_final_defined)

    # ---- direct external reproduction vs current Fig4 methods ---------
    fig4 = pd.read_csv(C.FIG4_METHODS).set_index("method")
    t1n = C.load_direct_t1()
    p54n = C.load_direct_paga()
    rows_direct = []
    for m in C.EXTERNAL_V:
        d = t1n[t1n.method == m]
        if len(d) != 20:
            raise RuntimeError(f"{m}: direct T1 rows != 20")
        vc = d.status_new.value_counts()
        q = p54n[p54n.method == m]
        qd = int((q.status_new != "undirected").sum())
        qa = int(((q.status_new != "undirected")
                  & (q.against_stage_order.astype(bool))).sum())
        key = m
        if key not in fig4.index:
            raise RuntimeError(f"{m}: missing from fig4_methods.csv")
        ref_row = fig4.loc[key]
        ok = (int(vc.get("correct", 0)) == int(ref_row.T1_correct)
              and int(vc.get("reverse", 0)) == int(ref_row.T1_reverse)
              and int(vc.get("undirected", 0)) == int(ref_row.T1_undirected)
              and qd == int(ref_row.paga54_directed)
              and qa == int(ref_row.paga54_against))
        check(f"{m}_direct_matches_fig4", ok,
              note=f"T1 {int(vc.get('correct', 0))}/"
                   f"{int(vc.get('reverse', 0))}/"
                   f"{int(vc.get('undirected', 0))}; "
                   f"PAGA {qd} directed / {qa} against")
        if not ok:
            raise RuntimeError(f"{m}: direct counts do not match Fig4")
        rows_direct.append(dict(method=m, T1_correct=int(vc.get("correct", 0)),
                                T1_reverse=int(vc.get("reverse", 0)),
                                T1_undirected=int(vc.get("undirected", 0)),
                                PAGA54_directed=qd, PAGA54_against=qa))

    # ---- hashes --------------------------------------------------------
    files = [
        C.FIELD, C.FIELD_META, C.T1_CSV, C.PAGA54_CSV, C.PAGA_ORIENT,
        C.OBS_CSV, C.KNN_IDX, C.MS_FULL, C.TV_T,
        C.PN / "tables/t1_edges_native.csv",
        C.PN / "tables/paga54_native.csv",
        C.PN / "tables/method_metrics_native.csv",
        C.FIG4_METHODS,
    ] + [C.PN / "cache" / v for v in
         [C.VEL_SPEC[m][0] for m in C.EXTERNAL_V]]
    hashes = {}
    pre = {}
    if C.SHA_AUDIT.exists():
        for line in C.SHA_AUDIT.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                pre[Path(parts[1]).name] = parts[0]
    for p in files:
        p = Path(p)
        if not p.exists():
            raise RuntimeError(f"missing input: {p}")
        h = pre.get(p.name)
        if h is None:
            tee(f"hashing {p} ...")
            h = C.sha256(p)
        hashes[str(p.relative_to(C.PKG))] = h
    for p in [C.BP_H5AD]:
        ic = C.PN / "cache/input_checks.json"
        if ic.exists():
            j = C.load_json(ic)
            if str(p) == j.get("bp_h5ad"):
                hashes[str(p.relative_to(C.PKG))] = j["bp_h5ad_sha256"]
                continue
        tee(f"hashing {p} ...")
        hashes[str(p.relative_to(C.PKG))] = C.sha256(p)

    manifest = dict(
        run="cellrank_gastrulation_gastrulation_sub300",
        frozen="2026-11-23",
        field=dict(path=str(C.FIELD), n_cells=35605, n_genes=2935,
                   n_celltypes=34, n_stages=9,
                   meta=meta),
        annotation=dict(path=str(C.OBS_CSV), cells_equal=True,
                        celltype_equal=True, stage_equal=True),
        common_knn=dict(path=str(C.KNN_IDX),
                        shape=list(knn.shape),
                        field_mean_overlap=float(ov.mean()),
                        field_identical_rows=float((ov == 30).mean())),
        ms_full=dict(path=str(C.MS_FULL), shape=list(ms.shape)),
        external=ext_info,
        topicvelo=dict(path=str(C.TV_T), shape=list(T_tv.shape),
                       nnz=int(T_tv.nnz), zero_rows=int((rs == 0).sum()),
                       rowsum_maxdev=float(np.abs(rs - 1).max())),
        truth=dict(T1=len(t1), early_six=len(C.EARLY_SIX),
                   PAGA54=len(paga),
                   PAGA54_orientation_table_defined=ref_table_defined,
                   PAGA54_final_rule_reference_defined=ref_final_defined,
                   PAGA54_final_rule_reference_undefined=(
                       54 - ref_final_defined)),
        direct=dict(burstkin=bk, external=rows_direct),
        hashes=hashes,
        status="all_inputs_present_and_consistent",
    )
    C.save_json(manifest, C.CACHE / "input_manifest.json")
    audit = pd.DataFrame(rows)
    audit.to_csv(C.TAB / "input_audit.csv", index=False)
    tee(f"wrote {C.CACHE / 'input_manifest.json'}")
    tee(f"wrote {C.TAB / 'input_audit.csv'} ({len(audit)} checks)")
    tee("all checks passed")
    tee.close()


if __name__ == "__main__":
    main()
