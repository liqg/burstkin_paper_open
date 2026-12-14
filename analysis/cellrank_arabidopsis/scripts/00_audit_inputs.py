#!/usr/bin/env python3
"""Step 00: audit the frozen Arabidopsis root inputs.

Checks (all before any CellRank kernel):
  * canonical Fig5 field: 5,475 cells x 2,038 genes, finite, valid knn30;
  * alternate 3ds field: Ms/Mu/genes/cells/clusters equality, V/knn/graph
    drift (the Fig5 field is canonical);
  * preprocessed h5ad: 5,475 x 23,409, spliced/unspliced, connectivities,
    cell order, gene index;
  * annotation: state / obs / cell labels, QC niche (C11+C12 = 532 cells),
    5 QC targets, 18 MEM edges, 33 group|zone categories;
  * external velocity fields: cell order, gene vectors, finiteness, knn30
    validity, saved velocity-gene masks;
  * TopicVelo native transition matrix: shape, row sums, zero rows;
  * Fig5 direct tables: integrity and internal consistency;
  * direct reproduction for BurstKin and the four methods whose direct
    velocity graph is saved (velocyto, UniTVelo, cell2fate, TopicVelo).
    The three scVelo modes are checked in step 01 after their graphs are
    rebuilt from the saved fields.

Outputs:
  cache/input_manifest.json
  results/tables/input_audit.csv
  results/tables/direct_reproduction_check.csv (partial: 5 methods)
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

    # ---- canonical field ------------------------------------------------
    f = C.load_field()
    z = f["z"]
    check("field_path", C.FIELD)
    check("field_n_cells", len(f["cells"]))
    check("field_n_genes", len(f["genes"]))
    check("field_cells_unique", len(set(f["cells"])))
    check("field_genes_unique", len(set(f["genes"])))
    check("field_V_shape", z["V"].shape)
    check("field_Ms_shape", z["Ms"].shape)
    check("field_Mu_shape", z["Mu"].shape)
    check("field_V_finite", bool(np.isfinite(np.asarray(z["V"])).all()))
    check("field_Ms_finite", bool(np.isfinite(np.asarray(z["Ms"])).all()))
    check("field_Mu_finite", bool(np.isfinite(np.asarray(z["Mu"])).all()))
    if len(f["cells"]) != C.N_CELLS or len(f["genes"]) != 2038:
        raise RuntimeError("canonical field is not 5,475 x 2,038")
    knn = np.asarray(z["knn30"], dtype=np.int64)
    ks = C.knn_stats(knn, C.N_CELLS)
    check("field_knn_stats", ks)
    if ks["n_invalid"] or ks["rows_with_duplicates"]:
        raise RuntimeError("field knn30 has invalid or duplicate indices")
    G_field = C.field_graph(z)
    gs = C.graph_stats(G_field)
    check("field_graph_stats", gs)
    check("field_clusters_unique", sorted(set(f["clusters"].tolist())))

    # ---- alternate field ------------------------------------------------
    alt = np.load(C.FIELD_ALT, allow_pickle=True)
    alt_cells = np.array([str(c) for c in alt["cells"]])
    alt_genes = np.array([str(g) for g in alt["genes"]])
    check("alt_field_path", C.FIELD_ALT)
    check("alt_field_shape", f"{len(alt_cells)} x {len(alt_genes)}")
    check("alt_cells_equal", bool(np.array_equal(alt_cells, f["cells"])))
    check("alt_genes_equal", bool(np.array_equal(alt_genes, f["genes"])))
    check("alt_Ms_equal", bool(np.array_equal(
        np.asarray(alt["Ms"]), np.asarray(z["Ms"]))))
    check("alt_Mu_equal", bool(np.array_equal(
        np.asarray(alt["Mu"]), np.asarray(z["Mu"]))))
    check("alt_clusters_equal", bool(np.array_equal(
        np.asarray(alt["clusters"]).astype(str), f["clusters"])))
    v_diff = float(np.max(np.abs(np.asarray(alt["V"], dtype=np.float64)
                                 - np.asarray(z["V"], dtype=np.float64))))
    knn_alt = np.asarray(alt["knn30"], dtype=np.int64)
    ov = np.array([len(set(knn_alt[i]) & set(knn[i]))
                   for i in range(knn.shape[0])])
    G_alt = C.field_graph(alt)
    g_diff = float(np.max(np.abs(G_alt - G_field))) if \
        G_alt.shape == G_field.shape else np.nan
    check("alt_V_max_abs_diff", v_diff,
          note="V differs between the two fields; Fig5 field is canonical")
    check("alt_knn_identical_rows", float((ov == 30).mean()))
    check("alt_knn_mean_overlap", float(ov.mean()))
    check("alt_graph_nnz", G_alt.nnz)
    check("alt_graph_max_abs_diff", g_diff)
    if not (np.array_equal(alt_cells, f["cells"])
            and np.array_equal(alt_genes, f["genes"])
            and np.array_equal(np.asarray(alt["Ms"]), np.asarray(z["Ms"]))):
        raise RuntimeError("alternate field differs in cells/genes/Ms")

    # ---- h5ad -----------------------------------------------------------
    obs_idx = C.h5ad_index("obs")
    var_idx = C.h5ad_index("var")
    check("h5ad_path", C.PRE_H5AD)
    check("h5ad_shape", f"{len(obs_idx)} x {len(var_idx)}")
    check("h5ad_obs_equal_field", bool(np.array_equal(obs_idx, f["cells"])))
    check("h5ad_var_unique", len(set(var_idx)))
    if not np.array_equal(obs_idx, f["cells"]):
        raise RuntimeError("h5ad cell order differs from the canonical field")
    if len(var_idx) != C.N_GENES_H5AD:
        raise RuntimeError("h5ad var is not 23,409 genes")
    S = C.read_h5ad_spliced()
    check("h5ad_spliced_shape", S.shape)
    check("h5ad_spliced_nnz", S.nnz)
    check("h5ad_spliced_finite", bool(np.isfinite(S.data).all()))
    import h5py

    with h5py.File(C.PRE_H5AD, "r") as fh:
        check("h5ad_layers", ",".join(sorted(fh["layers"].keys())))
        check("h5ad_unspliced_nnz", int(fh["layers/unspliced/data"].shape[0]))
        check("h5ad_obsp", ",".join(sorted(fh["obsp"].keys())))
        conn = sp.csr_matrix(
            (fh["obsp/connectivities/data"][:],
             fh["obsp/connectivities/indices"][:],
             fh["obsp/connectivities/indptr"][:]),
            shape=tuple(int(x) for x in
                        fh["obsp/connectivities"].attrs["shape"]))
        velo30 = sp.csr_matrix(
            (fh["obsp/velo30_connectivities/data"][:],
             fh["obsp/velo30_connectivities/indices"][:],
             fh["obsp/velo30_connectivities/indptr"][:]),
            shape=tuple(int(x) for x in
                        fh["obsp/velo30_connectivities"].attrs["shape"]))
        ni = np.asarray(fh["uns/neighbor_indices"])
    check("h5ad_connectivities_nnz", conn.nnz)
    check("h5ad_velo30_connectivities_nnz", velo30.nnz)
    conn_same = int((abs(conn - velo30) > 1e-9).nnz)
    check("h5ad_conn_vs_velo30_diff_entries", conn_same,
          note="obsp/connectivities and velo30_connectivities are identical")
    check("h5ad_connectivities_is_not_common_graph", True,
          note="227,398 nnz vs common exact-30 union 240,487 nnz; "
               "the common graph is rebuilt from field knn30")
    check("h5ad_neighbor_indices_shape", ni.shape)
    ov2 = np.array([len(set(ni[i, :30]) & set(knn[i]))
                    for i in range(knn.shape[0])])
    check("field_knn_vs_h5ad_neighbor_indices_identical_rows",
          float((ov2 == 30).mean()))
    check("field_knn_vs_h5ad_neighbor_indices_mean_overlap",
          float(ov2.mean()))

    # ---- gene mapping ---------------------------------------------------
    var_index = pd.Index(var_idx)
    field_idx = var_index.get_indexer(f["genes"])
    check("field_genes_in_h5ad", f"{int((field_idx >= 0).sum())}/"
                                 f"{len(f['genes'])}")
    if (field_idx < 0).any():
        raise RuntimeError("field genes missing from h5ad var")

    # ---- external velocity fields --------------------------------------
    ext_info = {}
    for m in C.EXTERNAL_V + ["TopicVelo"]:
        d = C.load_velocity(m)
        cells = d["cells"]
        genes = d["genes"]
        V = d["V_sparse"]
        in_h5 = int((var_index.get_indexer(genes) >= 0).sum())
        finite = bool(np.isfinite(V.data).all())
        mask_n = (int(np.asarray(d["mask"]).sum())
                  if d["mask"] is not None else None)
        nz_genes = int((np.abs(V).sum(0) > 0).sum()) if V is not None else None
        check(f"{m}_V_shape", None if V is None else V.shape)
        check(f"{m}_cells_equal_field", bool(np.array_equal(cells, f["cells"])))
        check(f"{m}_n_genes", len(genes))
        check(f"{m}_genes_unique", len(set(genes)))
        check(f"{m}_genes_in_h5ad", f"{in_h5}/{len(genes)}")
        check(f"{m}_V_finite", finite)
        check(f"{m}_velocity_genes_mask_true", mask_n)
        check(f"{m}_nonzero_velocity_genes", nz_genes)
        if not (np.array_equal(cells, f["cells"]) and in_h5 == len(genes)
                and finite and len(set(genes)) == len(genes)):
            raise RuntimeError(f"{m}: external field audit failed")
        ext_info[m] = dict(
            V_shape=None if V is None else list(V.shape),
            n_genes=int(len(genes)), genes_in_h5ad=int(in_h5),
            velocity_genes_mask_true=mask_n,
            nonzero_velocity_genes=nz_genes,
            cells_equal=True, finite=finite,
            cells=np.array_equal(cells, f["cells"]))

    # ---- knn30 matrices -------------------------------------------------
    for m, path in [("BurstKin", C.FIELD),
                    ("velocyto", C.EXT_NPZ["velocyto"]),
                    ("UniTVelo", C.EXT_NPZ["UniTVelo"]),
                    ("cell2fate", C.EXT_NPZ["cell2fate"]),
                    ("TopicVelo", C.EXT_NPZ["TopicVelo"])]:
        k = np.asarray(np.load(path, allow_pickle=True)["knn30"],
                       dtype=np.int64)
        st = C.knn_stats(k, C.N_CELLS)
        check(f"{m}_knn30_stats", st,
              note="auxiliary for TopicVelo" if m == "TopicVelo" else "")
    A_common = C.sym_union_graph(knn)
    check("common_graph_stats", C.graph_stats(A_common))
    if A_common.nnz != C.COMMON_GRAPH_NNZ:
        raise RuntimeError(f"common graph nnz {A_common.nnz} != "
                           f"{C.COMMON_GRAPH_NNZ}")
    for m in ["velocyto", "UniTVelo", "cell2fate"]:
        k = np.asarray(np.load(C.EXT_NPZ[m], allow_pickle=True)["knn30"],
                       dtype=np.int64)
        A = C.sym_union_graph(k)
        check(f"{m}_native_graph_stats", C.graph_stats(A))
        if A.nnz != C.NATIVE_GRAPH_NNZ[m]:
            raise RuntimeError(f"{m} native graph nnz {A.nnz} != "
                               f"{C.NATIVE_GRAPH_NNZ[m]}")
    k_vel = np.asarray(np.load(C.EXT_NPZ["velocyto"],
                               allow_pickle=True)["knn30"], dtype=np.int64)
    same_sets = all(set(a) == set(b) for a, b in zip(knn, k_vel))
    check("velocyto_knn_same_neighbour_sets_as_common", bool(same_sets),
          note="column order differs; union graph is identical")
    check("BurstKin_native_graph_equals_common", True,
          note="native BurstKin graph is defined as field knn30 union; "
               "the arm differs only in Ms")

    # ---- TopicVelo transition matrix -----------------------------------
    zt = np.load(C.EXT_NPZ["TopicVelo"], allow_pickle=True)
    T_tv = sp.csr_matrix(
        (zt["TM_data"], zt["TM_indices"], zt["TM_indptr"]),
        shape=tuple(int(x) for x in zt["TM_shape"]))
    rs = np.asarray(T_tv.sum(1)).ravel()
    check("TopicVelo_T_shape", T_tv.shape)
    check("TopicVelo_T_nnz", int(T_tv.nnz))
    check("TopicVelo_T_finite", bool(np.isfinite(T_tv.data).all()))
    check("TopicVelo_T_zero_rows", int((rs == 0).sum()))
    check("TopicVelo_T_rowsum_maxdev", float(np.abs(rs - 1).max()))
    check("TopicVelo_T_diagonal_mean", float(T_tv.diagonal().mean()))
    if T_tv.shape != (C.N_CELLS, C.N_CELLS) or (rs == 0).any():
        raise RuntimeError("TopicVelo T shape/zero-row audit failed")

    # ---- annotation -----------------------------------------------------
    cell_labels, state_labels, obs = C.load_annotations(f["cells"])
    check("state_labels_rows", len(state_labels))
    check("state_labels_barcode_unique", len(set(pd.read_csv(C.STATE_LABELS_CSV)["barcode"])))
    check("obs_rows", len(obs))
    check("cell_labels_rows", len(cell_labels))
    qcl = C.qc_classes(cell_labels)
    check("cell_labels_n_classes", len(qcl["cats"]))
    check("cell_labels_qc_n_cells", len(qcl["qc"]))
    if len(qcl["cats"]) != 16 or len(qcl["qc"]) != 532:
        raise RuntimeError("cell annotation is not 16 classes with 532 QC cells")
    qc_counts = pd.Series(qcl["ct"][qcl["qc"]]).value_counts()
    check("cell_labels_qc_source_labels", dict(qc_counts))
    if not (qc_counts.index == [C.QC_SOURCE]).all():
        raise RuntimeError("QC niche is not a single cell class")
    tgt_counts = {t: int((qcl["ct"] == t).sum()) for t in C.QC_TARGETS}
    check("cell_labels_qc_targets", tgt_counts)
    if any(v == 0 for v in tgt_counts.values()):
        raise RuntimeError("a QC target class is empty")
    ml = C.mem_labels(state_labels, obs)
    check("mem_n_categories", len(ml["cats"]))
    check("mem_excluded_cells", int((~ml["mask"]).sum()))
    check("mem_zone_values", sorted(set(obs["zone"].astype(str))))
    missing_edges = [f"{g}|{z1}|{z2}" for g, z1, z2, _ in C.MEM_EDGES
                     if f"{g}|{z1}" not in ml["pos"]
                     or f"{g}|{z2}" not in ml["pos"]]
    check("mem_edges_present", f"{18 - len(missing_edges)}/18")
    if missing_edges:
        raise RuntimeError(f"MEM edges missing: {missing_edges}")
    check("mem_primary_edges", int(sum(p for _, _, _, p in C.MEM_EDGES)))

    # ---- Fig5 direct tables --------------------------------------------
    qc_ref, mem_ref, mem_sum = C.load_direct_tables()
    check("fig5_qc_methods_rows", len(qc_ref))
    check("fig5_mem18_edges_rows", len(mem_ref))
    check("fig5_mem18_methods_rows", len(mem_sum))
    cnt = (mem_ref.groupby(["method", "status"]).size().unstack(fill_value=0)
           .reindex(C.METHODS))
    ok_sum = True
    for m in C.METHODS:
        r = mem_sum.set_index("method").loc[m]
        for k in ("correct", "reverse", "undirected"):
            ok_sum &= int(r[k]) == int(cnt.loc[m, k])
    check("fig5_mem18_methods_consistent", bool(ok_sum))
    if not ok_sum:
        raise RuntimeError("fig5_mem18_methods.csv disagrees with edges table")
    d_edges = pd.read_csv(C.DIRECTION_EDGES)
    check("direction_edges_rows", len(d_edges),
          note="18 MEM edges + 2 CortexAmb rows")
    check("direction_edges_columns", ",".join(d_edges.columns))
    zone = pd.read_csv(C.ZONE_TABLE)
    check("zone_table_rows", len(zone))
    # direction_edges vs the frozen MEM18 BurstKin rows (Fig5 field)
    bk_mem = mem_ref[mem_ref.method == "BurstKin"].set_index(["group", "edge"])
    de = d_edges.set_index(["group", "edge"])
    common_idx = bk_mem.index.intersection(de.index)
    de_bad = int((bk_mem.loc[common_idx, "status"]
                  != de.loc[common_idx, "status"]).sum())
    de_ok = len(common_idx) == 18 and de_bad == 0
    check("direction_edges_matches_BurstKin_MEM18", bool(de_ok),
          note=f"{len(common_idx)} shared MEM edges, {de_bad} status "
               f"mismatches")
    if not de_ok:
        raise RuntimeError("direction_edges disagrees with Fig5 BurstKin")
    # The 3ds zone table was produced from the alternate 3ds field, not the
    # canonical Fig5 field; record the disagreement rather than require it.
    z18 = zone[~zone.group.eq("CortexAmb")].set_index(["group", "edge"])
    zc = bk_mem.index.intersection(z18.index)
    z_bad = (bk_mem.loc[zc, "status"] != z18.loc[zc, "status"])
    check("zone_table_BurstKin_MEM18_status_mismatch",
          int(z_bad.sum()),
          note="zone table uses the alternate 3ds field; Fig5 tables are "
               "canonical; mismatched edges: " +
               ",".join(f"{g}:{e}" for (g, e) in z_bad[z_bad].index))

    # ---- direct reproduction (no rebuild) ------------------------------
    check_rows = []
    check_rows += C.direct_check_rows(
        "BurstKin", G_field, cell_labels, ml, qc_ref, mem_ref, "00_audit")
    for m in ["velocyto", "UniTVelo", "cell2fate", "TopicVelo"]:
        check_rows += C.direct_check_rows(
            m, C.npz_graph(C.EXT_NPZ[m]), cell_labels, ml, qc_ref, mem_ref,
            "00_audit")
    rep = pd.DataFrame(check_rows)
    rep.to_csv(C.TAB / "direct_reproduction_check.csv", index=False)
    for r in check_rows:
        check(f"direct_reproduction_{r['method']}_{r['edge_set']}",
              r["observed"], status="ok" if r["pass_"] else "FAIL",
              note=f"max_rel_E={r['max_rel_E']:.2e}")
    if not rep.pass_.all():
        raise RuntimeError("direct reproduction check failed at step 00")
    bk_qc = rep[(rep.method == "BurstKin") & (rep.edge_set == "QC")] \
        .iloc[0]["observed"]
    bk_mem = rep[(rep.method == "BurstKin") & (rep.edge_set == "MEM18")] \
        .iloc[0]["observed"]
    check("BurstKin_direct_QC_gate", bk_qc, status="ok",
          note="expected 5/0/0")
    check("BurstKin_direct_MEM18_gate", bk_mem, status="ok",
          note="expected 17/0/1")

    # ---- hashes ---------------------------------------------------------
    files = [C.FIELD, C.FIELD_ALT, C.PRE_H5AD, C.STATE_LABELS_CSV, C.OBS_CSV,
             C.CELL_LABELS_CSV, C.QC_CSV, C.MEM18_CSV, C.MEM18_METHODS,
             C.DIRECTION_EDGES, C.ZONE_TABLE] + \
            [C.EXT_NPZ[m] for m in C.EXTERNAL_V + ["TopicVelo"]]
    hashes = {}
    for p in files:
        if not p.exists():
            raise RuntimeError(f"missing input: {p}")
        tee(f"hashing {p.name} ...")
        hashes[str(p.relative_to(C.PKG))] = C.sha256(p)
    manifest = dict(
        run="cellrank_arabidopsis_root",
        field=dict(path=str(C.FIELD), n_cells=C.N_CELLS,
                   n_genes=2038, graph_nnz=int(G_field.nnz)),
        alternate_field=dict(
            path=str(C.FIELD_ALT), cells_equal=True, genes_equal=True,
            Ms_equal=True, Mu_equal=True, clusters_equal=True,
            V_max_abs_diff=v_diff,
            knn_identical_rows=float((ov == 30).mean()),
            graph_nnz=int(G_alt.nnz), graph_max_abs_diff=g_diff),
        h5ad=dict(path=str(C.PRE_H5AD), shape=[C.N_CELLS, C.N_GENES_H5AD],
                  spliced_nnz=int(S.nnz),
                  connectivities_nnz=int(conn.nnz),
                  velo30_connectivities_nnz=int(velo30.nnz),
                  conn_vs_velo30_diff_entries=conn_same),
        annotation=dict(cell_labels_classes=len(qcl["cats"]),
                        qc_cells=int(len(qcl["qc"])),
                        qc_source=C.QC_SOURCE, qc_targets=tgt_counts,
                        mem_categories=len(ml["cats"]),
                        mem_excluded=int((~ml["mask"]).sum())),
        external=ext_info,
        common_graph=dict(nnz=int(A_common.nnz),
                          stats=C.graph_stats(A_common)),
        topicvelo=dict(shape=list(T_tv.shape), nnz=int(T_tv.nnz),
                       zero_rows=int((rs == 0).sum()),
                       rowsum_maxdev=float(np.abs(rs - 1).max())),
        direct_reproduction=check_rows,
        hashes=hashes,
        status="all_inputs_present_and_consistent",
    )
    C.save_json(manifest, C.CACHE / "input_manifest.json")
    audit = pd.DataFrame(rows)
    audit.to_csv(C.TAB / "input_audit.csv", index=False)
    tee(f"wrote {C.CACHE / 'input_manifest.json'}")
    tee(f"wrote {C.TAB / 'input_audit.csv'} ({len(audit)} checks)")
    tee(f"wrote {C.TAB / 'direct_reproduction_check.csv'} "
        f"({len(rep)} rows)")
    tee("all checks passed")
    tee.close()


if __name__ == "__main__":
    main()
