#!/usr/bin/env python3
"""Step 02: build the common graph, per-method gene spaces, Ms layers and the
frozen kernel plan.

Common arm:
  graph  published-PCA exact-30 symmetric binary union + self;
  Ms     exact-30 first moments of raw spliced counts for the method mask;
  V      method-native velocity field restricted to its native mask.

Native arm:
  graph  method-native graph (cell2fate proxy flagged);
  Ms     method-native Ms where defined, exact-30 Ms for cell2fate;
  V      same velocity field and mask.

Outputs:
  cache/common_conn.npz
  cache/native_conn_BurstKin.npz
  cache/genes_<method>.npy, vel_<method>.npy,
  cache/ms_common_<method>.npy, ms_native_<method>.npy
  cache/derived_manifest.json
  results/tables/cellrank_plan.csv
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


def check_square(conn, name: str, n: int = 35605) -> None:
    if conn.shape != (n, n):
        raise RuntimeError(f"{name}: graph shape {conn.shape}")
    if conn.nnz == 0:
        raise RuntimeError(f"{name}: empty graph")
    rs = np.asarray(conn.sum(1)).ravel()
    if (rs == 0).any():
        raise RuntimeError(f"{name}: {int((rs == 0).sum())} zero rows")


def main():
    tee = C.Tee(C.LOG / "02_build_common_inputs.log")
    tee("command: python3 scripts/02_build_common_inputs.py")
    f = C.load_field()
    n = len(f["cells"])
    derived = {}

    # ---- common graph --------------------------------------------------
    common = C.build_common_conn()
    check_square(common, "common_conn", n)
    tee(f"common graph: nnz={common.nnz}, mean degree="
        f"{common.nnz / n:.1f}")
    if common.nnz != 1630167:
        raise RuntimeError(f"common graph nnz {common.nnz} != 1630167")
    derived["common_conn"] = dict(nnz=int(common.nnz), shape=list(common.shape),
                                  graph="published exact-30 sym union + self")

    # ---- BurstKin native graph (field knn30) ---------------------------
    field_knn = np.asarray(f["z"]["knn30"], dtype=np.int64)
    if field_knn.shape != (n, 30) or field_knn.min() < 0 or \
            field_knn.max() >= n:
        raise RuntimeError("field knn30 invalid")
    bk_conn = C.sym_union_graph(field_knn)
    check_square(bk_conn, "native_conn_BurstKin", n)
    sp.save_npz(C.CACHE / "native_conn_BurstKin.npz", bk_conn)
    tee(f"BurstKin native graph: nnz={bk_conn.nnz}")
    derived["native_conn_BurstKin"] = dict(
        nnz=int(bk_conn.nnz), graph="field knn30 sym union + self")

    native_conns = {
        "BurstKin": C.CACHE / "native_conn_BurstKin.npz",
        "scVelo_stochastic": C.CACHE / "native_scvelo_conn.npz",
        "scVelo_deterministic": C.CACHE / "native_scvelo_conn.npz",
        "scVelo_dynamical": C.CACHE / "native_scvelo_conn.npz",
        "velocyto": C.CACHE / "native_velocyto_conn.npz",
        "UniTVelo": C.CACHE / "native_unitvelo_conn.npz",
        "cell2fate": C.CACHE / "native_cell2fate_conn.npz",
    }

    # ---- native Ms caches ---------------------------------------------
    sc_Ms = np.load(C.CACHE / "native_scvelo_Ms.npy", mmap_mode="r")
    sc_Ms_genes = np.load(C.CACHE / "native_scvelo_Ms_genes.npy",
                          allow_pickle=True)
    ut_Ms = np.load(C.CACHE / "native_unitvelo_Ms.npy", mmap_mode="r")
    ut_Ms_genes = np.load(C.CACHE / "native_unitvelo_Ms_genes.npy",
                          allow_pickle=True)
    vl_Ms = np.load(C.CACHE / "native_velocyto_Ms.npy", mmap_mode="r")
    vl_Ms_genes = np.load(C.CACHE / "native_velocyto_Ms_genes.npy",
                          allow_pickle=True)
    for name, arr in [("scVelo", sc_Ms), ("UniTVelo", ut_Ms),
                      ("velocyto", vl_Ms)]:
        if arr.shape[0] != n:
            raise RuntimeError(f"{name} native Ms has wrong n_cells")
    tee(f"native Ms caches: scVelo {sc_Ms.shape}, UniTVelo {ut_Ms.shape}, "
        f"velocyto {vl_Ms.shape}")

    # ---- per-method gene space, velocity, Ms --------------------------
    plan = []
    for m in C.V_METHODS:
        V, genes, mask = C.load_vel(m)
        genes_m = genes[mask]
        V_m = np.ascontiguousarray(V[:, mask], dtype=np.float32)
        if not np.isfinite(V_m).all():
            raise RuntimeError(f"{m}: non-finite velocity after mask")
        np.save(C.CACHE / f"genes_{m}.npy", genes_m)
        np.save(C.CACHE / f"vel_{m}.npy", V_m)
        ms_c = C.ms_exact30_subset(genes_m)
        if ms_c.shape != V_m.shape or not np.isfinite(ms_c).all():
            raise RuntimeError(f"{m}: common Ms invalid {ms_c.shape}")
        np.save(C.CACHE / f"ms_common_{m}.npy", ms_c)

        if m == "BurstKin":
            z = np.load(C.FIELD, allow_pickle=True)
            ms_n = np.asarray(z["Ms"], dtype=np.float32)
            if ms_n.shape != V_m.shape or not np.isfinite(ms_n).all():
                raise RuntimeError("BurstKin field Ms invalid")
            ms_source = "field Ms (BurstKin native moment)"
            ms_defined = True
        elif m.startswith("scVelo_"):
            ref = np.array([str(g) for g in sc_Ms_genes])
            idx = pd.Index(ref).get_indexer(genes_m)
            if (idx < 0).any():
                raise RuntimeError(f"{m}: genes missing from scVelo native Ms")
            ms_n = np.asarray(sc_Ms[:, idx], dtype=np.float32)
            ms_source = "scVelo native moments Ms"
            ms_defined = True
        elif m == "velocyto":
            ref = np.array([str(g) for g in vl_Ms_genes])
            idx = pd.Index(ref).get_indexer(genes_m)
            if (idx < 0).any():
                raise RuntimeError("velocyto: genes missing from native Ms")
            ms_n = np.asarray(vl_Ms[:, idx], dtype=np.float32)
            ms_source = "velocyto native Sx_sz"
            ms_defined = True
        elif m == "UniTVelo":
            ref = np.array([str(g) for g in ut_Ms_genes])
            idx = pd.Index(ref).get_indexer(genes_m)
            if (idx < 0).any():
                raise RuntimeError("UniTVelo: genes missing from native Ms")
            ms_n = np.asarray(ut_Ms[:, idx], dtype=np.float32)
            ms_source = "UniTVelo native moments Ms"
            ms_defined = True
        elif m == "cell2fate":
            ms_n = ms_c.copy()
            ms_source = "exact-30 Ms (no method-native Ms exists)"
            ms_defined = False
        else:
            raise KeyError(m)
        if ms_n.shape != V_m.shape or not np.isfinite(ms_n).all():
            raise RuntimeError(f"{m}: native Ms invalid {ms_n.shape}")
        np.save(C.CACHE / f"ms_native_{m}.npy", ms_n)

        for arm in ["common", "native"]:
            graph_path = (C.CACHE / "common_conn.npz" if arm == "common"
                          else native_conns[m])
            if arm == "native":
                conn = sp.load_npz(graph_path).tocsr()
                check_square(conn, f"{m} {arm}", n)
            plan.append(dict(
                method=m, arm=arm, kernel="VelocityKernel",
                graph_path=str(graph_path),
                graph_kind=("common_exact30" if arm == "common"
                            else "native"),
                graph_defined=(m != "cell2fate" or arm == "common"),
                graph_proxy=bool(m == "cell2fate" and arm == "native"),
                ms_path=str(C.CACHE / (
                    f"ms_common_{m}.npy" if arm == "common"
                    else f"ms_native_{m}.npy")),
                ms_source=("exact-30 Ms" if arm == "common" else ms_source),
                ms_defined=(True if arm == "common" else ms_defined),
                vel_path=str(C.CACHE / f"vel_{m}.npy"),
                genes_path=str(C.CACHE / f"genes_{m}.npy"),
                n_genes=int(len(genes_m)),
                velocity_source=("BurstKin current 2935 field" if m ==
                                 "BurstKin" else
                                 str(C.PN / "cache" / C.VEL_SPEC[m][0])),
                mask_kind=("all 2935 field genes" if m == "BurstKin"
                           else "native velocity-gene mask"),
                note=("" if not (m == "cell2fate" and arm == "native")
                      else "native_proxy: cell2fate has no cell-cell graph"),
            ))
        tee(f"{m}: {len(genes_m)} genes; V {V_m.shape}; common/native Ms ok; "
            f"native graph defined={m != 'cell2fate'}")

    # ---- TopicVelo native PrecomputedKernel ---------------------------
    T_tv = sp.load_npz(C.TV_T).tocsr()
    plan.append(dict(
        method="TopicVelo", arm="native", kernel="PrecomputedKernel",
        graph_path=str(C.TV_T), graph_kind="native_transition_matrix",
        graph_defined=True, graph_proxy=False,
        ms_path="", ms_source="no per-gene Ms", ms_defined=False,
        vel_path="", genes_path="", n_genes=0,
        velocity_source="TopicVelo native combined transition matrix",
        mask_kind="native combined T", note="auxiliary_precomputed; "
        "no common arm (no per-gene V/Ms)",
    ))
    tee(f"TopicVelo: native PrecomputedKernel on T {T_tv.shape} "
        f"(nnz={T_tv.nnz}); no common arm")

    plan = pd.DataFrame(plan)
    plan.to_csv(C.TAB / "cellrank_plan.csv", index=False)

    # ---- hashes --------------------------------------------------------
    for m in C.V_METHODS:
        for kind in ["genes", "vel", "ms_common"]:
            p = C.CACHE / f"{kind}_{m}.npy"
            derived[p.name] = dict(sha256=C.sha256(p),
                                   size_bytes=p.stat().st_size)
        p = C.CACHE / f"ms_native_{m}.npy"
        derived[p.name] = dict(sha256=C.sha256(p),
                               size_bytes=p.stat().st_size)
    for p in [C.CACHE / "common_conn.npz",
              C.CACHE / "native_conn_BurstKin.npz",
              C.CACHE / "native_scvelo_conn.npz",
              C.CACHE / "native_velocyto_conn.npz",
              C.CACHE / "native_unitvelo_conn.npz",
              C.CACHE / "native_cell2fate_conn.npz"]:
        derived[p.name] = dict(sha256=C.sha256(p),
                               size_bytes=p.stat().st_size)
    C.save_json(dict(run="cellrank_gastrulation_gastrulation_sub300",
                     derived=derived,
                     plan=plan.to_dict(orient="records")),
                C.CACHE / "derived_manifest.json")
    tee(f"wrote {C.TAB / 'cellrank_plan.csv'} ({len(plan)} kernel rows)")
    tee("DONE")
    tee.close()


if __name__ == "__main__":
    main()
