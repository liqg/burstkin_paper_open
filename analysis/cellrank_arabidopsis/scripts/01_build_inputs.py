#!/usr/bin/env python3
"""Step 01: build graphs, Ms layers, velocity matrices and the kernel plan.

No velocity model is refitted.  The scVelo native graph and the three scVelo
velocity graphs are rebuilt from the saved fields with the official scVelo
pipeline (`build_adata` + `run_mode_from_saved`), in the environment that
produced the fields.  The rebuilt velocity graphs reproduce the Fig5 direct
scVelo rows; this step aborts if they do not.

Outputs (cache/):
  common_conn.npz, ms_common_full.npy
  native_scvelo_{conn.npz,Ms.npy,Ms_genes.npy,knn.npy,meta.json}
  direct_scvelo_<mode>_graph.npz
  native_conn_<method>.npz, genes_<method>.npy, vel_<method>.npy,
  ms_common_<method>.npy, ms_native_<method>.npy
  derived_manifest.json
results/tables/:
  cellrank_plan.csv
  direct_reproduction_check.csv (completed with the three scVelo modes)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_USE_REFERENCE_KERAS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("NUMBA_NUM_THREADS", "16")

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

N_PCS = 30
N_NEIGHBORS = 30
SEED = 0


def check_square(conn, name: str, n: int = C.N_CELLS) -> None:
    if conn.shape != (n, n):
        raise RuntimeError(f"{name}: graph shape {conn.shape}")
    rs = np.asarray(conn.sum(1)).ravel()
    if (rs == 0).any():
        raise RuntimeError(f"{name}: {int((rs == 0).sum())} zero rows")


def extract_knn(a, k: int = N_NEIGHBORS) -> np.ndarray:
    """Row-sorted kNN index matrix from scanpy's neighbors."""
    nb = a.uns.get("neighbors", {})
    if "indices" in nb:
        return np.asarray(nb["indices"], dtype=np.int64)[:, :k]
    D = a.obsp.get("distances")
    if D is None:
        raise RuntimeError("no neighbors indices or distances in AnnData")
    D = sp.csr_matrix(D)
    n = D.shape[0]
    out = np.full((n, k), -1, dtype=np.int64)
    for i in range(n):
        lo, hi = D.indptr[i], D.indptr[i + 1]
        idx = D.indices[lo:hi]
        dist = D.data[lo:hi]
        order = np.argsort(dist)
        take = idx[order][:k]
        out[i, :len(take)] = take
    if (out < 0).any():
        # scanpy stores k-1 non-self neighbours; trim all-empty columns
        out = out[:, (out >= 0).any(axis=0)]
        if (out < 0).any():
            raise RuntimeError("ragged neighbour counts across cells")
    return out


def meta_value(v):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else v


def run_scvelo_rebuild(tee, f):
    """Rebuild the scVelo native graph, native Ms and the 3 velocity graphs."""
    cpath = C.CACHE / "native_scvelo_conn.npz"
    mpath = C.CACHE / "native_scvelo_Ms.npy"
    gpath = C.CACHE / f"direct_scvelo_{'stochastic'}_graph.npz"
    graphs_exist = all((C.CACHE / f"direct_scvelo_{m}_graph.npz").exists()
                       for m in ("stochastic", "deterministic", "dynamical"))
    if cpath.exists() and mpath.exists() and graphs_exist:
        tee("scVelo rebuild: cached")
        return
    sys.path.insert(0, str(C.AN / "scvelo_official"))
    import run_official_scvelo as SCO

    t0 = time.time()
    SCO.patch_stochastic_numpy2()
    a = SCO.build_adata("arabidopsis_root")
    cells = np.asarray(a.obs_names).astype(str)
    if not np.array_equal(cells, f["cells"]):
        raise RuntimeError("scVelo build_adata cell order differs from field")
    conn = sp.csr_matrix(a.obsp["connectivities"])
    check_square(conn, "native_scvelo_conn")
    if conn.nnz != C.NATIVE_GRAPH_NNZ["scVelo_stochastic"]:
        raise RuntimeError(f"scVelo connectivities nnz {conn.nnz}")
    knn = extract_knn(a)
    Ms = a.layers["Ms"]
    if sp.issparse(Ms):
        Ms = Ms.toarray()
    Ms = np.asarray(Ms, dtype=np.float32)
    if Ms.shape != (a.n_obs, a.n_vars) or not np.isfinite(Ms).all():
        raise RuntimeError(f"scVelo native Ms invalid {Ms.shape}")
    sp.save_npz(cpath, conn)
    np.save(mpath, Ms)
    np.save(C.CACHE / "native_scvelo_Ms_genes.npy",
            np.asarray(a.var_names, dtype=str))
    np.save(C.CACHE / "native_scvelo_knn.npy", knn)
    tee(f"scVelo native: connectivities nnz={conn.nnz}; Ms {Ms.shape}; "
        f"knn {knn.shape}")
    for mode in ("stochastic", "deterministic", "dynamical"):
        saved = SCO.load_saved_field("arabidopsis_root", mode)
        b, meta = SCO.run_mode_from_saved(a, "arabidopsis_root", mode,
                                          n_jobs=16, saved=saved)
        G = sp.csr_matrix(b.uns["velocity_graph"])
        sp.save_npz(C.CACHE / f"direct_scvelo_{mode}_graph.npz", G)
        tee(f"scVelo direct graph {mode}: nnz={G.nnz}; "
            f"velocity_genes={meta['n_velocity_genes']}")
        del b
    del a
    C.save_json(dict(method="scVelo",
                     graph="scanpy connectivities on 30 PCs, 30 NN of the "
                           "native 2,000-HVG space",
                     graph_nnz=int(conn.nnz), knn_shape=list(knn.shape),
                     n_pcs=N_PCS, n_neighbors=N_NEIGHBORS,
                     n_cells=int(Ms.shape[0]), n_genes=int(Ms.shape[1]),
                     Ms_source="scv.pp.moments native Ms (2,000 HVG)",
                     cells_equal_field=True,
                     runtime_s=round(time.time() - t0, 1)),
                C.CACHE / "native_scvelo_meta.json")


def complete_direct_reproduction(tee, f, cell_labels, ml, qc_ref, mem_ref):
    path = C.TAB / "direct_reproduction_check.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    rows = []
    for mode in ("stochastic", "deterministic", "dynamical"):
        g = sp.load_npz(C.CACHE / f"direct_scvelo_{mode}_graph.npz")
        rows += C.direct_check_rows(
            f"scVelo_{mode}", g, cell_labels, ml, qc_ref, mem_ref, "01_build")
    new = pd.DataFrame(rows)
    if len(old):
        old = old[~old.method.isin(new.method)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    for r in rows:
        tee(f"direct reproduction {r['method']} {r['edge_set']}: "
            f"{r['observed']} pass={r['pass_']}")
    if not new.pass_.all():
        raise RuntimeError("direct reproduction check failed at step 01")
    tee("direct reproduction: all methods reproduce the Fig5 tables")


def main():
    tee = C.Tee(C.LOG / "01_build_inputs.log")
    tee("command: python3 scripts/01_build_inputs.py")
    f = C.load_field()
    n = len(f["cells"])
    z = f["z"]
    cell_labels, state_labels, obs = C.load_annotations(f["cells"])
    ml = C.mem_labels(state_labels, obs)
    qc_ref, mem_ref, _ = C.load_direct_tables()

    # ---- common graph ---------------------------------------------------
    common = C.sym_union_graph(np.asarray(z["knn30"], dtype=np.int64))
    check_square(common, "common_conn", n)
    sp.save_npz(C.CACHE / "common_conn.npz", common)
    st = C.graph_stats(common)
    tee(f"common graph: nnz={common.nnz}, mean degree={st['mean_degree']:.1f}")
    if common.nnz != C.COMMON_GRAPH_NNZ:
        raise RuntimeError(f"common graph nnz {common.nnz}")

    # ---- common Ms ------------------------------------------------------
    tee("building common exact-30 Ms (5,475 x 23,409) ...")
    t0 = time.time()
    C.build_common_ms()
    tee(f"common Ms cached ({time.time() - t0:.0f}s)")

    # ---- scVelo rebuild + its direct reproduction ----------------------
    run_scvelo_rebuild(tee, f)
    complete_direct_reproduction(tee, f, cell_labels, ml, qc_ref, mem_ref)

    # ---- native graphs --------------------------------------------------
    bk_knn = np.asarray(z["knn30"], dtype=np.int64)
    conns = {"BurstKin": C.sym_union_graph(bk_knn)}
    for m in ["velocyto", "UniTVelo", "cell2fate"]:
        k = np.asarray(np.load(C.EXT_NPZ[m], allow_pickle=True)["knn30"],
                       dtype=np.int64)
        conns[m] = C.sym_union_graph(k)
    sc_conn = sp.load_npz(C.CACHE / "native_scvelo_conn.npz").tocsr()
    for mode in ("stochastic", "deterministic", "dynamical"):
        conns[f"scVelo_{mode}"] = sc_conn
    for m in C.V_METHODS:
        check_square(conns[m], f"native_conn_{m}")
        sp.save_npz(C.CACHE / f"native_conn_{m}.npz", conns[m])
        if conns[m].nnz != C.NATIVE_GRAPH_NNZ[m]:
            raise RuntimeError(f"{m} native graph nnz {conns[m].nnz} != "
                               f"{C.NATIVE_GRAPH_NNZ[m]}")
        tee(f"{m} native graph: nnz={conns[m].nnz}")

    # ---- native Ms (scVelo) --------------------------------------------
    sc_Ms = np.load(C.CACHE / "native_scvelo_Ms.npy", mmap_mode="r")
    sc_Ms_genes = np.array([str(g) for g in
                            np.load(C.CACHE / "native_scvelo_Ms_genes.npy",
                                    allow_pickle=True)])
    if sc_Ms.shape[0] != n:
        raise RuntimeError("scVelo native Ms has wrong n_cells")

    # ---- per-method gene space, velocity, Ms ---------------------------
    plan = []
    for m in C.V_METHODS:
        V, genes, d = C.method_gene_space(m)
        if V.shape != (n, len(genes)):
            raise RuntimeError(f"{m}: velocity shape {V.shape}")
        if not np.isfinite(V).all():
            raise RuntimeError(f"{m}: non-finite velocity")
        np.save(C.CACHE / f"genes_{m}.npy", genes)
        np.save(C.CACHE / f"vel_{m}.npy", V)
        ms_c = C.ms_common_subset(genes)
        if ms_c.shape != V.shape or not np.isfinite(ms_c).all():
            raise RuntimeError(f"{m}: common Ms invalid {ms_c.shape}")
        np.save(C.CACHE / f"ms_common_{m}.npy", ms_c)

        if m == "BurstKin":
            ms_n = np.asarray(z["Ms"], dtype=np.float32)
            ms_source = "Fig5 field Ms (BurstKin native moment)"
            ms_defined = True
        elif m.startswith("scVelo_"):
            idx = pd.Index(sc_Ms_genes).get_indexer(genes)
            if (idx < 0).any():
                raise RuntimeError(f"{m}: genes missing from scVelo native Ms")
            ms_n = np.asarray(sc_Ms[:, idx], dtype=np.float32)
            ms_source = "scVelo native moments Ms"
            ms_defined = True
        elif m in ("velocyto", "UniTVelo", "cell2fate"):
            ms_n = ms_c.copy()
            ms_source = "exact-30 Ms (no method-native Ms saved)"
            ms_defined = False
        else:
            raise KeyError(m)
        if ms_n.shape != V.shape or not np.isfinite(ms_n).all():
            raise RuntimeError(f"{m}: native Ms invalid {ms_n.shape}")
        np.save(C.CACHE / f"ms_native_{m}.npy", ms_n)

        for arm in C.ARMS:
            graph_path = (C.CACHE / "common_conn.npz" if arm == "common"
                          else C.CACHE / f"native_conn_{m}.npz")
            plan.append(dict(
                method=m, arm=arm, kernel="VelocityKernel",
                graph_path=str(graph_path),
                graph_kind=("common_exact30" if arm == "common" else "native"),
                graph_defined=not (m == "cell2fate" and arm == "native"),
                graph_proxy=bool(m == "cell2fate" and arm == "native"),
                ms_path=str(C.CACHE / (f"ms_common_{m}.npy" if arm == "common"
                                       else f"ms_native_{m}.npy")),
                ms_source=("exact-30 Ms" if arm == "common" else ms_source),
                ms_defined=(True if arm == "common" else ms_defined),
                vel_path=str(C.CACHE / f"vel_{m}.npy"),
                genes_path=str(C.CACHE / f"genes_{m}.npy"),
                n_genes=int(len(genes)),
                velocity_source=d["source"],
                mask_kind=C.method_gene_source(m),
                note=("" if not (m == "cell2fate" and arm == "native")
                      else "native_proxy: cell2fate has no cell-cell graph"),
            ))
        tee(f"{m}: {len(genes)} genes; V {V.shape}; "
            f"native graph defined={not (m == 'cell2fate')}; "
            f"native Ms={ms_source}")
        del V, ms_c, ms_n

    # ---- TopicVelo native PrecomputedKernel ---------------------------
    zt = np.load(C.EXT_NPZ["TopicVelo"], allow_pickle=True)
    T_tv = sp.csr_matrix(
        (zt["TM_data"], zt["TM_indices"], zt["TM_indptr"]),
        shape=tuple(int(x) for x in zt["TM_shape"]))
    sp.save_npz(C.CACHE / "T_topicvelo_input.npz", T_tv)
    plan.append(dict(
        method="TopicVelo", arm="native", kernel="PrecomputedKernel",
        graph_path=str(C.CACHE / "T_topicvelo_input.npz"),
        graph_kind="native_transition_matrix",
        graph_defined=True, graph_proxy=False,
        ms_path="", ms_source="no per-gene Ms", ms_defined=False,
        vel_path="", genes_path="", n_genes=0,
        velocity_source="TopicVelo native combined transition matrix",
        mask_kind="native combined T",
        note="auxiliary_precomputed; no common arm (no per-gene V/Ms)",
    ))
    plan = pd.DataFrame(plan)
    if len(plan) != 15:
        raise RuntimeError(f"expected 15 kernel rows, got {len(plan)}")
    plan.to_csv(C.TAB / "cellrank_plan.csv", index=False)

    # ---- hashes ---------------------------------------------------------
    derived = {}
    for m in C.V_METHODS:
        for kind in ["genes", "vel", "ms_common", "ms_native"]:
            p = C.CACHE / f"{kind}_{m}.npy"
            derived[p.name] = dict(sha256=C.sha256(p),
                                   size_bytes=p.stat().st_size)
    for p in [C.CACHE / "common_conn.npz",
              C.CACHE / "ms_common_full.npy",
              C.CACHE / "native_scvelo_conn.npz",
              C.CACHE / "native_scvelo_Ms.npy",
              C.CACHE / "T_topicvelo_input.npz"] + \
            [C.CACHE / f"native_conn_{m}.npz" for m in C.V_METHODS] + \
            [C.CACHE / f"direct_scvelo_{m}_graph.npz"
             for m in ("stochastic", "deterministic", "dynamical")]:
        derived[p.name] = dict(sha256=C.sha256(p),
                               size_bytes=p.stat().st_size)
    C.save_json(dict(run="cellrank_arabidopsis_root",
                     derived=derived,
                     plan=plan.to_dict(orient="records")),
                C.CACHE / "derived_manifest.json")
    tee(f"wrote {C.TAB / 'cellrank_plan.csv'} ({len(plan)} kernel rows)")
    tee("DONE")
    tee.close()


if __name__ == "__main__":
    main()
