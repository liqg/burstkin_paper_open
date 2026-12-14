#!/usr/bin/env python3
"""Build the QC/MEM reference tables used by the downstream method panels.

Reference layers
----------------
QC : cell_labels QC niche (C11+C12) -> Cor-E, Xyl, End+, LRCi, Vas
MEM: the 18 edges shown in panel c (10 lineage groups; CortexAmb excluded)

All methods use their saved official-protocol velocity graphs; scVelo
graphs are rebuilt from the saved fields (no model refit).  Direction is
the same size-normalised E-ratio rule used for MEM: directed when
max(E_ab, E_ba) >= 1 and the ratio >= 1.3, otherwise undirected.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

PAPER = Path(__file__).resolve().parents[3]
AN = PAPER / "analysis"
FIG5 = AN / "fig5"
OFF = AN / "edge_protocol"
TAB = FIG5 / "results/tables"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = load_module("fig5_common", FIG5 / "scripts/fig5_design_common.py")
from fig5_status_rule import status_e  # noqa: E402
EZ = load_module("eval_zone_methods",
                 OFF / "scripts/eval_zone_all_methods.py")
SCO = load_module("official_scvelo",
                  AN / "scvelo_official/run_official_scvelo.py")

QC_TARGETS = [
    "Cortex (early/meristematic)",
    "Xylem",
    "Endodermis ERS+",
    "LRC/epidermis initial",
    "Vascular initial",
]
MEM_GROUPS = [
    "RootCap_early", "RootCap_PD", "LRC", "LRC_initial",
    "Epidermis", "Cortex", "Endodermis", "Xylem", "XPP", "MCC",
]
METHOD_ORDER = [
    "BurstKin", "velocyto", "UniTVelo", "TopicVelo", "cell2fate",
    "scVelo_stochastic", "scVelo_deterministic", "scVelo_dynamical",
]
DISPLAY = {
    "BurstKin": "BurstKin",
    "velocyto": "velocyto",
    "UniTVelo": "UniTVelo",
    "TopicVelo": "TopicVelo",
    "cell2fate": "cell2fate",
    "scVelo_stochastic": "scVelo (stoch.)",
    "scVelo_deterministic": "scVelo (det.)",
    "scVelo_dynamical": "scVelo (dyn.)",
}


def status(e_qt, e_tq):
    return status_e(e_qt, e_tq)[0]


def align_graph(G, cells, canonical):
    if np.array_equal(cells, canonical):
        return sp.csr_matrix(G)
    if set(cells.tolist()) != set(canonical.tolist()):
        raise ValueError("cell barcode set differs from canonical order")
    lookup = {c: i for i, c in enumerate(cells)}
    order = np.asarray([lookup[c] for c in canonical], dtype=np.int64)
    return sp.csr_matrix(G)[order][:, order]


def qc_status(G, qc, target_idx, f_qc):
    f_t = len(target_idx) / G.shape[0]
    m_qt = float(G[qc][:, target_idx].sum())
    m_tq = float(G[target_idx][:, qc].sum())
    e_qt = m_qt / f_t
    e_tq = m_tq / f_qc
    return e_qt, e_tq


def main():
    D = C.load_data()
    cells = D["cells"]
    z = D["field"]
    G_bk = sp.csr_matrix(
        (z["graph_data"], z["graph_indices"], z["graph_indptr"]),
        shape=tuple(int(x) for x in z["graph_shape"]))
    cell_labels = pd.read_csv(FIG5 / "annotation/cell_labels.csv")
    cell_labels = cell_labels.set_index("barcode").loc[cells]
    ct = cell_labels["cell_type"].astype(str).values
    qc = np.where(np.isin(cell_labels["leiden"].values, [11, 12]))[0]
    f_qc = len(qc) / len(cells)

    graphs = {"BurstKin": (G_bk, cells)}
    for name, key in (("velocyto", "velocyto"),
                      ("UniTVelo", "unitvelo"),
                      ("TopicVelo", "topicvelo"),
                      ("cell2fate", "cell2fate_eval")):
        G, cc, _ = EZ.load_saved_graph(name, EZ.ART[key])
        graphs[name] = (G, cc)

    a = SCO.build_adata(EZ.DS)
    for mode in ("stochastic", "deterministic", "dynamical"):
        saved = SCO.load_saved_field(EZ.DS, mode)
        b, _ = SCO.run_mode_from_saved(
            a, EZ.DS, mode, n_jobs=16, saved=saved)
        graphs[f"scVelo_{mode}"] = (
            sp.csr_matrix(b.uns["velocity_graph"]),
            np.asarray(a.obs_names).astype(str))
        del b
    del a

    qc_rows = []
    for name in METHOD_ORDER:
        G, cc = graphs[name]
        G = align_graph(G, cc, cells)
        for t in QC_TARGETS:
            idx = np.where(ct == t)[0]
            e_qt, e_tq = qc_status(G, qc, idx, f_qc)
            ratio = (max(e_qt, e_tq) / min(e_qt, e_tq)
                     if min(e_qt, e_tq) > 0 else np.inf)
            qc_rows.append(dict(
                method=name, display=DISPLAY[name], target=t,
                n_source=len(qc), n_target=len(idx),
                E_qt=e_qt, E_tq=e_tq, ratio=ratio,
                status=status(e_qt, e_tq)))
    qc = pd.DataFrame(qc_rows)
    qc.to_csv(TAB / "fig5_qc_methods.csv", index=False)
    print(qc.groupby("method").status.value_counts().unstack(
        fill_value=0).loc[METHOD_ORDER].to_string())

    edges = pd.read_csv(TAB / "fig5_edges.csv")
    edges["status"] = [status(a, b) for a, b in
                       zip(edges.E_ab, edges.E_ba)]
    edges.to_csv(TAB / "fig5_edges.csv", index=False)
    direction = pd.read_csv(TAB / "direction_edges.csv")
    direction["status"] = [status(a, b) for a, b in
                           zip(direction.E_ab, direction.E_ba)]
    direction.to_csv(TAB / "direction_edges.csv", index=False)
    mem = edges[edges["group"].isin(MEM_GROUPS)].copy()
    # MEM18 is the primary set; the 15-edge subset is a sensitivity.
    mem["primary"] = True
    mem.to_csv(TAB / "fig5_mem18_edges.csv", index=False)
    mem_sum = (mem.groupby(["method", "status"]).size()
               .unstack(fill_value=0)
               .reindex(METHOD_ORDER)
               .fillna(0).astype(int))
    mem_sum.to_csv(TAB / "fig5_mem18_methods.csv")
    print("\nMEM18:")
    print(mem_sum.to_string())

    fair = pd.read_csv(TAB / "fig5_zone_source_edges.csv")
    fair = fair[fair["group"].isin(MEM_GROUPS)].copy()
    fair["status"] = [status(a, b) for a, b in
                      zip(fair.E_ab, fair.E_ba)]
    fair_sum = (fair.groupby(["method", "zone_source", "status"]).size()
                .unstack(fill_value=0))
    for c in ("correct", "reverse", "undirected"):
        if c not in fair_sum:
            fair_sum[c] = 0
    fair_sum = fair_sum[["correct", "reverse", "undirected"]]
    fair_sum.to_csv(TAB / "fig5_mem18_fairness.csv")
    print("\nFairness18 (BurstKin):")
    print(fair_sum.xs("BurstKin", level="zone_source").to_string())
    print("\nwrote", TAB / "fig5_qc_methods.csv",
          TAB / "fig5_mem18_edges.csv",
          TAB / "fig5_mem18_methods.csv",
          TAB / "fig5_mem18_fairness.csv")


if __name__ == "__main__":
    main()
