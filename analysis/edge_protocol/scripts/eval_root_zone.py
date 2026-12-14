#!/usr/bin/env python3
"""Evaluate the new root BurstKin field on the frozen root zone edges.

The edge set and zone/lineage labels are exactly the frozen root MEM
conventions, so this is an apples-to-apples comparison with the previous
H700 field.

Input : results/root_burstkin_nb2d_exact30_seed0_field.npz
Output: tables/zone_root_burstkin_nb2d_exact30_seed0.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[3]
PAPER = BASE
ROOTEVAL = PAPER / "analysis/fig5/root_velo"
sys.path.insert(0, str(ROOTEVAL / "scripts"))
import mem_engine as E  # noqa: E402

FIELD = (PAPER / "analysis/edge_protocol/results/"
         "root_burstkin_nb2d_exact30_seed0_field.npz")
LABELS = ROOTEVAL / "inputs/state_labels.csv"
ZONE = ROOTEVAL / "inputs/cell_annotation.csv"
OUT = PAPER / "analysis/edge_protocol/tables"
OUT.mkdir(parents=True, exist_ok=True)

EDGES = [
    ("Cortex", "Meristem", "Elongation"),
    ("Cortex", "Elongation", "Maturation"),
    ("Endodermis", "Meristem", "Elongation"),
    ("Endodermis", "Elongation", "Maturation"),
    ("Epidermis", "Meristem", "Elongation"),
    ("Epidermis", "Elongation", "Maturation"),
    ("LRC", "Meristem", "Elongation"),
    ("LRC", "Elongation", "Maturation"),
    ("LRC_initial", "Proximal", "Distal"),
    ("Xylem", "Meristem", "Elongation"),
    ("Xylem", "Elongation", "Maturation"),
    ("XPP", "Meristem", "Elongation"),
    ("XPP", "Elongation", "Maturation"),
    ("MCC", "Meristem", "Elongation"),
    ("MCC", "Elongation", "Maturation"),
    ("RootCap_early", "Meristem", "Elongation"),
    ("RootCap_early", "Elongation", "Maturation"),
    ("RootCap_PD", "Proximal", "Distal"),
    ("CortexAmb", "Meristem", "Elongation"),
]
N_PRIMARY = 15


def group_labels(ct, lin):
    """Verbatim lineage grouping from the frozen MEM evaluation."""
    out = np.full(len(ct), "excluded", dtype=object)
    for i, (c, L) in enumerate(zip(ct, lin)):
        c, L = str(c), str(L)
        if L == "QC/niche":
            out[i] = "QC"
        elif L == "Cortex":
            out[i] = "Cortex"
        elif L == "Endodermis":
            out[i] = "Endodermis"
        elif L == "Epidermis":
            out[i] = "Epidermis"
        elif L == "LRC/epidermis":
            if "initial" in c:
                out[i] = "LRC_initial"
            elif "Lateral root cap" in c:
                out[i] = "LRC"
            elif "Trichoblast" in c or "Atrichoblast" in c:
                out[i] = "Epidermis"
        elif L == "Vascular/stele":
            if "Xylem pole pericycle" in c:
                out[i] = "XPP"
            elif "Phloem companion" in c:
                out[i] = "MCC"
            elif "Xylem" in c:
                out[i] = "Xylem"
            elif "initial" in c:
                out[i] = "VascInitial"
        elif L == "Root cap/columella":
            if "MRN1+" in c:
                out[i] = "RootCap_early"
            elif "MRN1-high" in c:
                out[i] = "RootCap_PD"
            else:
                out[i] = "RootCap_other"
        elif L == "Cortex / root cap (ambiguous)":
            out[i] = "CortexAmb"
    return out


def main():
    z = np.load(FIELD, allow_pickle=True)
    cells = np.asarray([str(c) for c in z["cells"]])
    G = sp.csr_matrix((z["graph_data"], z["graph_indices"], z["graph_indptr"]),
                      shape=tuple(z["graph_shape"]))
    print(f"field: {z['V'].shape} genes={z['genes'].size}; graph nnz={G.nnz}")

    lab = pd.read_csv(LABELS).set_index("barcode").loc[cells]
    if lab["cell_type"].isna().any():
        raise ValueError("state labels missing for some cells")
    grp = group_labels(lab["cell_type"].astype(str).values,
                       lab["lineage"].astype(str).values)
    zone = pd.read_csv(ZONE, index_col=0).loc[cells, "zone"].astype(str).values
    labels = np.array([f"{g}|{zz}" if g != "excluded" else "excluded"
                       for g, zz in zip(grp, zone)], dtype=object)
    mask = labels != "excluded"
    cats = list(np.unique(labels[mask]))
    pos = {c: i for i, c in enumerate(cats)}
    print(f"labels: {len(cats)} group|zone; excluded cells={int((~mask).sum())}")

    Gs = G[mask][:, mask]
    M = E.cluster_matrix(Gs, labels[mask], cats)
    frac = E.cluster_fractions(labels[mask], cats)

    rows = []
    for k, (g, z1, z2) in enumerate(EDGES):
        a_, b_ = f"{g}|{z1}", f"{g}|{z2}"
        if a_ not in pos or b_ not in pos:
            rows.append(dict(group=g, edge=f"{z1}->{z2}", E_ab=np.nan,
                             E_ba=np.nan, E_ratio=np.nan,
                             status="not_testable", n_a=0, n_b=0,
                             primary=k < N_PRIMARY))
            continue
        i, j = pos[a_], pos[b_]
        eab, eba = M[i, j] / frac[j], M[j, i] / frac[i]
        st, ratio = E.status_e(eab, eba)
        rows.append(dict(group=g, edge=f"{z1}->{z2}", E_ab=eab, E_ba=eba,
                         E_ratio=ratio, status=st,
                         n_a=int((labels == a_).sum()),
                         n_b=int((labels == b_).sum()),
                         primary=k < N_PRIMARY))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "zone_root_burstkin_nb2d_exact30_seed0.csv", index=False)

    def report(sub, tag):
        vc = sub["status"].value_counts()
        n = len(sub)
        s = np.log((sub.E_ab.astype(float) + 1e-6)
                   / (sub.E_ba.astype(float) + 1e-6))
        s = s[np.isfinite(s)]
        auc = roc_auc_score(np.r_[np.ones(s.size), np.zeros(s.size)],
                            np.r_[s, -s]) if s.size else np.nan
        soft = float(np.mean(sub.E_ab / (sub.E_ab + sub.E_ba + 1e-12)))
        print(f"{tag}: n={n} correct={vc.get('correct',0)} "
              f"reverse={vc.get('reverse',0)} undirected={vc.get('undirected',0)} "
              f"not_testable={vc.get('not_testable',0)} "
              f"paired_auc={auc:.4f} soft_auc={soft:.4f}")

    report(d, "all")
    report(d[d.primary], "primary")
    print("\nper-edge:")
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
