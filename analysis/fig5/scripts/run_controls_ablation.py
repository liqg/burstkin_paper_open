#!/usr/bin/env python3
"""Latest-field negative controls and ablation for Fig5.

Uses the rerun root field + pred in analysis/fig5/results/.
The old HTML/paper_results control numbers are not reused.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

BASE = Path(__file__).resolve().parents[3]
PAPER = BASE
FIG5 = PAPER / "analysis/fig5"
PLANT = BASE / "data/root"
PRE = PLANT / "cache/snrna_pre.h5ad"
LABELS = FIG5 / "root_velo/inputs/state_labels.csv"
ZONE = FIG5 / "root_velo/inputs/cell_annotation.csv"
OUT = FIG5 / "results/tables"
OUT.mkdir(parents=True, exist_ok=True)
TAG = "latest_nb2d_exact30_seed0"
N_PERM = 200
SEED = 20261120

sys.path.insert(0, str(FIG5 / "root_velo/scripts"))
from fig5_status_rule import status_e  # noqa: E402
import mem_engine as M  # noqa: E402

import burstkin  # noqa: E402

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
C18_GROUPS = {
    "RootCap_early", "RootCap_PD", "LRC", "LRC_initial",
    "Epidermis", "Cortex", "Endodermis", "Xylem", "XPP", "MCC",
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def group_labels(ct, lin):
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
        elif L == "Root cap/columella":
            if "MRN1+" in c:
                out[i] = "RootCap_early"
            elif "MRN1-high" in c:
                out[i] = "RootCap_PD"
        elif L == "Cortex / root cap (ambiguous)":
            out[i] = "CortexAmb"
    return out


def status_counts(df):
    vc = df["status"].value_counts()
    return dict(correct=int(vc.get("correct", 0)),
                reverse=int(vc.get("reverse", 0)),
                undirected=int(vc.get("undirected", 0)),
                not_testable=int(vc.get("not_testable", 0)))


def evaluate_G(G, labels, mask, cats, pos):
    Gs = G[mask][:, mask]
    Mat = M.cluster_matrix(Gs, labels[mask], cats)
    frac = M.cluster_fractions(labels[mask], cats)
    rows = []
    for k, (g, z1, z2) in enumerate(EDGES):
        a_, b_ = f"{g}|{z1}", f"{g}|{z2}"
        if a_ not in pos or b_ not in pos:
            st, ratio = "not_testable", np.nan
        else:
            i, j = pos[a_], pos[b_]
            st, ratio = status_e(Mat[i, j] / frac[j],
                                   Mat[j, i] / frac[i])
        rows.append(dict(group=g, edge=f"{z1}->{z2}", status=st,
                         ratio=ratio, primary=k < N_PRIMARY))
    return pd.DataFrame(rows)


def record(rows, control, rep, df):
    prim = df[df.primary]
    allst = df
    c18 = df[df.group.isin(C18_GROUPS)]
    rows.append(dict(control=control, rep=rep,
                     primary_correct=int((prim.status == "correct").sum()),
                     primary_reverse=int((prim.status == "reverse").sum()),
                     primary_undirected=int((prim.status == "undirected").sum()),
                     all_correct=int((allst.status == "correct").sum()),
                     all_reverse=int((allst.status == "reverse").sum()),
                     all_undirected=int((allst.status == "undirected").sum()),
                     c18_correct=int((c18.status == "correct").sum()),
                     c18_reverse=int((c18.status == "reverse").sum()),
                     c18_undirected=int((c18.status == "undirected").sum())))


def graph_from_field(adata, V):
    adata.layers["velocity"] = np.asarray(V, dtype=np.float32)
    return burstkin.velocity_graph(
        adata, vkey="velocity", xkey="Ms", graph_key="connectivities",
        two_hop=True, store=False)


def main():
    field = np.load(FIG5 / "results" / f"{TAG}_field.npz", allow_pickle=True)
    pred = np.load(FIG5 / "results" / f"{TAG}_pred.npz", allow_pickle=True)
    pre = ad.read_h5ad(PRE)
    cells = np.asarray([str(c) for c in field["cells"]])
    genes = np.asarray([str(g) for g in field["genes"]])
    if not np.array_equal(cells, np.asarray(pre.obs_names, dtype=str)):
        raise RuntimeError("field/pre cell order differs")
    pre = pre[cells].copy()
    # selected-gene view, retain graph
    sel = np.array([pre.var_names.get_loc(g) for g in genes], dtype=int)
    adata = pre[:, sel].copy()
    adata.obsp["connectivities"] = pre.obsp["connectivities"].tocsr()
    adata.var["velocity_genes"] = True
    V = np.asarray(field["V"], dtype=np.float32)
    Ms = np.asarray(field["Ms"], dtype=np.float32)
    Mu = np.asarray(field["Mu"], dtype=np.float32)
    G = sp.csr_matrix((field["graph_data"], field["graph_indices"],
                       field["graph_indptr"]), shape=tuple(field["graph_shape"]))
    adata.layers["Ms"] = np.asarray(Ms, dtype=np.float32)
    adata.layers["Mu"] = np.asarray(Mu, dtype=np.float32)
    r = np.asarray(pred["r"], dtype=np.float64)
    b = np.asarray(pred["b"], dtype=np.float64)
    if r.shape[1] != len(genes):
        pgenes = np.asarray([str(g) for g in pred["genes"]])
        pp = {g: i for i, g in enumerate(pgenes)}
        pc = np.array([pp[g] for g in genes], dtype=int)
        r, b = r[:, pc], b[:, pc]
    lib = np.asarray(pred["library_size"], dtype=np.float64)
    ts = float(np.asarray(pred["target_sum"]).ravel()[0])
    ratio = np.asarray(Mu, dtype=np.float64).sum(0) / (
        np.asarray(Mu, dtype=np.float64) + np.asarray(Ms, dtype=np.float64)
        + 1e-10).sum(0)
    ne, var = M.nb2_ne_var(r, b, lib, ratio, ts)

    lab = pd.read_csv(LABELS).set_index("barcode").loc[cells]
    grp = group_labels(lab["cell_type"].astype(str).values,
                       lab["lineage"].astype(str).values)
    zone = pd.read_csv(ZONE, index_col=0).loc[cells, "zone"].astype(str).values
    labels = np.array([f"{g}|{z}" if g != "excluded" else "excluded"
                       for g, z in zip(grp, zone)], dtype=object)
    mask = labels != "excluded"
    cats = list(np.unique(labels[mask]))
    pos = {c: i for i, c in enumerate(cats)}
    base = evaluate_G(G, labels, mask, cats, pos)
    base.to_csv(OUT / "fig5_baseline_edges.csv", index=False)
    bp = base[base.primary]
    log("baseline primary: " + json.dumps(status_counts(bp)))
    log("baseline all19: " + json.dumps(status_counts(base)))
    if (status_counts(bp)["correct"] != 15
            or status_counts(bp)["reverse"] != 0
            or status_counts(bp)["undirected"] != 0):
        log("WARNING: primary baseline does not match new 15/0/0")

    rows = []
    record(rows, "real", 0, base)
    rng = np.random.default_rng(SEED)
    # label shuffles
    group_pos = {g: np.where(grp == g)[0] for g in np.unique(grp)
                 if g != "excluded"}
    for rep in range(N_PERM):
        z2 = zone.copy()
        for g, idx in group_pos.items():
            z2[idx] = zone[rng.permutation(idx)]
        lab2 = np.array([f"{g}|{z}" if g != "excluded" else "excluded"
                         for g, z in zip(grp, z2)], dtype=object)
        record(rows, "label_shuffle_within_group", rep,
               evaluate_G(G, lab2, mask, cats, pos))
    for rep in range(N_PERM):
        lab2 = labels[rng.permutation(len(labels))]
        m2 = lab2 != "excluded"
        record(rows, "label_shuffle_global", rep,
               evaluate_G(G, lab2, m2, cats, pos))
    # random field
    for rep in range(N_PERM):
        Vr = rng.normal(size=V.shape).astype(np.float32)
        Vr = M.smooth_field(Vr, pre.obsp["connectivities"], w=0.5)
        Gr = graph_from_field(adata, Vr)
        record(rows, "random_field", rep,
               evaluate_G(Gr, labels, mask, cats, pos))
    # unspliced shuffle
    U = np.asarray(pre.layers["unspliced"][:, sel].todense(),
                   dtype=np.float64)
    S = pre.layers["spliced"][:, sel]
    ut_full = np.asarray(pre.layers["unspliced"].sum(1)).ravel().astype(
        np.float64)
    u_sel = U.sum(1)
    W = M.moments_smoother(pre.obsp["connectivities"])
    for rep in range(N_PERM):
        Ush = U.copy()
        for j in range(Ush.shape[1]):
            Ush[:, j] = U[rng.permutation(U.shape[0]), j]
        ut = ut_full - u_sel + Ush.sum(1)
        ufn = np.median(ut) / np.where(ut > 0, ut, 1.0)
        Mu2 = np.asarray(W @ (Ush * ufn[:, None]), dtype=np.float32)
        Vr = (Mu2 - ne) / np.sqrt(var + 1.0)
        Vr = M.smooth_field(np.nan_to_num(Vr).astype(np.float32),
                            pre.obsp["connectivities"], w=0.5)
        Gr = graph_from_field(adata, Vr)
        record(rows, "unspliced_shuffle", rep,
               evaluate_G(Gr, labels, mask, cats, pos))
        if rep % 25 == 0:
            log(f"unspliced_shuffle {rep}")
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "fig5_controls_runs.csv", index=False)
    summ = []
    for ctrl, d in runs.groupby("control", sort=False):
        for col in ("primary_correct", "primary_reverse",
                    "primary_undirected", "all_correct", "all_reverse",
                    "all_undirected", "c18_correct", "c18_reverse",
                    "c18_undirected"):
            summ.append(dict(control=ctrl, metric=col, mean=float(d[col].mean()),
                             sd=float(d[col].std(ddof=1)),
                             min=float(d[col].min()),
                             max=float(d[col].max())))
    pd.DataFrame(summ).to_csv(OUT / "fig5_controls_summary.csv", index=False)
    log("controls done")

    # ablation
    variants = {}
    variants["nb2d"] = V
    gm = Mu.mean(0, keepdims=True)
    variants["gene_mean"] = (Mu - gm) / np.sqrt(gm + 1.0)
    row_tot = Mu.sum(1, keepdims=True)
    gf = Mu.mean(0) / Mu.mean(0).sum()
    exp = row_tot * gf[None, :]
    variants["cell_profile"] = (Mu - exp) / np.sqrt(exp + 1.0)
    alpha = (Mu * Ms).sum(0) / ((Ms * Ms).sum(0) + 1e-12)
    exp2 = alpha[None, :] * Ms
    variants["ms_scaled"] = (Mu - exp2) / np.sqrt(exp2 + 1.0)
    variants["nb2d_novar"] = (Mu - ne) / np.sqrt(ne + 1.0)
    abl = []
    for name, Vv in variants.items():
        Vv = M.smooth_field(np.nan_to_num(Vv).astype(np.float32),
                            pre.obsp["connectivities"], w=0.5)
        Gv = graph_from_field(adata, Vv)
        d = evaluate_G(Gv, labels, mask, cats, pos)
        for eset in ("primary", "all"):
            sub = d[d.primary] if eset == "primary" else d
            vc = sub.status.value_counts()
            abl.append(dict(method=name, edge_set=eset, n_edges=len(sub),
                            correct=int(vc.get("correct", 0)),
                            reverse=int(vc.get("reverse", 0)),
                            undirected=int(vc.get("undirected", 0))))
    pd.DataFrame(abl).to_csv(OUT / "fig5_ablation.csv", index=False)
    log("ablation done")


if __name__ == "__main__":
    main()
