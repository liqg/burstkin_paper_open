#!/usr/bin/env python3
"""Additional gene-identity negative control for Fig5 panel d.

``velocity_shuffle`` permutes only the velocity field V gene columns and
keeps the real Ms layer.  This tests velocity-output gene identity.  V and
Ms are deliberately NOT permuted together, because a consistent gene
permutation leaves the gene-space cosine graph unchanged (a no-op).

The existing control table is only read for merging; it is never overwritten.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
FIG5 = HERE.parent
PAPER = FIG5.parents[1]
PRE = Path(os.environ.get("ROOT_PRE_H5AD", "snrna_pre.h5ad"))
LABELS = FIG5 / "root_velo/inputs/state_labels.csv"
ZONE = FIG5 / "root_velo/inputs/cell_annotation.csv"
OUT = FIG5 / "results/tables"
LOG = FIG5 / "logs/run_gene_identity_controls.log"
OUT.mkdir(parents=True, exist_ok=True)
LOG.parent.mkdir(parents=True, exist_ok=True)
TAG = "latest_nb2d_exact30_seed0"
N_PERM = int(os.environ.get("N_PERM", "200"))
SEED = int(os.environ.get("SEED", "20261121"))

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

_LOGF = open(LOG, "w", encoding="utf-8")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    _LOGF.write(line + "\n")
    _LOGF.flush()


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


def graph_from_field(adata, V, ms_layer=None):
    """Build the velocity graph, optionally overriding the Ms layer."""
    adata.layers["velocity"] = np.asarray(V, dtype=np.float32)
    if ms_layer is not None:
        adata.layers["Ms"] = np.asarray(ms_layer, dtype=np.float32)
    return burstkin.velocity_graph(
        adata, vkey="velocity", xkey="Ms", graph_key="connectivities",
        two_hop=True, store=False)


def summarize(runs):
    summ = []
    for ctrl, d in runs.groupby("control", sort=False):
        for col in ("primary_correct", "primary_reverse",
                    "primary_undirected", "all_correct", "all_reverse",
                    "all_undirected", "c18_correct", "c18_reverse",
                    "c18_undirected"):
            summ.append(dict(control=ctrl, metric=col,
                             mean=float(d[col].mean()),
                             sd=float(d[col].std(ddof=1)),
                             min=float(d[col].min()),
                             max=float(d[col].max())))
    return pd.DataFrame(summ)


def main():
    log(f"seed={SEED} n_perm={N_PERM}")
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
    # Real per-gene model expectation; kept fixed in both controls.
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

    conn = pre.obsp["connectivities"]
    base = evaluate_G(G, labels, mask, cats, pos)
    bp, ba = base[base.primary], base
    log("baseline primary: " + json.dumps(status_counts(bp)))
    log("baseline all19: " + json.dumps(status_counts(ba)))
    ok = (status_counts(bp) == dict(correct=15, reverse=0,
                                    undirected=0, not_testable=0)
          and status_counts(ba) == dict(correct=18, reverse=0,
                                        undirected=1, not_testable=0))
    if not ok:
        raise RuntimeError("baseline does not match 15/0/0 primary and "
                           "18/0/1 all19")
    log("baseline check OK (15/0/0 primary; 18/0/1 all19)")

    rows = []
    rng = np.random.default_rng(SEED)
    n_genes = len(genes)

    # velocity identity: permute only V gene columns, keep real Ms.
    for rep in range(N_PERM):
        perm = rng.permutation(n_genes)
        Vp = np.asarray(V[:, perm], dtype=np.float32)
        Vp = M.smooth_field(Vp, conn, w=0.5)
        Gr = graph_from_field(adata, Vp, ms_layer=Ms)
        record(rows, "velocity_shuffle", rep,
               evaluate_G(Gr, labels, mask, cats, pos))
        if rep % 25 == 0:
            log(f"velocity_shuffle {rep}")

    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "fig5_controls_extra_runs.csv", index=False)
    extra = summarize(runs)
    extra.to_csv(OUT / "fig5_controls_extra_summary.csv", index=False)

    old = pd.read_csv(OUT / "fig5_controls_summary.csv")
    merged = pd.concat([old, extra], ignore_index=True)
    merged.to_csv(OUT / "fig5_controls_summary_all.csv", index=False)

    # Compact summary to the log.
    d = runs[runs.control == "velocity_shuffle"]
    for col in ("primary_correct", "primary_reverse",
                "primary_undirected", "all_correct", "all_reverse",
                "all_undirected", "c18_correct", "c18_reverse",
                "c18_undirected"):
        log(f"velocity_shuffle {col}: mean={d[col].mean():.3f} "
            f"sd={d[col].std(ddof=1):.3f} min={d[col].min():.0f} "
            f"max={d[col].max():.0f}")
    log("merged summary -> fig5_controls_summary_all.csv")
    log("done")


if __name__ == "__main__":
    main()
