#!/usr/bin/env python3
"""Evaluate every root velocity method on the frozen root zone edges.

All methods reuse their saved velocity artifacts -- no velocity model is
refitted.  The edge list, lineage grouping, edge score, direction rule and
AUC conventions are exactly the frozen root MEM conventions.

Sources per method:

    BurstKin           saved velocity graph (graph_* arrays)
    velocyto           saved velocity graph (graph_* arrays)
    UniTVelo           saved native velocity graph (graph_* arrays)
    TopicVelo          saved velocity-field graph (graph_* arrays), primary
    TopicVelo_TM       saved native transition matrix, sensitivity
    cell2fate          burstkin.velocity_graph on the saved field + its
                       latent-module 30-NN connectivities (the evaluation
                       recipe of evaluate_cell2fate.py), cross-checked against
                       the saved evaluated cell2fate graph
    scVelo_<mode>      from-saved rebuild through
                       scvelo_official/run_official_scvelo.py
                       (build_adata + load_saved_field + run_mode_from_saved):
                       the saved V is restored, ``velocity_params['mode']``
                       is set (stochastic sqrt transform), and only
                       ``scv.tl.velocity_graph`` is rerun

Outputs (under analysis/edge_protocol):

    tables/zone_all_methods_root.csv          per-edge rows
    tables/zone_all_methods_root_summary.csv  per-method summary
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[3]
PAPER = BASE
AN = PAPER / "analysis"
ROOTEVAL = AN / "fig5/root_velo"
sys.path.insert(0, str(ROOTEVAL / "scripts"))
import mem_engine as ME  # noqa: E402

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
    # sensitivity edges
    ("RootCap_early", "Meristem", "Elongation"),
    ("RootCap_early", "Elongation", "Maturation"),
    ("RootCap_PD", "Proximal", "Distal"),
    ("CortexAmb", "Meristem", "Elongation"),
]
N_PRIMARY = 15

LABELS = ROOTEVAL / "inputs/state_labels.csv"
ZONE = ROOTEVAL / "inputs/cell_annotation.csv"

OUTDIR = AN / "edge_protocol"
TAB = OUTDIR / "tables"
LOGDIR = OUTDIR / "logs"
DS = "arabidopsis_root"

ART = dict(
    burstkin=(OUTDIR / "results"
              / "root_burstkin_nb2d_exact30_seed0_field.npz"),
    velocyto=(AN / "benchmark/external/velocyto/results"
              / f"{DS}_velocyto.npz"),
    unitvelo=(AN / "benchmark/external/unitvelo/results"
              / f"{DS}_UniTVelo.npz"),
    topicvelo=(AN / "benchmark/results"
               / f"{DS}_TopicVelo.npz"),
    cell2fate_raw=(AN / "benchmark/external/cell2fate/results"
                   / f"{DS}_cell2fate_raw.npz"),
    cell2fate_eval=(AN / "benchmark/external/cell2fate/results"
                    / f"{DS}_cell2fate.npz"),
)
SCV_SCRIPT = AN / "scvelo_official/run_official_scvelo.py"
SCV_EXPECTED_NNZ = {"deterministic": 610613,
                    "stochastic": 745734,
                    "dynamical": 467023}
EXISTING_BURSTKIN = TAB / "zone_root_burstkin_nb2d_exact30_seed0.csv"

EPS = 1e-6


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def group_labels(ct, lin):
    """Lineage grouping, verbatim from the frozen MEM evaluation."""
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


def build_labels(cells):
    """Zone labels for ``cells`` (barcodes), in the given order."""
    lab = pd.read_csv(LABELS)
    if not lab["barcode"].is_unique:
        raise ValueError("duplicate barcodes in state_labels.csv")
    lab = lab.set_index("barcode").loc[cells]
    if lab["cell_type"].isna().any():
        raise ValueError("state labels missing for some cells")
    grp = group_labels(lab["cell_type"].astype(str).values,
                       lab["lineage"].astype(str).values)
    zon = pd.read_csv(ZONE, index_col=0)
    if not zon.index.is_unique:
        raise ValueError("duplicate barcodes in cell_annotation.csv")
    zon = zon.loc[cells, "zone"].astype(str).values
    labels = np.array([f"{g}|{z}" if g != "excluded" else "excluded"
                       for g, z in zip(grp, zon)], dtype=object)
    mask = labels != "excluded"
    cats = list(np.unique(labels[mask]))
    pos = {c: i for i, c in enumerate(cats)}
    return labels, mask, cats, pos


def load_sparse(z, prefix):
    shape = tuple(int(x) for x in z[f"{prefix}shape"])
    return sp.csr_matrix((z[f"{prefix}data"], z[f"{prefix}indices"],
                          z[f"{prefix}indptr"]), shape=shape)


def align_graph(G, cells, canonical):
    """Reorder a cell-cell graph to the canonical barcode order."""
    if np.array_equal(cells, canonical):
        return G
    if set(cells.tolist()) != set(canonical.tolist()):
        raise ValueError("cell barcode set differs from canonical order")
    lookup = {c: i for i, c in enumerate(cells)}
    perm = np.array([lookup[c] for c in canonical], dtype=np.int64)
    return G[perm][:, perm]


def status_counts(df):
    vc = df["status"].value_counts()
    return dict(correct=int(vc.get("correct", 0)),
                reverse=int(vc.get("reverse", 0)),
                undirected=int(vc.get("undirected", 0)),
                not_testable=int(vc.get("not_testable", 0)))


def paired_auc(eab, eba):
    s = np.log((np.asarray(eab, dtype=float) + EPS)
               / (np.asarray(eba, dtype=float) + EPS))
    s = s[np.isfinite(s)]
    if s.size == 0:
        return float("nan")
    y = np.r_[np.ones(s.size), np.zeros(s.size)]
    return float(roc_auc_score(y, np.r_[s, -s]))


def soft_auc(eab, eba):
    a = np.asarray(eab, dtype=float)
    b = np.asarray(eba, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return float("nan")
    return float(np.mean(a[ok] / (a[ok] + b[ok] + 1e-12)))


def score_graph(name, G, cells, canonical, labels_all, mask, cats, pos,
                graph_kind):
    """Aggregate a cell-cell graph to the 19 zone edges and score them."""
    if G.shape != (len(cells), len(cells)):
        raise ValueError(f"{name}: graph shape {G.shape} != {len(cells)} cells")
    G = align_graph(sp.csr_matrix(G), cells, canonical)
    Gs = G[mask][:, mask]
    M = ME.cluster_matrix(Gs, labels_all[mask], cats)
    frac = ME.cluster_fractions(labels_all[mask], cats)
    rows = []
    for k, (g, z1, z2) in enumerate(EDGES):
        a_, b_ = f"{g}|{z1}", f"{g}|{z2}"
        primary = k < N_PRIMARY
        if a_ not in pos or b_ not in pos:
            rows.append(dict(method=name, graph=graph_kind, group=g,
                             edge=f"{z1}->{z2}", E_ab=np.nan, E_ba=np.nan,
                             ratio=np.nan, status="not_testable",
                             n_a=0, n_b=0, primary=primary))
            continue
        i, j = pos[a_], pos[b_]
        eab, eba = M[i, j] / frac[j], M[j, i] / frac[i]
        st, ratio = ME.status_e(eab, eba)
        rows.append(dict(method=name, graph=graph_kind, group=g,
                         edge=f"{z1}->{z2}", E_ab=eab, E_ba=eba,
                         ratio=ratio, status=st,
                         n_a=int((labels_all == a_).sum()),
                         n_b=int((labels_all == b_).sum()),
                         primary=primary))
    return rows


# ---------------------------------------------------------------------------
# method graph loaders
# ---------------------------------------------------------------------------
def load_saved_graph(name, path, prefix="graph_", graph_kind="field_graph"):
    z = np.load(path, allow_pickle=True)
    cells = np.asarray([str(c) for c in z["cells"]])
    G = load_sparse(z, prefix)
    log(f"{name}: saved {prefix}* graph nnz={G.nnz}; cells={len(cells)}")
    return G, cells, graph_kind


def build_cell2fate():
    """velocity graph from the saved cell2fate field + module connectivities."""
    import anndata as ad
    import burstkin

    z = np.load(ART["cell2fate_raw"], allow_pickle=True)
    genes = np.asarray(z["genes"]).astype(str)
    cells = np.asarray(z["cells"]).astype(str)
    V = load_sparse(z, "velocity_")
    Ms = np.asarray(z["ms"], dtype=np.float32)
    conn = load_sparse(z, "conn_")
    a = ad.AnnData(X=sp.csr_matrix((len(cells), len(genes)),
                                   dtype=np.float32))
    a.obs_names = cells
    a.var_names = genes
    a.layers["velocity"] = V
    a.layers["Ms"] = Ms
    a.var["velocity_genes"] = np.ones(len(genes), dtype=bool)
    a.obsp["connectivities"] = conn
    G = burstkin.velocity_graph(a, graph_key="connectivities", two_hop=True)
    log(f"cell2fate: field graph nnz={G.nnz} on {conn.nnz} connectivities")

    # Cross-check against the graph saved by evaluate_cell2fate.py.
    if ART["cell2fate_eval"].exists():
        ze = np.load(ART["cell2fate_eval"], allow_pickle=True)
        Ge = load_sparse(ze, "graph_")
        ce = np.asarray([str(c) for c in ze["cells"]])
        if not np.array_equal(ce, cells):
            raise ValueError("cell2fate evaluated npz cell order differs")
        if Ge.shape != G.shape:
            raise ValueError("cell2fate evaluated graph shape differs")
        d = (G - Ge)
        maxdiff = float(np.abs(d.data).max()) if d.nnz else 0.0
        log(f"cell2fate: cross-check vs saved evaluated graph "
            f"nnz={Ge.nnz}; max|diff|={maxdiff:.3e}; "
            f"support_diff={(G != Ge).nnz}")
        if maxdiff > 1e-6 or (G != Ge).nnz:
            raise ValueError("cell2fate rebuilt graph differs from saved "
                             "evaluated graph")
    return G, cells, "field_graph"


def build_scvelo_graphs(modes, n_jobs):
    """Rebuild the official scVelo velocity graphs from saved fields."""
    import importlib.util
    if not SCV_SCRIPT.exists():
        raise FileNotFoundError(SCV_SCRIPT)
    spec = importlib.util.spec_from_file_location(
        "run_official_scvelo", SCV_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    log("scVelo: building the official AnnData (preprocessing + moments)")
    a = mod.build_adata(DS)
    out = {}
    for mode in modes:
        saved = mod.load_saved_field(DS, mode)
        if saved is None:
            raise FileNotFoundError(
                f"scVelo saved field missing for {DS}/{mode}")
        b, meta = mod.run_mode_from_saved(a, DS, mode, n_jobs, saved=saved)
        G = sp.csr_matrix(b.uns["velocity_graph"])
        cells = np.asarray(b.obs_names).astype(str)
        exp = SCV_EXPECTED_NNZ.get(mode)
        if exp is not None and G.nnz != exp:
            raise ValueError(f"scVelo {mode}: graph nnz {G.nnz} != "
                             f"expected {exp}")
        log(f"scVelo_{mode}: rebuilt graph nnz={G.nnz} "
            f"(expected {exp}); umap_drift={meta['umap_drift']:.1e}; "
            f"vemb_drift={meta['velocity_umap_drift']:.1e}")
        out[mode] = (G, cells, "field_graph")
        del b
    del a
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-scvelo", action="store_true")
    ap.add_argument("--modes", nargs="+",
                    default=["deterministic", "stochastic", "dynamical"])
    ap.add_argument("--n-jobs", type=int, default=16)
    args = ap.parse_args()

    TAB.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    # Canonical cell order = the BurstKin field (the sanity-check anchor).
    zb = np.load(ART["burstkin"], allow_pickle=True)
    canonical = np.asarray([str(c) for c in zb["cells"]])
    del zb
    if canonical.size != 5475:
        raise ValueError(f"expected 5475 cells, got {canonical.size}")
    labels_all, mask, cats, pos = build_labels(canonical)
    log(f"labels: {len(cats)} testable group|zone; "
        f"{int((~mask).sum())} excluded cells; cells={canonical.size}")

    graphs = {}

    # -- saved artifact graphs ------------------------------------------------
    for name, key in [("BurstKin", "burstkin"),
                      ("velocyto", "velocyto"),
                      ("UniTVelo", "unitvelo"),
                      ("TopicVelo", "topicvelo")]:
        graphs[name] = load_saved_graph(name, ART[key])

    # TopicVelo native transition matrix (sensitivity).
    zt = np.load(ART["topicvelo"], allow_pickle=True)
    TM = load_sparse(zt, "TM_")
    tcells = np.asarray([str(c) for c in zt["cells"]])
    rs = np.asarray(TM.sum(1)).ravel()
    log(f"TopicVelo_TM: native transition matrix nnz={TM.nnz}; "
        f"rowsum min/max={rs.min():.6f}/{rs.max():.6f}; "
        f"min value={TM.data.min():.3e}")
    if TM.data.min() < -1e-6:
        raise ValueError("TopicVelo TM has negative entries")
    graphs["TopicVelo_TM"] = (TM, tcells, "native_TM")

    # -- cell2fate ------------------------------------------------------------
    graphs["cell2fate"] = build_cell2fate()

    # -- scVelo from-saved ----------------------------------------------------
    if not args.skip_scvelo:
        mods = build_scvelo_graphs(args.modes, args.n_jobs)
        for mode, payload in mods.items():
            graphs[f"scVelo_{mode}"] = payload

    # -- scoring --------------------------------------------------------------
    rows = []
    for name in graphs:
        G, cells, kind = graphs[name]
        log(f"scoring {name} ({kind}) ...")
        rows += score_graph(name, G, cells, canonical, labels_all, mask,
                            cats, pos, kind)
    edges = pd.DataFrame(rows)
    edges_path = TAB / "zone_all_methods_root.csv"
    edges.to_csv(edges_path, index=False)

    # -- summary --------------------------------------------------------------
    order = ["BurstKin", "velocyto", "UniTVelo", "TopicVelo", "TopicVelo_TM",
             "cell2fate", "scVelo_deterministic", "scVelo_stochastic",
             "scVelo_dynamical"]
    order = [m for m in order if m in set(edges["method"])]
    order += [m for m in edges["method"].unique() if m not in order]
    summ_rows = []
    for m in order:
        g = edges[edges["method"] == m]
        gp = g[g["primary"]]
        alla = status_counts(g)
        pra = status_counts(gp)
        summ_rows.append(dict(
            method=m,
            graph=g["graph"].iloc[0],
            all19_correct=alla["correct"],
            all19_reverse=alla["reverse"],
            all19_undirected=alla["undirected"],
            all19_not_testable=alla["not_testable"],
            primary15_correct=pra["correct"],
            primary15_reverse=pra["reverse"],
            primary15_undirected=pra["undirected"],
            primary15_not_testable=pra["not_testable"],
            paired_auc=paired_auc(gp["E_ab"], gp["E_ba"]),
            soft_auc=soft_auc(gp["E_ab"], gp["E_ba"]),
            paired_auc_all=paired_auc(g["E_ab"], g["E_ba"]),
            soft_auc_all=soft_auc(g["E_ab"], g["E_ba"]),
        ))
    summ = pd.DataFrame(summ_rows)
    summ_path = TAB / "zone_all_methods_root_summary.csv"
    summ.to_csv(summ_path, index=False)
    print("\n" + summ.to_string(index=False), flush=True)

    # -- sanity checks --------------------------------------------------------
    bk = summ[summ["method"] == "BurstKin"].iloc[0]
    checks = dict(
        all=(int(bk["all19_correct"]), int(bk["all19_reverse"]),
             int(bk["all19_undirected"]), int(bk["all19_not_testable"])),
        primary=(int(bk["primary15_correct"]), int(bk["primary15_reverse"]),
                 int(bk["primary15_undirected"]),
                 int(bk["primary15_not_testable"])),
    )
    log(f"BurstKin sanity: all={checks['all']} primary={checks['primary']} "
        f"paired_auc={bk['paired_auc']:.4f}")
    if checks["all"] != (17, 0, 2, 0):
        raise AssertionError(f"BurstKin all-19 mismatch: {checks['all']}")
    if checks["primary"] != (14, 0, 1, 0):
        raise AssertionError(f"BurstKin primary-15 mismatch: "
                             f"{checks['primary']}")
    if not np.isclose(bk["paired_auc"], 1.0, atol=1e-12):
        raise AssertionError(f"BurstKin paired AUC {bk['paired_auc']} != 1.0")

    if EXISTING_BURSTKIN.exists():
        old = pd.read_csv(EXISTING_BURSTKIN)
        bk_edges = edges[edges["method"] == "BurstKin"]
        cmp = old.merge(bk_edges, on=["group", "edge"],
                        suffixes=("_old", "_new"))
        if len(cmp) != 19:
            raise AssertionError("BurstKin per-edge merge did not cover 19")
        d_ab = float(np.nanmax(np.abs(cmp["E_ab_old"] - cmp["E_ab_new"])))
        d_ba = float(np.nanmax(np.abs(cmp["E_ba_old"] - cmp["E_ba_new"])))
        same_status = int((cmp["status_old"] == cmp["status_new"]).sum())
        log(f"BurstKin vs existing zone table: max|dE_ab|={d_ab:.3e}, "
            f"max|dE_ba|={d_ba:.3e}, status matched {same_status}/19")
        if d_ab > 1e-6 or d_ba > 1e-6 or same_status != 19:
            raise AssertionError("BurstKin does not reproduce the existing "
                                 "zone table")

    for m in order:
        g = edges[edges["method"] == m]
        nt = int((g["status"] == "not_testable").sum())
        if nt:
            log(f"WARNING {m}: {nt} not_testable edges")

    meta = dict(
        dataset=DS,
        methods=order,
        n_cells=int(canonical.size),
        n_testable_clusters=len(cats),
        n_excluded=int((~mask).sum()),
        primary_edges=N_PRIMARY,
        burstkin_sanity=dict(all=checks["all"],
                             primary=checks["primary"],
                             paired_auc=float(bk["paired_auc"])),
        scvelo_modes=args.modes if not args.skip_scvelo else [],
        runtime_s=round(time.time() - t_all, 1),
    )
    (LOGDIR / "zone_all_methods_root_meta.json").write_text(
        json.dumps(meta, indent=2))
    log(f"wrote {edges_path}, {summ_path}")
    log(f"done in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
