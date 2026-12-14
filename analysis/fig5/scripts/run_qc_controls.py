#!/usr/bin/env python3
"""M3: permutation controls for the five Fig5 QC arrows (Arabidopsis root).

The Fig5 panel-d QC score is the total transition mass between the cell_labels QC
niche (``leiden`` 11 + 12) and five fixed cell_labels target types:

    E_qt = sum G[QC -> target] / f_target
    E_tq = sum G[target -> QC] / f_QC

with ``f_X = n_X / n``.  The status rule is the frozen Fig5 rule
(ratio >= 1.3 and |E_qt - E_tq| > 0.05; no max(E) floor).  This script asks
whether the observed arrows are specific to the QC source and to the named
target, by scoring eight null models on the same five arrows.  Both the
frozen total-mass scale and the per-source-cell scale used by the CellRank
check are recorded.

Null models
-----------
1. ``label_global_composite``
   One global permutation of the joint (``leiden``, ``cell_type``)
   cell label pair.  Preserves the joint annotation contingency table, the
   QC/source sizes and the source-target disjointness.
2. ``label_global_target``
   Keep the real QC source; permute ``cell_type`` globally among the
   4,943 non-source cells.  Target sizes and source-target disjointness are
   preserved; the target identity is randomised.
3. ``source_shuffle_global``
   Keep the real target labels; draw 532 cells uniformly without replacement
   from the 4,135 non-target cells.  Tests whether the QC niche position is
   special relative to any non-target cell.
4. ``source_shuffle_meristem``
   Same, but draw the 532 cells from the 1,451 Meristem-zone non-target
   cells.  Tests whether QC is special beyond "any meristem cell".
5. ``label_within_zone``
   Keep the real QC source; permute ``cell_type`` within each zone among
   the non-source cells of that zone.  Target sizes, source-target
   disjointness and the zone composition of every target are preserved.
   This is a weak control: cell type is strongly nested in zone, so much of
   the spatial structure survives (quantified by the target-set Jaccard
   overlap recorded in the runs table).
6. ``random_field``
   Fresh N(0, 1) velocity matrix, 0.5 kNN smoothing with the h5ad
   ``connectivities``, real ``Ms``; rebuild the BurstKin velocity graph and
   score the real labels.
7. ``velocity_shuffle``
   Permute the real velocity gene columns, 0.5 kNN smoothing, real ``Ms``;
   rebuild the graph and score the real labels.
8. ``unspliced_shuffle``
   Permute each unspliced gene independently across cells, recompute ``Mu``
   with the scVelo moment normalisation, keep the real NB2D ``ne``/``var``
   and real ``Ms``; rebuild the graph and score the real labels.

Every replicate is an independent, absolute perturbation of the real input
(no cumulative or iterative resampling).  Each null has its own RNG stream
derived from the master seed, so changing ``N_PERM`` does not shift other
nulls, and the MEM18 control tables (seeds 20261120 / 20261121) cannot be
affected.  Nothing frozen is overwritten.

Outputs (under ``analysis/fig5/results/tables``):
    fig5_qc_controls_runs.csv
    fig5_qc_controls_summary.csv
    fig5_qc_controls_enrichment.csv
    fig5_qc_percell_methods.csv

The per-cell table is computed from the same eight method graphs as the
frozen Fig5 QC table (BurstKin field graph; saved external-method graphs;
scVelo graphs rebuilt from the saved scVelo fields; TopicVelo saved
velocity-field graph).  It also reports agreement with the independent
CellRank ``direct_qc_scale_check.csv``; the only known difference is
TopicVelo, whose CellRank check uses its native transition matrix rather
than its saved velocity-field graph.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

PAPER = Path(__file__).resolve().parents[3]
AN = PAPER / "analysis"
FIG5 = AN / "fig5"
TAB = FIG5 / "results/tables"
LOG_DIR = FIG5 / "logs"
LOG_PATH = LOG_DIR / "run_qc_controls.log"

TAG = "latest_nb2d_exact30_seed0"
FIELD = FIG5 / "results" / f"{TAG}_field.npz"
PRED = FIG5 / "results" / f"{TAG}_pred.npz"
PRE = Path(os.environ.get("ROOT_PRE_H5AD", "snrna_pre.h5ad"))
LABELS_CELL = FIG5 / "annotation/cell_labels.csv"
ANNOT = AN / "fig5/root_velo/inputs/cell_annotation.csv"
SCV_CACHE = AN / "cellrank_arabidopsis/cache"
OFF = AN / "edge_protocol"
CELLRANK_TAB = AN / "cellrank_arabidopsis/results/tables"

N_PERM = int(os.environ.get("N_PERM", "200"))
SEED = int(os.environ.get("SEED", "20261124"))

QC_CLUSTERS = (11, 12)
QC_TARGETS = [
    "Cortex (early/meristematic)",
    "Xylem",
    "Endodermis ERS+",
    "LRC/epidermis initial",
    "Vascular initial",
]
SCALES = ("total", "per_cell")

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

CONTROLS = [
    "label_global_composite",
    "label_global_target",
    "source_shuffle_global",
    "source_shuffle_meristem",
    "label_within_zone",
    "random_field",
    "velocity_shuffle",
    "unspliced_shuffle",
]
FIELD_CONTROLS = {"random_field", "velocity_shuffle", "unspliced_shuffle"}
LABEL_CONTROLS = {
    "label_global_composite", "label_global_target", "label_within_zone",
}

FROZEN = [
    TAB / "fig5_qc_methods.csv",
    TAB / "fig5_edges.csv",
    TAB / "fig5_controls_runs.csv",
    TAB / "fig5_controls_summary.csv",
    TAB / "fig5_controls_extra_runs.csv",
    TAB / "fig5_controls_extra_summary.csv",
    TAB / "fig5_controls_summary_all.csv",
    TAB / "fig5_mem18_edges.csv",
    TAB / "fig5_mem18_methods.csv",
    TAB / "fig5_mem18_fairness.csv",
    TAB / "fig5_edges.csv",
    TAB / "fig5_baseline_edges.csv",
    TAB / "fig5_ablation.csv",
    TAB / "direction_edges.csv",
    TAB / "fig5_zone_source_edges.csv",
    TAB / "velocity_direction_similarity.csv",
]

_LOG = None


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOG is not None:
        _LOG.write(line + "\n")
        _LOG.flush()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_hashes():
    return {str(p): sha256(p) for p in FROZEN if p.exists()}


def check_frozen(before):
    after = frozen_hashes()
    if before != after:
        changed = sorted(set(before) - set(after)) + sorted(
            k for k in before if k in after and before[k] != after[k])
        raise RuntimeError("frozen table changed: " + ", ".join(changed))
    log(f"frozen tables unchanged ({len(before)} files)")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(FIG5 / "scripts"))
from fig5_status_rule import status_e  # noqa: E402

sys.path.insert(0, str(AN / "fig5/root_velo/scripts"))
import mem_engine as M  # noqa: E402

sys.path.insert(0, str(PAPER))
import burstkin  # noqa: E402


# ---------------------------------------------------------------------------
# graph helpers
# ---------------------------------------------------------------------------
def load_sparse_npz(z, prefix="graph_"):
    shape = tuple(int(x) for x in z[prefix + "shape"])
    data = z[prefix + "data"]
    indices = z[prefix + "indices"]
    indptr = z[prefix + "indptr"]
    return sp.csr_matrix((data, indices, indptr), shape=shape)


def align_graph(G, cells, canonical):
    """Reorder a cell-cell graph to the canonical field cell order."""
    if np.array_equal(cells, canonical):
        return sp.csr_matrix(G)
    if set(cells.tolist()) != set(canonical.tolist()):
        raise ValueError("graph cell barcodes differ from the field")
    lookup = {c: i for i, c in enumerate(cells)}
    order = np.asarray([lookup[c] for c in canonical], dtype=np.int64)
    return sp.csr_matrix(G)[order][:, order]


def row_normalize(G):
    """Row-normalise a graph; zero-degree rows stay zero."""
    G = sp.csr_matrix(G, dtype=np.float64)
    rs = np.asarray(G.sum(1)).ravel()
    rs[rs == 0] = 1.0
    return (sp.diags(1.0 / rs) @ G).tocsr()


def score_both_scales(G, source_idx, targets, n_cells):
    """Score all five arrows on the total and per-source-cell scales."""
    G = sp.csr_matrix(G, dtype=np.float64)
    Gn = row_normalize(G)
    f_s = len(source_idx) / n_cells
    out = {}
    for scale, mat in (("total", G), ("per_cell", Gn)):
        rows = []
        for target, idx in targets.items():
            f_t = len(idx) / n_cells
            m_qt = float(mat[source_idx][:, idx].sum())
            m_tq = float(mat[idx][:, source_idx].sum())
            if scale == "per_cell":
                e_qt = (m_qt / len(source_idx)) / f_t
                e_tq = (m_tq / len(idx)) / f_s
            else:
                e_qt = m_qt / f_t
                e_tq = m_tq / f_s
            st, ratio = status_e(e_qt, e_tq)
            rows.append(dict(
                target=target, E_qt=e_qt, E_tq=e_tq, ratio=ratio,
                status=st, abs_diff=abs(e_qt - e_tq)))
        out[scale] = rows
    return out


def status_counts(rows):
    counts = {"correct": 0, "reverse": 0, "undirected": 0,
              "not_testable": 0}
    for r in rows:
        counts[r["status"]] += 1
    return counts


def sum_delta(rows):
    return float(sum(r["E_qt"] - r["E_tq"] for r in rows))


def jaccard(a, b):
    inter = np.intersect1d(a, b).size
    union = np.union1d(a, b).size
    return float(inter / union) if union else np.nan


def mean_target_jaccard(real_targets, targets):
    return float(np.mean([jaccard(real_targets[t], targets[t])
                          for t in QC_TARGETS]))


# ---------------------------------------------------------------------------
# data / graph loading
# ---------------------------------------------------------------------------
def load_data():
    field = np.load(FIELD, allow_pickle=True)
    pred = np.load(PRED, allow_pickle=True)
    pre = ad.read_h5ad(PRE)
    cells = np.asarray([str(c) for c in field["cells"]])
    genes = np.asarray([str(g) for g in field["genes"]])
    if not np.array_equal(cells, np.asarray(pre.obs_names, dtype=str)):
        raise RuntimeError("field/pre cell order differs")
    pre = pre[cells].copy()
    sel = np.array([pre.var_names.get_loc(g) for g in genes], dtype=int)
    adata = pre[:, sel].copy()
    adata.obsp["connectivities"] = pre.obsp["connectivities"].tocsr()
    adata.var["velocity_genes"] = True
    data = dict(
        field=field, pred=pred, pre=pre, cells=cells, genes=genes,
        sel=sel, adata=adata, n_cells=len(cells), n_genes=len(genes),
        conn=pre.obsp["connectivities"],
    )
    data["V"] = np.asarray(field["V"], dtype=np.float32)
    data["Ms"] = np.asarray(field["Ms"], dtype=np.float32)
    data["Mu"] = np.asarray(field["Mu"], dtype=np.float32)
    data["G_frozen"] = sp.csr_matrix(
        (field["graph_data"], field["graph_indices"],
         field["graph_indptr"]),
        shape=tuple(int(x) for x in field["graph_shape"]))
    adata.layers["Ms"] = data["Ms"]
    adata.layers["Mu"] = data["Mu"]
    return data


def load_labels(data):
    cell_labels = pd.read_csv(LABELS_CELL).set_index("barcode").loc[data["cells"]]
    ann = pd.read_csv(ANNOT, index_col=0).loc[data["cells"]]
    ct = cell_labels["cell_type"].astype(str).values
    nl = cell_labels["leiden"].values.astype(int)
    zone = ann["zone"].astype(str).values
    source_mask = np.isin(nl, QC_CLUSTERS)
    source_idx = np.where(source_mask)[0]
    targets = {t: np.where(ct == t)[0] for t in QC_TARGETS}
    data.update(dict(
        cell_labels=cell_labels, ann=ann, ct=ct, nl=nl, zone=zone,
        source_mask=source_mask, source_idx=source_idx, targets=targets,
    ))
    log(f"cell_labels QC source: {len(source_idx)} cells (leiden "
        f"{QC_CLUSTERS[0]}+{QC_CLUSTERS[1]})")
    log("target sizes: " + ", ".join(
        f"{t}={len(idx)}" for t, idx in targets.items()))
    log("source zones: " + str(pd.Series(zone[source_mask])
                               .value_counts().to_dict()))
    return data


def build_graph_from_field(adata, V, Ms):
    """Rebuild the BurstKin graph with the MEM18-control recipe."""
    adata.layers["velocity"] = np.asarray(V, dtype=np.float32)
    adata.layers["Ms"] = np.asarray(Ms, dtype=np.float32)
    return sp.csr_matrix(burstkin.velocity_graph(
        adata, vkey="velocity", xkey="Ms", graph_key="connectivities",
        two_hop=True, store=False))


def load_scvelo_graph(mode, canonical):
    """Load the cached scVelo direct graph or rebuild it from saved fields."""
    path = SCV_CACHE / f"direct_scvelo_{mode}_graph.npz"
    if path.exists():
        return sp.load_npz(path)
    log(f"scVelo_{mode}: cache missing, rebuilding from saved field")
    SCO = load_module("official_scvelo",
                      AN / "scvelo_official/run_official_scvelo.py")
    a = SCO.build_adata("arabidopsis_root")
    saved = SCO.load_saved_field("arabidopsis_root", mode)
    b, _ = SCO.run_mode_from_saved(
        a, "arabidopsis_root", mode, n_jobs=16, saved=saved)
    if not np.array_equal(np.asarray(a.obs_names).astype(str), canonical):
        raise RuntimeError(f"scVelo_{mode} cell order differs")
    G = sp.csr_matrix(b.uns["velocity_graph"])
    del b, a
    return G


def load_method_graphs(data):
    """Load the eight Fig5 method graphs, aligned to the field cell order."""
    EZ = load_module("eval_zone_methods",
                     OFF / "scripts/eval_zone_all_methods.py")
    cells = data["cells"]
    graphs = {"BurstKin": (data["G_frozen"], cells)}
    for name, key in (("velocyto", "velocyto"),
                      ("UniTVelo", "unitvelo"),
                      ("TopicVelo", "topicvelo"),
                      ("cell2fate", "cell2fate_eval")):
        G, cc, kind = EZ.load_saved_graph(name, EZ.ART[key])
        graphs[name] = (G, cc)
    for mode in ("stochastic", "deterministic", "dynamical"):
        graphs[f"scVelo_{mode}"] = (
            load_scvelo_graph(mode, cells), cells)
    return {m: (align_graph(G, cc, cells), cells)
            for m, (G, cc) in graphs.items()}


# ---------------------------------------------------------------------------
# run table / summaries
# ---------------------------------------------------------------------------
def run_rows(control, rep, rng_seed, graph_source, scored, source_idx,
             targets, target_jac, source_jac):
    counts = {s: status_counts(scored[s]) for s in SCALES}
    agg = {s: sum_delta(scored[s]) for s in SCALES}
    rows = []
    for scale in SCALES:
        for r in scored[scale]:
            rows.append(dict(
                control=control, rep=rep, rng_seed=rng_seed,
                graph_source=graph_source, scale=scale,
                target=r["target"],
                n_source=len(source_idx),
                n_target=len(targets[r["target"]]),
                E_qt=r["E_qt"], E_tq=r["E_tq"], ratio=r["ratio"],
                abs_diff=r["abs_diff"], status=r["status"],
                n_correct=counts[scale]["correct"],
                n_reverse=counts[scale]["reverse"],
                n_undirected=counts[scale]["undirected"],
                n_not_testable=counts[scale]["not_testable"],
                sum_delta=agg[scale],
                target_jaccard=target_jac,
                source_jaccard=source_jac,
            ))
    return rows


def make_summary(runs, real, real_rebuilt):
    rows = []
    for control in CONTROLS:
        obs_ctl = "real_rebuilt" if control in FIELD_CONTROLS else "real"
        obs_frame = real_rebuilt if obs_ctl == "real_rebuilt" else real
        for scale in SCALES:
            d = runs[(runs.control == control) & (runs.scale == scale)]
            obs_scale = obs_frame[obs_frame.scale == scale]
            for target in QC_TARGETS + ["AGGREGATE"]:
                if target == "AGGREGATE":
                    obs_row = obs_scale.iloc[0]
                    obs_metrics = {
                        "n_correct": float(obs_row["n_correct"]),
                        "n_reverse": float(obs_row["n_reverse"]),
                        "n_undirected": float(obs_row["n_undirected"]),
                        "sum_delta": float(obs_row["sum_delta"]),
                    }
                    dd = d.groupby("rep")[
                        ["n_correct", "n_reverse", "n_undirected",
                         "sum_delta"]].first()
                    null_metrics = {k: dd[k].to_numpy(dtype=float)
                                    for k in obs_metrics}
                else:
                    obs_row = obs_scale[obs_scale.target == target].iloc[0]
                    obs_metrics = {
                        "E_qt": float(obs_row["E_qt"]),
                        "E_tq": float(obs_row["E_tq"]),
                        "ratio": float(obs_row["ratio"]),
                        "delta": float(obs_row["E_qt"] - obs_row["E_tq"]),
                    }
                    dt = d[d.target == target]
                    null_metrics = {
                        "E_qt": dt["E_qt"].to_numpy(dtype=float),
                        "E_tq": dt["E_tq"].to_numpy(dtype=float),
                        "ratio": dt["ratio"].to_numpy(dtype=float),
                        "delta": (dt["E_qt"] - dt["E_tq"]).to_numpy(
                            dtype=float),
                    }
                for metric, obs in obs_metrics.items():
                    vals = null_metrics[metric]
                    vals = vals[np.isfinite(vals)]
                    p = ((np.sum(vals >= obs) + 1.0) / (len(vals) + 1.0)
                         if len(vals) else np.nan)
                    q = (np.quantile(vals, [0.025, 0.5, 0.975])
                         if len(vals) else [np.nan] * 3)
                    rows.append(dict(
                        scope="aggregate" if target == "AGGREGATE"
                        else "arrow",
                        control=control, scale=scale, target=target,
                        metric=metric, observed=obs,
                        observed_source=obs_ctl,
                        n_null=int(len(vals)),
                        null_mean=float(np.mean(vals)) if len(vals) else np.nan,
                        null_sd=(float(np.std(vals, ddof=1))
                                 if len(vals) > 1 else np.nan),
                        null_q025=float(q[0]), null_q50=float(q[1]),
                        null_q975=float(q[2]),
                        p_one_sided=float(p),
                    ))
    return pd.DataFrame(rows)


def make_enrichment(runs, real, real_rebuilt):
    rows = []
    for control in CONTROLS:
        obs_ctl = "real_rebuilt" if control in FIELD_CONTROLS else "real"
        obs_frame = real_rebuilt if obs_ctl == "real_rebuilt" else real
        for scale in SCALES:
            d = runs[(runs.control == control) & (runs.scale == scale)]
            obs_scale = obs_frame[obs_frame.scale == scale]
            for target in QC_TARGETS + ["AGGREGATE"]:
                if target == "AGGREGATE":
                    dt = d[d.target == QC_TARGETS[0]]
                    null_nc = dt["n_correct"].to_numpy(dtype=float)
                    null_nr = dt["n_reverse"].to_numpy(dtype=float)
                    null_nu = dt["n_undirected"].to_numpy(dtype=float)
                    null_sd = dt["sum_delta"].to_numpy(dtype=float)
                    obs_row = obs_scale.iloc[0]
                    obs = {
                        "n_correct": float(obs_row["n_correct"]),
                        "n_reverse": float(obs_row["n_reverse"]),
                        "n_undirected": float(obs_row["n_undirected"]),
                        "sum_delta": float(obs_row["sum_delta"]),
                    }
                    null = {
                        "n_correct": null_nc, "n_reverse": null_nr,
                        "n_undirected": null_nu, "sum_delta": null_sd,
                    }
                    frac = dict(null_frac_correct=np.nan,
                                null_frac_reverse=np.nan,
                                null_frac_undirected=np.nan)
                else:
                    dt = d[d.target == target]
                    obs_row = obs_scale[obs_scale.target == target].iloc[0]
                    obs = {
                        "E_qt": float(obs_row["E_qt"]),
                        "E_tq": float(obs_row["E_tq"]),
                        "ratio": float(obs_row["ratio"]),
                        "delta": float(obs_row["E_qt"] - obs_row["E_tq"]),
                    }
                    null = {
                        "E_qt": dt["E_qt"].to_numpy(dtype=float),
                        "E_tq": dt["E_tq"].to_numpy(dtype=float),
                        "ratio": dt["ratio"].to_numpy(dtype=float),
                        "delta": (dt["E_qt"] - dt["E_tq"]).to_numpy(
                            dtype=float),
                    }
                    n = len(dt)
                    frac = dict(
                        null_frac_correct=float(
                            (dt.status == "correct").sum() / n),
                        null_frac_reverse=float(
                            (dt.status == "reverse").sum() / n),
                        null_frac_undirected=float(
                            (dt.status == "undirected").sum() / n),
                    )
                jac_t = float(dt["target_jaccard"].mean())
                jac_s = float(dt["source_jaccard"].mean())
                for metric, obs_val in obs.items():
                    vals = null[metric]
                    vals = vals[np.isfinite(vals)]
                    mean = float(np.mean(vals)) if len(vals) else np.nan
                    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
                    p = ((np.sum(vals >= obs_val) + 1.0) / (len(vals) + 1.0)
                         if len(vals) else np.nan)
                    z = ((obs_val - mean) / sd
                         if np.isfinite(sd) and sd > 0 else np.nan)
                    fold = (obs_val / mean
                            if np.isfinite(mean) and mean != 0 else np.nan)
                    rows.append(dict(
                        scope="aggregate" if target == "AGGREGATE"
                        else "arrow",
                        control=control, scale=scale, target=target,
                        metric=metric, observed=obs_val,
                        observed_status=(str(obs_row["status"])
                                         if target != "AGGREGATE" else ""),
                        observed_source=obs_ctl,
                        n_null=int(len(vals)),
                        null_mean=mean, null_sd=sd,
                        null_q50=(float(np.quantile(vals, 0.5))
                                  if len(vals) else np.nan),
                        null_q95=(float(np.quantile(vals, 0.95))
                                  if len(vals) else np.nan),
                        fold_enrichment=fold, z_score=z,
                        p_one_sided=float(p),
                        **frac,
                        target_jaccard_mean=jac_t,
                        source_jaccard_mean=jac_s,
                    ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# per-cell all-method table
# ---------------------------------------------------------------------------
def build_percell_table(data, graphs):
    ref = pd.read_csv(TAB / "fig5_qc_methods.csv")
    chk_path = CELLRANK_TAB / "direct_qc_scale_check.csv"
    chk = pd.read_csv(chk_path) if chk_path.exists() else None
    rows = []
    for method in METHOD_ORDER:
        G, _ = graphs[method]
        scored = score_both_scales(
            G, data["source_idx"], data["targets"], data["n_cells"])
        raw = pd.DataFrame(scored["total"]).set_index("target")
        cell = pd.DataFrame(scored["per_cell"]).set_index("target")
        sub = ref[ref.method == method].set_index("target")
        if len(sub) != len(QC_TARGETS):
            raise RuntimeError(f"{method}: frozen QC rows missing")
        status_mismatch = int((raw.loc[QC_TARGETS, "status"]
                               != sub.loc[QC_TARGETS, "status"]).sum())
        rel_dev = float(np.max(np.abs(
            raw.loc[QC_TARGETS, "E_qt"] - sub.loc[QC_TARGETS, "E_qt"])
            / np.maximum(np.abs(sub.loc[QC_TARGETS, "E_qt"]), 1e-12)))
        rel_dev = max(rel_dev, float(np.max(np.abs(
            raw.loc[QC_TARGETS, "E_tq"] - sub.loc[QC_TARGETS, "E_tq"])
            / np.maximum(np.abs(sub.loc[QC_TARGETS, "E_tq"]), 1e-12))))
        if status_mismatch:
            raise RuntimeError(
                f"{method}: rebuilt QC status differs from frozen table")
        raw_counts = status_counts(scored["total"])
        cell_counts = status_counts(scored["per_cell"])
        row = dict(
            method=method, display=DISPLAY[method],
            n_arrows=len(QC_TARGETS),
            correct=cell_counts["correct"],
            reverse=cell_counts["reverse"],
            undirected=cell_counts["undirected"],
            not_testable=cell_counts["not_testable"],
            raw_correct=raw_counts["correct"],
            raw_reverse=raw_counts["reverse"],
            raw_undirected=raw_counts["undirected"],
            raw_not_testable=raw_counts["not_testable"],
            raw_status_mismatch_vs_frozen=status_mismatch,
            raw_E_max_rel_dev=rel_dev,
            raw_vs_percell_status_agreement=int(sum(
                raw.loc[t, "status"] == cell.loc[t, "status"]
                for t in QC_TARGETS)),
        )
        for t in QC_TARGETS:
            key = (t.replace("Cortex (early/meristematic)", "Cortex_early")
                   .replace("Endodermis ERS+", "Endodermis_ERS")
                   .replace("LRC/epidermis initial", "LRC_initial")
                   .replace("Vascular initial", "Vascular_initial")
                   .replace("Xylem", "Xylem")
                   .replace(" ", "_").replace("/", "_").replace("+", "pos"))
            row[f"status_{key}"] = str(cell.loc[t, "status"])
            row[f"ratio_{key}"] = float(cell.loc[t, "ratio"])
            row[f"E_qt_{key}"] = float(cell.loc[t, "E_qt"])
            row[f"E_tq_{key}"] = float(cell.loc[t, "E_tq"])
        if chk is not None:
            csub = chk[chk.method == method].set_index("target")
            row["cellrank_check_agreement"] = int(sum(
                str(cell.loc[t, "status"])
                == str(csub.loc[t, "status_cell_scale"])
                for t in QC_TARGETS))
        else:
            row["cellrank_check_agreement"] = np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    global _LOG
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _LOG = open(LOG_PATH, "w", encoding="utf-8")
    t_start = time.time()
    before = frozen_hashes()
    log(f"seed={SEED} n_perm={N_PERM} controls={len(CONTROLS)}")
    log(f"frozen files tracked: {len(before)}")

    data = load_data()
    load_labels(data)
    n = data["n_cells"]
    source_idx = data["source_idx"]
    targets = data["targets"]
    ct = data["ct"]
    nl = data["nl"]
    zone = data["zone"]
    source_mask = data["source_mask"]

    # ---- real (frozen) graph ------------------------------------------------
    real_scored = score_both_scales(
        data["G_frozen"], source_idx, targets, n)
    real_rows = run_rows(
        "real", 0, "", "frozen", real_scored, source_idx, targets,
        np.nan, np.nan)
    for scale in SCALES:
        log(f"real {scale}: " + str(status_counts(real_scored[scale])))
        for r in real_scored[scale]:
            log(f"  {scale} {r['target']}: E_qt={r['E_qt']:.6g} "
                f"E_tq={r['E_tq']:.6g} ratio={r['ratio']:.6g} "
                f"{r['status']}")

    # ---- graph rebuild check ------------------------------------------------
    t0 = time.time()
    G_rebuilt = build_graph_from_field(
        data["adata"], data["V"], data["Ms"])
    log(f"graph rebuild: {time.time() - t0:.2f}s; "
        f"nnz={G_rebuilt.nnz} (frozen {data['G_frozen'].nnz})")
    diff = (sp.csr_matrix(G_rebuilt, dtype=np.float64)
            - sp.csr_matrix(data["G_frozen"], dtype=np.float64))
    max_abs = float(np.abs(diff.data).max()) if diff.nnz else 0.0
    support_diff = int((G_rebuilt != data["G_frozen"]).nnz)
    log(f"graph rebuild vs frozen: max|diff|={max_abs:.6g}; "
        f"support_diff={support_diff}")
    rebuilt_scored = score_both_scales(
        G_rebuilt, source_idx, targets, n)
    for scale in SCALES:
        log(f"real_rebuilt {scale}: "
            + str(status_counts(rebuilt_scored[scale])))
        for r, rf in zip(rebuilt_scored[scale], real_scored[scale]):
            log(f"  {scale} {r['target']}: E_qt {rf['E_qt']:.6g} -> "
                f"{r['E_qt']:.6g}; E_tq {rf['E_tq']:.6g} -> "
                f"{r['E_tq']:.6g}; status {rf['status']} -> "
                f"{r['status']}")
    real_rebuilt_rows = run_rows(
        "real_rebuilt", 0, "", "rebuilt", rebuilt_scored, source_idx,
        targets, np.nan, np.nan)

    # ---- null controls ------------------------------------------------------
    run_records = list(real_rows) + list(real_rebuilt_rows)
    non_source = ~source_mask
    non_target = ~np.isin(ct, QC_TARGETS)
    src_global_pool = np.where(non_target)[0]
    src_meristem_pool = np.where((zone == "Meristem") & non_target)[0]
    zones = list(pd.unique(zone))
    log(f"source pools: global non-target={len(src_global_pool)}; "
        f"meristem non-target={len(src_meristem_pool)}")
    if len(src_global_pool) < len(source_idx):
        raise RuntimeError("global source pool smaller than QC source")
    if len(src_meristem_pool) < len(source_idx):
        raise RuntimeError("meristem source pool smaller than QC source")

    # unspliced-shuffle precomputation
    pred = data["pred"]
    r = np.asarray(pred["r"], dtype=np.float64)
    b = np.asarray(pred["b"], dtype=np.float64)
    if r.shape[1] != data["n_genes"]:
        pgenes = np.asarray([str(g) for g in pred["genes"]])
        pp = {g: i for i, g in enumerate(pgenes)}
        pc = np.array([pp[g] for g in data["genes"]], dtype=int)
        r, b = r[:, pc], b[:, pc]
    lib = np.asarray(pred["library_size"], dtype=np.float64)
    ts = float(np.asarray(pred["target_sum"]).ravel()[0])
    ratio = np.asarray(data["Mu"], dtype=np.float64).sum(0) / (
        np.asarray(data["Mu"], dtype=np.float64)
        + np.asarray(data["Ms"], dtype=np.float64) + 1e-10).sum(0)
    ne, var = M.nb2_ne_var(r, b, lib, ratio, ts)
    U = np.asarray(
        data["pre"].layers["unspliced"][:, data["sel"]].todense(),
        dtype=np.float64)
    ut_full = np.asarray(
        data["pre"].layers["unspliced"].sum(1)).ravel().astype(np.float64)
    u_sel = U.sum(1)
    W = M.moments_smoother(data["conn"])

    for ctrl_idx, control in enumerate(CONTROLS, start=1):
        rng = np.random.default_rng([SEED, ctrl_idx])
        seed_tag = f"{SEED}:{ctrl_idx}"
        t0 = time.time()
        counts_seen = {s: {"correct": 0, "reverse": 0, "undirected": 0,
                           "not_testable": 0} for s in SCALES}
        jac_t_list = []
        jac_s_list = []
        for rep in range(1, N_PERM + 1):
            tgt_jac = np.nan
            src_jac = np.nan
            if control == "label_global_composite":
                perm = rng.permutation(n)
                nl2, ct2 = nl[perm], ct[perm]
                S = np.where(np.isin(nl2, QC_CLUSTERS))[0]
                Ti = {t: np.where(ct2 == t)[0] for t in QC_TARGETS}
                tgt_jac = mean_target_jaccard(targets, Ti)
                src_jac = jaccard(source_idx, S)
                scored = score_both_scales(
                    data["G_frozen"], S, Ti, n)
                graph_source = "frozen"
            elif control == "label_global_target":
                ct2 = ct.copy()
                pool = np.where(non_source)[0]
                ct2[pool] = ct[pool][rng.permutation(len(pool))]
                S = source_idx
                Ti = {t: np.where(ct2 == t)[0] for t in QC_TARGETS}
                tgt_jac = mean_target_jaccard(targets, Ti)
                src_jac = 1.0
                scored = score_both_scales(
                    data["G_frozen"], S, Ti, n)
                graph_source = "frozen"
            elif control == "source_shuffle_global":
                S = rng.choice(src_global_pool, size=len(source_idx),
                               replace=False)
                Ti = targets
                tgt_jac = 1.0
                src_jac = jaccard(source_idx, S)
                scored = score_both_scales(
                    data["G_frozen"], S, Ti, n)
                graph_source = "frozen"
            elif control == "source_shuffle_meristem":
                S = rng.choice(src_meristem_pool, size=len(source_idx),
                               replace=False)
                Ti = targets
                tgt_jac = 1.0
                src_jac = jaccard(source_idx, S)
                scored = score_both_scales(
                    data["G_frozen"], S, Ti, n)
                graph_source = "frozen"
            elif control == "label_within_zone":
                ct2 = ct.copy()
                for zv in zones:
                    pool = np.where((zone == zv) & non_source)[0]
                    ct2[pool] = ct[pool][rng.permutation(len(pool))]
                S = source_idx
                Ti = {t: np.where(ct2 == t)[0] for t in QC_TARGETS}
                tgt_jac = mean_target_jaccard(targets, Ti)
                src_jac = 1.0
                scored = score_both_scales(
                    data["G_frozen"], S, Ti, n)
                graph_source = "frozen"
            elif control == "random_field":
                Vr = rng.normal(size=data["V"].shape).astype(np.float32)
                Vr = M.smooth_field(Vr, data["conn"], w=0.5)
                Gr = build_graph_from_field(
                    data["adata"], Vr, data["Ms"])
                scored = score_both_scales(Gr, source_idx, targets, n)
                graph_source = "rebuilt"
            elif control == "velocity_shuffle":
                perm = rng.permutation(data["n_genes"])
                Vp = np.asarray(data["V"][:, perm], dtype=np.float32)
                Vp = M.smooth_field(Vp, data["conn"], w=0.5)
                Gr = build_graph_from_field(
                    data["adata"], Vp, data["Ms"])
                scored = score_both_scales(Gr, source_idx, targets, n)
                graph_source = "rebuilt"
            elif control == "unspliced_shuffle":
                Ush = U.copy()
                for j in range(Ush.shape[1]):
                    Ush[:, j] = U[rng.permutation(n), j]
                ut = ut_full - u_sel + Ush.sum(1)
                ufn = np.median(ut) / np.where(ut > 0, ut, 1.0)
                Mu2 = np.asarray(W @ (Ush * ufn[:, None]),
                                 dtype=np.float32)
                Vr = (Mu2 - ne) / np.sqrt(var + 1.0)
                Vr = M.smooth_field(
                    np.nan_to_num(Vr).astype(np.float32),
                    data["conn"], w=0.5)
                Gr = build_graph_from_field(
                    data["adata"], Vr, data["Ms"])
                scored = score_both_scales(Gr, source_idx, targets, n)
                graph_source = "rebuilt"
            else:
                raise ValueError(control)

            for scale in SCALES:
                c = status_counts(scored[scale])
                for k in c:
                    counts_seen[scale][k] += c[k]
            if np.isfinite(tgt_jac):
                jac_t_list.append(tgt_jac)
            if np.isfinite(src_jac):
                jac_s_list.append(src_jac)
            run_records.extend(run_rows(
                control, rep, seed_tag, graph_source, scored, S, Ti,
                tgt_jac, src_jac))
            if rep % 25 == 0 or rep == N_PERM:
                log(f"{control} rep {rep}/{N_PERM}; "
                    f"total correct={counts_seen['total']['correct']}; "
                    f"per_cell correct={counts_seen['per_cell']['correct']}; "
                    f"elapsed={time.time() - t0:.1f}s")
        for scale in SCALES:
            log(f"{control} {scale} mean per rep: "
                + str({k: round(v / N_PERM, 3)
                       for k, v in counts_seen[scale].items()}))
        if jac_t_list:
            log(f"{control}: mean target Jaccard vs real = "
                f"{np.mean(jac_t_list):.4f}")
        if jac_s_list:
            log(f"{control}: mean source Jaccard vs real = "
                f"{np.mean(jac_s_list):.4f}")

    runs = pd.DataFrame(run_records)
    out_runs = TAB / "fig5_qc_controls_runs.csv"
    runs.to_csv(out_runs, index=False)
    log(f"wrote {out_runs} ({len(runs)} rows)")

    real = runs[(runs.control == "real") & (runs.rep == 0)]
    real_rebuilt = runs[(runs.control == "real_rebuilt")
                        & (runs.rep == 0)]
    summary = make_summary(runs, real, real_rebuilt)
    out_summary = TAB / "fig5_qc_controls_summary.csv"
    summary.to_csv(out_summary, index=False)
    log(f"wrote {out_summary} ({len(summary)} rows)")

    enrich = make_enrichment(runs, real, real_rebuilt)
    out_enrich = TAB / "fig5_qc_controls_enrichment.csv"
    enrich.to_csv(out_enrich, index=False)
    log(f"wrote {out_enrich} ({len(enrich)} rows)")

    # ---- per-cell all-method table -----------------------------------------
    graphs = load_method_graphs(data)
    percell = build_percell_table(data, graphs)
    out_percell = TAB / "fig5_qc_percell_methods.csv"
    percell.to_csv(out_percell, index=False)
    log(f"wrote {out_percell} ({len(percell)} rows)")
    for row in percell.itertuples(index=False):
        log(f"per-cell {row.method}: C/R/U "
            f"{row.correct}/{row.reverse}/{row.undirected}; raw "
            f"{row.raw_correct}/{row.raw_reverse}/{row.raw_undirected}; "
            f"cellrank agreement={row.cellrank_check_agreement}/5")
    best = percell.sort_values(
        ["correct", "reverse"], ascending=[False, True]).iloc[0]
    log(f"per-cell best by correct then fewest reverse: {best.method} "
        f"({best.correct}/{best.reverse}/{best.undirected})")

    # ---- headline control summary ------------------------------------------
    for scale in SCALES:
        e = enrich[(enrich.scope == "aggregate")
                   & (enrich.scale == scale)]
        log(f"aggregate n_correct ({scale}):")
        for ctrl in CONTROLS:
            row = e[(e.control == ctrl)
                    & (e.metric == "n_correct")].iloc[0]
            log(f"  {ctrl:26s} obs={row.observed:.0f} "
                f"null={row.null_mean:.2f} "
                f"q95={row.null_q95:.2f} p={row.p_one_sided:.4f}")

    check_frozen(before)
    log(f"total runtime {time.time() - t_start:.1f}s")
    log("done")
    _LOG.close()


if __name__ == "__main__":
    main()
