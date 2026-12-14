#!/usr/bin/env python3
"""M7: benchmark uncertainty and a pre-specified aggregate ranking.

This script is read-only with respect to all upstream velocity results.  It
assembles the frozen per-edge score tables, recomputes the two per-edge CBDir
profiles that were not stored per edge (BurstKin and TopicVelo, from their
saved ``.npz`` embeddings with the same ``burstkin.cross_boundary_correctness``
semantics used by the official evaluation), and writes three new tables:

    tables/final/per_edge_scores.csv
    tables/final/benchmark_uncertainty.csv
    tables/final/benchmark_sensitivity.csv

Statistical design (fixed before the resampling was run)
--------------------------------------------------------
* Truth set: ``tier == "T1" & direction_known & in_primary`` (32 edges:
  pancreas 7, dentategyrus 5, erythroid 4, gastrulation 10, bonemarrow 6).
* Pooled AUC: paired AUC over the concatenated 32 per-edge log-ratios,
  exactly the frozen ``paired_auc`` statistic.
* Pooled CBDir: mean over evaluable edges, exactly the frozen statistic.
* Pooled intervals: stratified edge bootstrap within dataset (edges
  resampled with replacement; the same resampled edge indices are used for
  every method), 10,000 draws, 2.5/97.5 percentile intervals.
* Aggregate ranking (primary): within-dataset fractional ranks with
  ``method="average"``, then the mean over the five datasets (each dataset
  weighted equally).  Scores are compared at 12-decimal precision so that
  mathematically equal values that differ only by floating-point round-off
  (for example 0.5833333333333333 vs 0.5833333333333334 = 7/12) are tied.
  Ranked values are the frozen per-dataset scores in
  ``auc_by_dataset.csv`` / ``cbdir_by_dataset.csv``; the per-edge table is
  verified against them within 1e-9.  Secondary: top-3 count, with top-3
  defined as average rank <= 3.0 (a tie spanning the top-3 boundary gets no
  top-3 credit; stated explicitly).  Primary aggregate: combined mean rank
  = mean of the AUC and CBDir mean ranks; the component ranks and top-3
  counts are decomposition metrics.  Dataset bootstrap intervals are coarse
  (five units).
* Sensitivity: leave-one-dataset-out jackknife of the pooled metrics; the
  31-edge common CBDir set; six-family collapse of the scVelo modes; the
  Fig. 3 min-rank rule; and the exact-stored-value tie rule (no rounding).

Only the eight method configurations in Fig. 3 are used; the duplicate
``edges_<ds>_deterministic.csv`` / ``edges_<ds>_dynamical.csv`` files under
``external/scvelo_modes`` are ignored.
"""
from __future__ import annotations

import time
from pathlib import Path

import anndata as ad
import burstkin
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

PROTO = Path(__file__).resolve().parents[1]
TAB = PROTO / "tables"
FINAL = TAB / "final"
RES = PROTO / "results"

DATASETS = ["pancreas", "dentategyrus", "erythroid", "gastrulation",
            "bonemarrow"]
# Eight configurations used in Fig. 3 (order is the protocol order).
METHODS = [
    "BurstKin",
    "scVelo",
    "scVelo_deterministic",
    "scVelo_dynamical",
    "velocyto",
    "UniTVelo",
    "cell2fate",
    "TopicVelo",
]
# Six method families: the official scVelo stochastic run represents scVelo.
FAMILY6 = ["BurstKin", "scVelo", "velocyto", "UniTVelo", "cell2fate",
           "TopicVelo"]
SCVELO_MODES = ["scVelo", "scVelo_deterministic", "scVelo_dynamical"]

EDGE_SOURCES = {
    "BurstKin": TAB / "edges_{ds}_BurstKin.csv",
    "scVelo": PROTO / "external/scvelo/tables/edges_{ds}_scVelo.csv",
    "scVelo_deterministic": PROTO / "external/scvelo_modes/tables/"
                                  "edges_{ds}_scVelo_deterministic.csv",
    "scVelo_dynamical": PROTO / "external/scvelo_modes/tables/"
                              "edges_{ds}_scVelo_dynamical.csv",
    "velocyto": PROTO / "external/velocyto/tables/edges_{ds}_velocyto.csv",
    "UniTVelo": PROTO / "external/unitvelo/tables/edges_{ds}_UniTVelo.csv",
    "cell2fate": PROTO / "external/cell2fate/tables/"
                        "edges_{ds}_cell2fate.csv",
    "TopicVelo": TAB / "edges_{ds}_TopicVelo.csv",
}

# Methods whose per-edge CBDir is not stored in the CSV and is recomputed
# from results/<ds>_<method>.npz.
NPZ_CBDIR = {"BurstKin", "TopicVelo"}

SEED = 20261124
N_BOOT = 10000
GATE_TOL = 1e-9


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_truth() -> pd.DataFrame:
    truth = pd.read_csv(PROTO / "inputs/edge_truth_all.csv")
    for col in ["direction_known", "in_primary", "in_secondary_T2"]:
        truth[col] = truth[col].astype(bool)
    truth = truth[truth["tier"].eq("T1") & truth["direction_known"]
                  & truth["in_primary"]].copy()
    ds_order = {d: i for i, d in enumerate(DATASETS)}
    truth["_ds_order"] = truth["dataset"].map(ds_order)
    truth = truth.sort_values(["_ds_order", "edge_id"]).drop(
        columns="_ds_order").reset_index(drop=True)
    counts = truth["dataset"].value_counts().to_dict()
    expected = {"pancreas": 7, "dentategyrus": 5, "erythroid": 4,
                "gastrulation": 10, "bonemarrow": 6}
    if counts != expected:
        raise SystemExit(f"truth edge counts {counts} != {expected}")
    log(f"truth: {len(truth)} T1 primary edges {counts}")
    return truth


def recompute_npz_cbdir(method: str, ds: str,
                        pairs: list[tuple[str, str]]) -> np.ndarray:
    """Per-edge CBDir for BurstKin/TopicVelo from the saved npz embedding."""
    z = np.load(RES / f"{ds}_{method}.npz", allow_pickle=True)
    cells = np.asarray(z["cells"]).astype(str)
    clusters = np.asarray(z["clusters"]).astype(str)
    x_umap = np.asarray(z["x_umap"], dtype=np.float32)
    velocity_umap = np.asarray(z["velocity_umap"], dtype=np.float32)
    knn = np.asarray(z["knn30"], dtype=np.int64)
    for src, tgt in pairs:
        if src not in set(clusters) or tgt not in set(clusters):
            raise SystemExit(
                f"{ds}/{method}: truth cluster {src!r}->{tgt!r} absent")
    e = ad.AnnData(X=sp.csr_matrix((len(cells), 1), dtype=np.float32))
    e.obs_names = cells
    e.obs["clusters"] = pd.Categorical(clusters)
    e.obsm["X_umap"] = x_umap
    e.obsm["velocity_umap"] = velocity_umap
    e.uns["neighbors"] = {"indices": knn}
    scores, mean_cbd = burstkin.cross_boundary_correctness(
        e, "clusters", "burst_velocity", pairs,
        velocity_embedding_key="velocity_umap")
    vals = np.asarray([scores[p] for p in pairs], dtype=float)
    log(f"  {method}/{ds}: CBDir={mean_cbd:.6f}; "
        f"{int(np.isfinite(vals).sum())}/{len(pairs)} evaluable")
    return vals


def build_per_edge(truth: pd.DataFrame) -> pd.DataFrame:
    """Assemble the frozen per-edge scores for all eight configurations."""
    truth_key = {
        (str(r.dataset), int(r.edge_id)): (str(r.source), str(r.target))
        for r in truth.itertuples(index=False)
    }
    records = []
    for method in METHODS:
        log(f"loading {method}")
        frames = []
        for ds in DATASETS:
            path = Path(str(EDGE_SOURCES[method]).format(ds=ds))
            if not path.exists():
                raise SystemExit(f"missing edge table {path}")
            df = pd.read_csv(path)
            if "dataset" not in df.columns:
                df["dataset"] = ds
            df["dataset"] = df["dataset"].astype(str)
            frames.append(df)
        table = pd.concat(frames, ignore_index=True)
        if table.duplicated(["dataset", "edge_id"]).any():
            raise SystemExit(f"{method}: duplicate (dataset, edge_id) rows")
        keys = set(zip(table["dataset"].astype(str),
                       table["edge_id"].astype(int)))
        if keys != set(truth_key):
            raise SystemExit(
                f"{method}: edge keys differ from the 32 truth edges")
        for ds in DATASETS:
            sub = truth[truth["dataset"].eq(ds)].sort_values("edge_id")
            pairs = [(str(r.source), str(r.target))
                     for r in sub.itertuples(index=False)]
            npz_vals = None
            if method in NPZ_CBDIR:
                npz_vals = recompute_npz_cbdir(method, ds, pairs)
            for k, r in enumerate(sub.itertuples(index=False)):
                eid = int(r.edge_id)
                row = table[(table["dataset"].astype(str).eq(ds))
                            & (table["edge_id"].astype(int).eq(eid))]
                if len(row) != 1:
                    raise SystemExit(
                        f"{method}/{ds}/edge {eid}: {len(row)} rows")
                row = row.iloc[0]
                if (str(row["source"]), str(row["target"])) != \
                        (str(r.source), str(r.target)):
                    raise SystemExit(
                        f"{method}/{ds}/edge {eid}: source/target mismatch")
                lr = float(row["log_ratio"])
                if not np.isfinite(lr):
                    raise SystemExit(f"{method}/{ds}/edge {eid}: bad log_ratio")
                if method in NPZ_CBDIR:
                    cb = float(npz_vals[k])
                else:
                    cb = float(row["cbdir"])
                records.append(dict(
                    dataset=ds,
                    edge_id=eid,
                    source=str(r.source),
                    target=str(r.target),
                    method=method,
                    log_ratio=lr,
                    cbdir=cb,
                    cbdir_evaluable=bool(np.isfinite(cb)),
                ))
    out = pd.DataFrame.from_records(records, columns=[
        "dataset", "edge_id", "source", "target", "method",
        "log_ratio", "cbdir", "cbdir_evaluable"])
    out["_ds_order"] = out["dataset"].map(
        {d: i for i, d in enumerate(DATASETS)})
    out["_method_order"] = out["method"].map(
        {m: i for i, m in enumerate(METHODS)})
    out = out.sort_values(["_ds_order", "edge_id", "_method_order"],
                          kind="stable").drop(
        columns=["_ds_order", "_method_order"]).reset_index(drop=True)
    return out


def wide_from_per_edge(per_edge: pd.DataFrame, truth: pd.DataFrame):
    """Return log-ratio and CBDir matrices aligned to the canonical edges."""
    edge_order = [(str(r.dataset), int(r.edge_id))
                  for r in truth.itertuples(index=False)]
    lr = np.full((len(edge_order), len(METHODS)), np.nan)
    cb = np.full((len(edge_order), len(METHODS)), np.nan)
    for j, method in enumerate(METHODS):
        sub = per_edge[per_edge["method"].eq(method)].set_index(
            ["dataset", "edge_id"])
        lr[:, j] = sub.loc[edge_order, "log_ratio"].to_numpy(float)
        cb[:, j] = sub.loc[edge_order, "cbdir"].to_numpy(float)
    return lr, cb


def paired_auc_observed(scores: np.ndarray) -> float:
    """Frozen paired AUC: P(s_i + s_j > 0) + 0.5 P(s_i + s_j == 0)."""
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return float("nan")
    d = s[:, None] + s[None, :]
    return float((np.count_nonzero(d > 0)
                  + 0.5 * np.count_nonzero(d == 0)) / d.size)


def paired_auc_vector(scores: np.ndarray, draw_idx: np.ndarray,
                      chunk: int = 1000) -> np.ndarray:
    """Paired AUC for every bootstrap draw; scores is length n_edges."""
    s = np.asarray(scores, dtype=float)
    n = s.size
    out = np.empty(draw_idx.shape[0], dtype=float)
    for start in range(0, draw_idx.shape[0], chunk):
        sl = slice(start, min(start + chunk, draw_idx.shape[0]))
        S = s[draw_idx[sl]]
        d = S[:, :, None] + S[:, None, :]
        out[sl] = (np.count_nonzero(d > 0, axis=(1, 2))
                   + 0.5 * np.count_nonzero(d == 0, axis=(1, 2))) / (n * n)
    return out


def percentile_ci(draws: np.ndarray, level: float = 95.0):
    lo, hi = np.percentile(draws, [(100.0 - level) / 2.0,
                                   100.0 - (100.0 - level) / 2.0])
    return float(lo), float(hi)


def rank_stats(values: np.ndarray, method_names: list[str],
               decimals: int | None = 12):
    """Within-row fractional ranks (higher value = rank 1).

    Scores are rounded to ``decimals`` decimal places before ranking, so
    that values equal up to floating-point round-off are treated as ties.
    ``decimals=None`` ranks the exact stored values.
    """
    arr = values if decimals is None else np.round(values, decimals)
    df = pd.DataFrame(arr, columns=method_names)
    ranks = df.rank(axis=1, ascending=False, method="average").to_numpy()
    return (ranks, ranks.mean(axis=0), (ranks <= 3.0).sum(axis=0))


def min_rank_stats(values: np.ndarray, method_names: list[str]):
    """Fig. 3 rule: exact stored values, min ranks for ties."""
    df = pd.DataFrame(values, columns=method_names)
    ranks = df.rank(axis=1, ascending=False, method="min").to_numpy()
    return (ranks, ranks.mean(axis=0), (ranks <= 3).sum(axis=0))


def jackknife_se(loo: np.ndarray) -> float:
    x = np.asarray(loo, dtype=float)
    n = x.size
    return float(np.sqrt((n - 1.0) / n * np.sum((x - x.mean()) ** 2)))


def load_frozen():
    """Canonical frozen pooled and per-dataset point estimates."""
    frozen = pd.read_csv(FINAL / "pooled_macro.csv")
    pooled = frozen[frozen["dataset"].eq("POOLED")].set_index("method").loc[
        METHODS]
    auc_by = pd.read_csv(FINAL / "auc_by_dataset.csv",
                         index_col=0).loc[DATASETS, METHODS]
    cbdir_by = pd.read_csv(FINAL / "cbdir_by_dataset.csv",
                           index_col=0).loc[DATASETS, METHODS]
    return (pooled, auc_by.to_numpy(dtype=float),
            cbdir_by.to_numpy(dtype=float))


def gate_against_frozen(lr: np.ndarray, cb: np.ndarray,
                        ds_index: np.ndarray, pooled: pd.DataFrame,
                        auc_ds: np.ndarray, cb_ds: np.ndarray) -> None:
    """Abort if the frozen pooled (and per-dataset) values do not reproduce."""
    failures = []
    for j, method in enumerate(METHODS):
        auc = paired_auc_observed(lr[:, j])
        cbdir = float(np.nanmean(cb[:, j]))
        fa = float(pooled.loc[method, "auc"])
        fc = float(pooled.loc[method, "CBDir"])
        if abs(auc - fa) > GATE_TOL:
            failures.append(f"{method} pooled AUC {auc!r} != {fa!r}")
        if abs(cbdir - fc) > GATE_TOL:
            failures.append(f"{method} pooled CBDir {cbdir!r} != {fc!r}")
    for ds_i, ds in enumerate(DATASETS):
        mask = np.array([d == ds_i for d in ds_index])
        for j, method in enumerate(METHODS):
            auc = paired_auc_observed(lr[mask, j])
            cbdir = float(np.nanmean(cb[mask, j]))
            fa = float(auc_ds[ds_i, j])
            fc = float(cb_ds[ds_i, j])
            if abs(auc - fa) > GATE_TOL:
                failures.append(
                    f"{method}/{ds} AUC {auc!r} != {fa!r}")
            if abs(cbdir - fc) > GATE_TOL:
                failures.append(
                    f"{method}/{ds} CBDir {cbdir!r} != {fc!r}")
    if failures:
        print("\n".join("GATE FAIL: " + f for f in failures))
        raise SystemExit("frozen-value gate failed")
    log("gate PASS: pooled and per-dataset AUC/CBDir reproduce all frozen "
        f"values within {GATE_TOL:g}")


def main() -> None:
    t0 = time.time()
    truth = load_truth()
    ds_index = np.asarray(
        [DATASETS.index(str(d)) for d in truth["dataset"]], dtype=np.int64)

    per_edge = build_per_edge(truth)
    lr, cb = wide_from_per_edge(per_edge, truth)
    if not np.isfinite(lr).all():
        raise SystemExit("non-finite log_ratio in the assembled table")
    pooled_frozen, auc_ds, cb_ds = load_frozen()
    gate_against_frozen(lr, cb, ds_index, pooled_frozen, auc_ds, cb_ds)

    per_edge_path = FINAL / "per_edge_scores.csv"
    per_edge.to_csv(per_edge_path, index=False)
    log(f"wrote {per_edge_path} ({len(per_edge)} rows)")

    n_edges = lr.shape[0]
    n_methods = len(METHODS)

    # ------------------------------------------------------------------
    # Point estimates: the canonical frozen values (verified by the gate)
    # ------------------------------------------------------------------
    pooled_auc = pooled_frozen["auc"].to_numpy(dtype=float)
    pooled_cb = pooled_frozen["CBDir"].to_numpy(dtype=float)
    cb_eval = np.isfinite(cb).sum(axis=0)
    frozen_eval = pooled_frozen["n_edges_cbdir_evaluable"].to_numpy(int)
    if not np.array_equal(cb_eval, frozen_eval):
        raise SystemExit(
            f"evaluable CBDir counts {cb_eval} != frozen {frozen_eval}")
    # sanity: formula equals sklearn for the observed table
    for j in range(n_methods):
        y = np.r_[np.ones(n_edges), np.zeros(n_edges)]
        ref = roc_auc_score(y, np.r_[lr[:, j], -lr[:, j]])
        if abs(ref - pooled_auc[j]) > GATE_TOL:
            raise SystemExit(f"paired AUC formula mismatch for {METHODS[j]}")

    # Per-dataset ranks: frozen values, average ranks at 12-decimal ties.
    ranks_auc, mean_rank_auc, top3_auc = rank_stats(auc_ds, METHODS)
    ranks_cb, mean_rank_cb, top3_cb = rank_stats(cb_ds, METHODS)
    combined_rank = 0.5 * (mean_rank_auc + mean_rank_cb)

    # ------------------------------------------------------------------
    # Bootstrap resampling
    # ------------------------------------------------------------------
    rng_edge = np.random.default_rng(SEED)
    draw_idx = np.empty((N_BOOT, n_edges), dtype=np.int32)
    for b in range(N_BOOT):
        pos = 0
        for d in range(len(DATASETS)):
            block = np.flatnonzero(ds_index == d)
            draw_idx[b, pos:pos + block.size] = rng_edge.choice(
                block, block.size, replace=True)
            pos += block.size
    if pos != n_edges:
        raise SystemExit("bootstrap draw did not cover all edges")

    boot_auc = np.empty((N_BOOT, n_methods))
    boot_cb = np.empty((N_BOOT, n_methods))
    for j in range(n_methods):
        boot_auc[:, j] = paired_auc_vector(lr[:, j], draw_idx)
        boot_cb[:, j] = np.nanmean(cb[draw_idx, j], axis=1)
    log(f"edge bootstrap done ({N_BOOT} draws)")

    rng_ds = np.random.default_rng(SEED + 1)
    draw_ds = rng_ds.integers(0, len(DATASETS), size=(N_BOOT, len(DATASETS)))
    boot_mean_rank_auc = ranks_auc[draw_ds].mean(axis=1)
    boot_mean_rank_cb = ranks_cb[draw_ds].mean(axis=1)
    boot_combined = 0.5 * (boot_mean_rank_auc + boot_mean_rank_cb)
    boot_top3_auc = (ranks_auc[draw_ds] <= 3.0).sum(axis=1)
    boot_top3_cb = (ranks_cb[draw_ds] <= 3.0).sum(axis=1)
    log("dataset bootstrap done")

    # ------------------------------------------------------------------
    # benchmark_uncertainty.csv
    # ------------------------------------------------------------------
    unc_rows: list[dict] = []

    def add_unc(analysis, method, metric, estimate, low, high, n_boot,
                n_units, coarse, notes, comparator=""):
        unc_rows.append(dict(
            analysis=analysis, method=method, comparator=comparator,
            metric=metric, estimate=float(estimate), ci_low=float(low),
            ci_high=float(high), n_boot=int(n_boot), n_units=int(n_units),
            coarse=bool(coarse), notes=notes))

    for j, method in enumerate(METHODS):
        lo, hi = percentile_ci(boot_auc[:, j])
        add_unc("pooled_edge_bootstrap", method, "pooled_auc",
                pooled_auc[j], lo, hi, N_BOOT, n_edges, False,
                "stratified edge bootstrap within dataset; same resampled "
                "edges for all methods; frozen paired-AUC statistic")
        lo, hi = percentile_ci(boot_cb[:, j])
        add_unc("pooled_edge_bootstrap", method, "pooled_cbdir",
                pooled_cb[j], lo, hi, N_BOOT, int(cb_eval[j]), False,
                "stratified edge bootstrap within dataset; NaN CBDir edges "
                "excluded within each draw")
        for metric, est, draws, n_units, notes in [
                ("mean_auc_rank", mean_rank_auc[j], boot_mean_rank_auc[:, j],
                 len(DATASETS),
                 "average within-dataset ranks (ties fractional), equal "
                 "dataset weights; only five datasets, coarse"),
                ("auc_top3_count", top3_auc[j], boot_top3_auc[:, j],
                 len(DATASETS),
                 "datasets with average rank <= 3.0; only five datasets, "
                 "coarse"),
                ("mean_cbdir_rank", mean_rank_cb[j], boot_mean_rank_cb[:, j],
                 len(DATASETS),
                 "average within-dataset ranks (ties fractional), equal "
                 "dataset weights; only five datasets, coarse"),
                ("cbdir_top3_count", top3_cb[j], boot_top3_cb[:, j],
                 len(DATASETS),
                 "datasets with average rank <= 3.0; only five datasets, "
                 "coarse"),
                ("mean_combined_rank", combined_rank[j],
                 boot_combined[:, j], len(DATASETS),
                 "mean of the AUC and CBDir mean ranks; only five datasets, "
                 "coarse")]:
            lo, hi = percentile_ci(draws)
            add_unc("dataset_bootstrap", method, metric, est, lo, hi,
                    N_BOOT, n_units, True, notes)

    # Paired differences against the closest competitor on each metric.
    comparisons = [
        ("pooled_auc", "cell2fate", boot_auc[:, METHODS.index("cell2fate")],
         pooled_auc[METHODS.index("cell2fate")], n_edges, False,
         "closest competitor = highest pooled AUC among the other methods"),
        ("pooled_cbdir", "velocyto",
         boot_cb[:, METHODS.index("velocyto")],
         pooled_cb[METHODS.index("velocyto")],
         int(cb_eval[METHODS.index("velocyto")]), False,
         "closest competitor = highest pooled CBDir among the other methods"),
        ("mean_auc_rank", "cell2fate",
         boot_mean_rank_auc[:, METHODS.index("cell2fate")],
         mean_rank_auc[METHODS.index("cell2fate")], len(DATASETS), True,
         "closest competitor = best mean AUC rank among the other methods"),
        ("mean_cbdir_rank", "velocyto",
         boot_mean_rank_cb[:, METHODS.index("velocyto")],
         mean_rank_cb[METHODS.index("velocyto")], len(DATASETS), True,
         "closest competitor = best mean CBDir rank among the other methods"),
        ("mean_combined_rank", "cell2fate",
         boot_combined[:, METHODS.index("cell2fate")],
         combined_rank[METHODS.index("cell2fate")], len(DATASETS), True,
         "closest competitor = best combined mean rank among the other "
         "methods"),
    ]
    bk = METHODS.index("BurstKin")
    for metric, comp, comp_draws, comp_est, n_units, coarse, why in \
            comparisons:
        if metric == "pooled_auc":
            bk_draws = boot_auc[:, bk]
            bk_est = pooled_auc[bk]
        elif metric == "pooled_cbdir":
            bk_draws = boot_cb[:, bk]
            bk_est = pooled_cb[bk]
        elif metric == "mean_auc_rank":
            bk_draws = boot_mean_rank_auc[:, bk]
            bk_est = mean_rank_auc[bk]
        elif metric == "mean_cbdir_rank":
            bk_draws = boot_mean_rank_cb[:, bk]
            bk_est = mean_rank_cb[bk]
        else:
            bk_draws = boot_combined[:, bk]
            bk_est = combined_rank[bk]
        diff = bk_draws - comp_draws
        lo, hi = percentile_ci(diff)
        overlaps = "includes 0" if lo <= 0 <= hi else "excludes 0"
        add_unc("paired_difference", "BurstKin", metric,
                bk_est - comp_est, lo, hi, N_BOOT, n_units, coarse,
                f"BurstKin minus {comp}; {why}; 95% interval {overlaps}",
                comparator=comp)

    uncertainty = pd.DataFrame(unc_rows, columns=[
        "analysis", "method", "comparator", "metric", "estimate",
        "ci_low", "ci_high", "n_boot", "n_units", "coarse", "notes"])
    unc_path = FINAL / "benchmark_uncertainty.csv"
    uncertainty.to_csv(unc_path, index=False)
    log(f"wrote {unc_path} ({len(uncertainty)} rows)")

    # ------------------------------------------------------------------
    # benchmark_sensitivity.csv
    # ------------------------------------------------------------------
    sens_rows: list[dict] = []

    def add_sens(analysis, method, metric, value, reference=np.nan,
                 delta=np.nan, loo_min=np.nan, loo_max=np.nan,
                 loo_min_dataset="", loo_max_dataset="",
                 jackknife=np.nan, n_units=np.nan, n_methods=n_methods,
                 detail=""):
        sens_rows.append(dict(
            analysis=analysis, method=method, metric=metric,
            value=float(value), reference=float(reference) if
            np.isfinite(reference) else np.nan,
            delta=float(delta) if np.isfinite(delta) else np.nan,
            loo_min=float(loo_min) if np.isfinite(loo_min) else np.nan,
            loo_max=float(loo_max) if np.isfinite(loo_max) else np.nan,
            loo_min_dataset=loo_min_dataset,
            loo_max_dataset=loo_max_dataset,
            jackknife_se=float(jackknife) if np.isfinite(jackknife) else np.nan,
            n_units=int(n_units) if np.isfinite(n_units) else np.nan,
            n_methods=int(n_methods), detail=detail))

    # Leave-one-dataset-out re-estimates of the pooled metrics.
    loo_auc = {m: [] for m in METHODS}
    loo_cb = {m: [] for m in METHODS}
    for d, ds in enumerate(DATASETS):
        keep = ds_index != d
        for j, method in enumerate(METHODS):
            loo_auc[method].append(paired_auc_observed(lr[keep, j]))
            loo_cb[method].append(float(np.nanmean(cb[keep, j])))
    for j, method in enumerate(METHODS):
        for metric, full, vals, n_units in [
                ("pooled_auc", pooled_auc[j], loo_auc[method], n_edges),
                ("pooled_cbdir", pooled_cb[j], loo_cb[method],
                 int(cb_eval[j]))]:
            vals = np.asarray(vals)
            imin, imax = int(np.argmin(vals)), int(np.argmax(vals))
            add_sens(
                "leave_one_dataset_out", method, metric, full,
                loo_min=vals[imin], loo_max=vals[imax],
                loo_min_dataset=DATASETS[imin],
                loo_max_dataset=DATASETS[imax],
                jackknife=jackknife_se(vals), n_units=len(DATASETS),
                detail="jackknife over five datasets; loo_min/loo_max are "
                       "leave-one-out re-estimates, not a confidence interval")

    # 31-edge common CBDir sensitivity.
    common_mask = np.isfinite(cb).all(axis=1)
    common_edges = int(common_mask.sum())
    if common_edges != 31:
        raise SystemExit(
            f"expected 31 common evaluable edges, got {common_edges}")
    excluded = [
        f"{DATASETS[int(ds_index[i])]}/edge {int(truth.iloc[i]['edge_id'])}"
        for i in np.flatnonzero(~common_mask)]
    common_cb = np.array([np.nanmean(cb[common_mask, j])
                          for j in range(n_methods)])
    cb_ds_common = np.empty_like(cb_ds)
    for d in range(len(DATASETS)):
        mask = (ds_index == d) & common_mask
        for j in range(n_methods):
            cb_ds_common[d, j] = float(np.nanmean(cb[mask, j]))
    _, mean_rank_cb_common, _ = rank_stats(cb_ds_common, METHODS)
    for j, method in enumerate(METHODS):
        add_sens("common31_cbdir", method, "pooled_cbdir",
                 common_cb[j], reference=pooled_cb[j],
                 delta=common_cb[j] - pooled_cb[j], n_units=common_edges,
                 detail="common evaluable CBDir set for all eight methods; "
                        f"excluded: {', '.join(excluded)}")
        add_sens("common31_cbdir", method, "mean_cbdir_rank",
                 mean_rank_cb_common[j], reference=mean_rank_cb[j],
                 delta=mean_rank_cb_common[j] - mean_rank_cb[j],
                 n_units=len(DATASETS),
                 detail="per-dataset CBDir means recomputed on the common "
                        "31-edge set, then averaged across datasets")

    # Six-family collapse of the scVelo modes.
    fam_idx = [METHODS.index(m) for m in FAMILY6]
    scv_modes_idx = [METHODS.index(m) for m in SCVELO_MODES]
    scv_pos = FAMILY6.index("scVelo")
    variants = {}
    for rule in ["primary", "best", "mean"]:
        auc6 = auc_ds[:, fam_idx].copy()
        cb6 = cb_ds[:, fam_idx].copy()
        if rule == "primary":
            pass
        elif rule == "best":
            auc6[:, scv_pos] = np.max(auc_ds[:, scv_modes_idx], axis=1)
            cb6[:, scv_pos] = np.max(cb_ds[:, scv_modes_idx], axis=1)
        else:
            auc6[:, scv_pos] = np.mean(auc_ds[:, scv_modes_idx], axis=1)
            cb6[:, scv_pos] = np.mean(cb_ds[:, scv_modes_idx], axis=1)
        _, mra, t3a = rank_stats(auc6, FAMILY6)
        _, mrc, t3c = rank_stats(cb6, FAMILY6)
        variants[rule] = dict(mean_auc_rank=mra, mean_cbdir_rank=mrc,
                              mean_combined_rank=0.5 * (mra + mrc),
                              auc_top3_count=t3a, cbdir_top3_count=t3c)
    ref_metrics = {
        "mean_auc_rank": mean_rank_auc,
        "mean_cbdir_rank": mean_rank_cb,
        "mean_combined_rank": combined_rank,
        "auc_top3_count": top3_auc,
        "cbdir_top3_count": top3_cb,
    }
    for rule, label in [
            ("primary", "family6_primary"),
            ("best", "family6_scvelo_best"),
            ("mean", "family6_scvelo_mean")]:
        for j, method in enumerate(FAMILY6):
            for metric in ref_metrics:
                value = variants[rule][metric][j]
                reference = ref_metrics[metric][METHODS.index(method)]
                add_sens(
                    label, method, metric, value, reference=reference,
                    delta=value - reference, n_units=len(DATASETS),
                    n_methods=len(FAMILY6),
                    detail="six method families (scVelo represented by the "
                           "official stochastic run)"
                           if rule == "primary" else
                           "six method families; scVelo value is the "
                           f"per-dataset {rule} of stochastic, deterministic "
                           "and dynamical modes (sensitivity, not a method)")

    # Fig. 3 min-rank rule versus the primary average-rank rule.
    _, min_mean_auc, min_top3_auc = min_rank_stats(auc_ds, METHODS)
    _, min_mean_cb, min_top3_cb = min_rank_stats(cb_ds, METHODS)
    min_combined = 0.5 * (min_mean_auc + min_mean_cb)
    for j, method in enumerate(METHODS):
        for metric, value, reference in [
                ("mean_auc_rank", min_mean_auc[j], mean_rank_auc[j]),
                ("mean_cbdir_rank", min_mean_cb[j], mean_rank_cb[j]),
                ("mean_combined_rank", min_combined[j], combined_rank[j]),
                ("auc_top3_count", min_top3_auc[j], top3_auc[j]),
                ("cbdir_top3_count", min_top3_cb[j], top3_cb[j])]:
            add_sens(
                "rank_rule_min", method, metric, value, reference=reference,
                delta=value - reference, n_units=len(DATASETS),
                detail="Fig. 3 min-rank ties versus the primary "
                       "average/fractional-rank rule")

    # Exact-stored-value tie rule (no rounding) versus the primary rounded
    # rule.  This is the rule implied by ranking the frozen CSV values
    # bit-for-bit and is reported only as a sensitivity.
    _, exact_mean_auc, exact_top3_auc = rank_stats(
        auc_ds, METHODS, decimals=None)
    _, exact_mean_cb, exact_top3_cb = rank_stats(
        cb_ds, METHODS, decimals=None)
    exact_combined = 0.5 * (exact_mean_auc + exact_mean_cb)
    for j, method in enumerate(METHODS):
        for metric, value, reference in [
                ("mean_auc_rank", exact_mean_auc[j], mean_rank_auc[j]),
                ("mean_cbdir_rank", exact_mean_cb[j], mean_rank_cb[j]),
                ("mean_combined_rank", exact_combined[j], combined_rank[j]),
                ("auc_top3_count", exact_top3_auc[j], top3_auc[j]),
                ("cbdir_top3_count", exact_top3_cb[j], top3_cb[j])]:
            add_sens(
                "rank_ties_exact", method, metric, value,
                reference=reference, delta=value - reference,
                n_units=len(DATASETS),
                detail="exact stored values, no rounding (one-ULP float "
                       "differences can split mathematically equal scores); "
                       "primary rule rounds to 12 decimals")

    sensitivity = pd.DataFrame(sens_rows, columns=[
        "analysis", "method", "metric", "value", "reference", "delta",
        "loo_min", "loo_max", "loo_min_dataset", "loo_max_dataset",
        "jackknife_se", "n_units", "n_methods", "detail"])
    sens_path = FINAL / "benchmark_sensitivity.csv"
    sensitivity.to_csv(sens_path, index=False)
    log(f"wrote {sens_path} ({len(sensitivity)} rows)")

    # ------------------------------------------------------------------
    # Console summary (compact; the README carries the full numbers)
    # ------------------------------------------------------------------
    print("\nPooled metrics (95% edge-bootstrap intervals)")
    for j, method in enumerate(METHODS):
        la, ha = percentile_ci(boot_auc[:, j])
        lc, hc = percentile_ci(boot_cb[:, j])
        print(f"  {method:22s} AUC {pooled_auc[j]:.4f} "
              f"[{la:.4f}, {ha:.4f}]  "
              f"CBDir {pooled_cb[j]:.4f} [{lc:.4f}, {hc:.4f}] "
              f"(n={cb_eval[j]})")
    print("\nWithin-dataset average ranks (dataset-bootstrap 95% intervals)")
    for j, method in enumerate(METHODS):
        la, ha = percentile_ci(boot_mean_rank_auc[:, j])
        lc, hc = percentile_ci(boot_mean_rank_cb[:, j])
        lb, hb = percentile_ci(boot_combined[:, j])
        print(f"  {method:22s} AUC {mean_rank_auc[j]:.2f} "
              f"[{la:.2f}, {ha:.2f}]  CBDir {mean_rank_cb[j]:.2f} "
              f"[{lc:.2f}, {hc:.2f}]  combined {combined_rank[j]:.2f} "
              f"[{lb:.2f}, {hb:.2f}]  top3 {top3_auc[j]}/{top3_cb[j]}")
    print("\nPaired differences (BurstKin minus closest competitor)")
    for row in uncertainty[uncertainty["analysis"].eq("paired_difference")] \
            .itertuples(index=False):
        print(f"  {row.metric:20s} vs {row.comparator:10s} "
              f"{row.estimate:+.4f} [{row.ci_low:+.4f}, "
              f"{row.ci_high:+.4f}] {row.notes.split(';')[-1].strip()}")
    print("\nFamily-six mean ranks")
    for j, method in enumerate(FAMILY6):
        print(f"  {method:22s} AUC {variants['primary']['mean_auc_rank'][j]:.2f}"
              f"  CBDir {variants['primary']['mean_cbdir_rank'][j]:.2f}"
              f"  combined {variants['primary']['mean_combined_rank'][j]:.2f}")
    print(f"\nDone in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
