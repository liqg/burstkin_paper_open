#!/usr/bin/env python3
"""Collect S6 run summaries into tables.

Outputs
-------
tables/universe.csv
    Exact cell/gene universe and 80/20 split sizes per dataset.
tables/metrics_by_run.csv
    One row per dataset x arm x seed with every scalar metric.
tables/metrics_summary.csv
    Mean and SD over seeds for every dataset x arm x metric (long format).
tables/metrics_summary_wide.csv
    Same information in wide format (mean +/- SD strings) for reading.
tables/paired_deltas.csv
    Per-gene paired differences in held-out common NB2 log score (and variance_calibration_error
    proxy |ln pred/obs var|) between arms, summarised over seeds.

All code is English only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import common

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results"
TABLE_DIR = ROOT / "tables"

ARM_ORDER = ("nb2d", "bp3r", "poisson", "gaussian", "gaussian_norm")
DATASET_ORDER = ("nasc", "e14")

METRICS = (
    "mean_cell_R_median", "mean_cell_slope_median",
    "mean_gene_R", "mean_gene_slope", "mean_gene_ratio_median",
    "mean_abs_log10_ratio_median",
    "var_gene_R", "var_gene_slope", "var_ratio_median",
    "var_abs_log_ratio_median", "variance_calibration_error",
    "var_cell_R_median", "var_cell_slope_median",
    "common_nb2_logscore", "common_poisson_logscore", "native_logscore",
    "gaussian_sigma2",
)

META = (
    "dataset", "dataset_label", "arm", "seed", "n_train", "n_held",
    "n_genes", "target_sum", "fit_seconds", "eval_seconds",
    "max_steps", "n_genes_step", "n_cells_step", "min_pcnt", "lr",
    "l2_lambda", "smooth_lambda", "native_bp",
    "burstkin_version", "torch_version", "python_version", "command",
)


def load_summaries() -> pd.DataFrame:
    rows = []
    for path in sorted(RESULT_DIR.glob("*_summary.json")):
        with open(path) as fh:
            row = json.load(fh)
        rows.append(row)
    if not rows:
        raise SystemExit("no *_summary.json files found; run run_arm.py first")
    df = pd.DataFrame(rows)
    df["dataset"] = pd.Categorical(df["dataset"], DATASET_ORDER, ordered=True)
    df["arm"] = pd.Categorical(df["arm"], ARM_ORDER, ordered=True)
    return df.sort_values(["dataset", "arm", "seed"]).reset_index(drop=True)


def build_universe() -> pd.DataFrame:
    rows = []
    for name in DATASET_ORDER:
        with open(common.DATA_VERIFICATION) as fh:
            entries = {e["dataset"]: e for e in json.load(fh)}
        e = entries[name]
        info = common.DATASET_INFO[name]
        rows.append({
            "dataset": name,
            "dataset_label": info["label"],
            "source_h5ad": str(common.PROCESSED_DIR / f"{name}.h5ad"),
            "n_cells": e["n_cells"],
            "n_genes": e["n_genes"],
            "n_hvg": e["n_hvg"],
            "n_training_genes_min_pcnt_0.02": e["training_genes_min_pcnt_0.02"],
            "target_sum": e["target_sum"],
            "counts_nnz": e["counts_nnz"],
            "counts_density": e["counts_density"],
            "feature_n_neighbors": e["feature_n_neighbors"],
            "neighbor_means_neighbors": e["neighbor_means_neighbors"],
            "train_cells_seed0": int(round(0.8 * e["n_cells"])),
            "held_cells_seed0": int(round(0.2 * e["n_cells"])),
        })
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (dataset, arm), grp in df.groupby(["dataset", "arm"], observed=True):
        for metric in METRICS:
            vals = grp[metric].to_numpy(dtype=float)
            finite = vals[np.isfinite(vals)]
            out.append({
                "dataset": dataset,
                "dataset_label": grp["dataset_label"].iloc[0],
                "arm": arm,
                "metric": metric,
                "mean": float(np.mean(finite)) if finite.size else np.nan,
                "sd": (float(np.std(finite, ddof=1))
                       if finite.size > 1 else np.nan),
                "n_seeds": int(finite.size),
            })
    summary = pd.DataFrame(out)
    summary["dataset"] = pd.Categorical(summary["dataset"], DATASET_ORDER,
                                        ordered=True)
    summary["arm"] = pd.Categorical(summary["arm"], ARM_ORDER, ordered=True)
    return summary.sort_values(["dataset", "metric", "arm"]).reset_index(drop=True)


def wide_summary(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, metric), grp in summary.groupby(["dataset", "metric"],
                                                  observed=True):
        row = {"dataset": dataset, "metric": metric}
        for _, r in grp.iterrows():
            if np.isfinite(r["sd"]):
                row[r["arm"]] = f"{r['mean']:.4g} +/- {r['sd']:.3g}"
            elif np.isfinite(r["mean"]):
                row[r["arm"]] = f"{r['mean']:.4g}"
            else:
                row[r["arm"]] = "NA"
        rows.append(row)
    return pd.DataFrame(rows)


def _load_gene_scores(dataset: str, arm: str, seed: int, key: str):
    path = RESULT_DIR / f"{dataset}_{arm}_seed{seed}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as npz:
        return np.asarray(npz[key], dtype=np.float64)


def paired_deltas(df: pd.DataFrame) -> pd.DataFrame:
    comparisons = (
        ("bp3r", "nb2d"), ("gaussian", "nb2d"), ("poisson", "nb2d"),
        ("gaussian_norm", "nb2d"), ("gaussian_norm", "gaussian"),
        ("bp3r", "gaussian"), ("nb2d", "gaussian"), ("poisson", "gaussian"),
        ("bp3r", "poisson"), ("bp3r", "gaussian_norm"),
    )
    keys = {
        "common_nb2_logscore": "nb2_logscore",
        "var_abs_log_ratio": "var_abs_log_ratio",
    }
    rows = []
    for dataset in DATASET_ORDER:
        seeds = sorted(df.loc[df["dataset"] == dataset, "seed"].unique())
        for arm_a, arm_b in comparisons:
            for metric, key in keys.items():
                deltas, fracs = [], []
                for seed in seeds:
                    a = _load_gene_scores(dataset, arm_a, int(seed), key)
                    b = _load_gene_scores(dataset, arm_b, int(seed), key)
                    if a is None or b is None:
                        continue
                    ok = np.isfinite(a) & np.isfinite(b)
                    if ok.sum() == 0:
                        continue
                    d = a[ok] - b[ok]
                    if metric == "var_abs_log_ratio":
                        # For |log error| lower is better, so flip the sign
                        # to keep "positive = arm A better" for both metrics.
                        d = -d
                    deltas.append(float(np.mean(d)))
                    fracs.append(float((d > 0).mean()))
                if not deltas:
                    continue
                rows.append({
                    "dataset": dataset,
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "metric": metric,
                    "delta_mean": float(np.mean(deltas)),
                    "delta_sd": (float(np.std(deltas, ddof=1))
                                 if len(deltas) > 1 else np.nan),
                    "frac_genes_a_better": float(np.mean(fracs)),
                    "n_seeds": len(deltas),
                    "positive_means": ("higher log score"
                                       if metric == "common_nb2_logscore"
                                       else "lower variance |log error|"),
                })
    return pd.DataFrame(rows)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    universe = build_universe()
    universe.to_csv(TABLE_DIR / "universe.csv", index=False)

    df = load_summaries()
    df.to_csv(TABLE_DIR / "metrics_by_run.csv", index=False)
    summary = summarise(df)
    summary.to_csv(TABLE_DIR / "metrics_summary.csv", index=False)
    wide_summary(summary).to_csv(TABLE_DIR / "metrics_summary_wide.csv",
                                 index=False)
    deltas = paired_deltas(df)
    deltas.to_csv(TABLE_DIR / "paired_deltas.csv", index=False)
    print(f"[collect] {len(df)} runs, {len(summary)} summary rows -> {TABLE_DIR}",
          flush=True)
    print(wide_summary(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
