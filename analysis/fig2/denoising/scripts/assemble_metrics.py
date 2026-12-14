#!/usr/bin/env python3
"""Assemble Fig. 3 metric tables and the per-dataset QC table.

Inputs
  results/tables/real_<ds>.csv, results/tables/null_<ds>.csv
  results/matrices/null/<ds>/null_sim.json, null_train.json
  logs/*.log (only to recover wall-clock times)

Outputs
  results/tables/fig3_summary.csv   dataset, method, real, null, gap
  results/tables/null_summary.csv   dataset, method, real, null
  results/tables/qc.csv
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import fig3_core as C


def log_seconds(ds, step):
    path = C.LOGS / f"{step}_{ds}.log"
    if not path.exists():
        return np.nan
    txt = path.read_text()
    m = re.findall(r"done in ([\d.]+)s", txt)
    return float(m[-1]) if m else np.nan


def main():
    C.ensure_dirs()
    rows = []
    null_rows = []
    qc_rows = []
    for ds in C.DATASETS:
        real = pd.read_csv(C.TABLES / f"real_{ds}.csv")
        null = pd.read_csv(C.TABLES / f"null_{ds}.csv")
        m = real.merge(null[["dataset", "method", "null"]],
                       on=["dataset", "method"], how="inner")
        if len(m) != len(C.METHODS):
            raise SystemExit(f"{ds}: expected {len(C.METHODS)} rows, got {len(m)}")
        m["gap"] = m["real"] - m["null"]
        m = m[["dataset", "method", "real", "null", "gap", "n_genes"]]
        rows.append(m)
        null_rows.append(m[["dataset", "method", "real", "null"]])

        sim = json.load(open(C.MATRICES / "null" / ds / "null_sim.json"))
        tr = json.load(open(C.MATRICES / "null" / ds / "null_train.json"))
        qc_rows.append(dict(
            dataset=ds,
            n_cells=sim["n_cells"], n_genes_filtered=sim["n_genes"],
            n_universe=int(m["n_genes"].iloc[0]),
            n_baseline_genes=len(C.baseline_genes(ds)),
            target_sum=sim["target_sum"],
            null_nnz=sim["nnz"], null_zero_fraction=sim["zero_fraction"],
            null_rowsum_lib_r=sim["rowsum_corr_with_real_lib"],
            n_train_genes=tr.get("n_train_genes"),
            n_steps=tr.get("n_steps"),
            loss_first=tr.get("loss_first"), loss_last=tr.get("loss_last"),
            loss_last10_mean=tr.get("loss_last10_mean"),
            n_bad_genes=tr.get("n_bad_genes"),
            train_status=tr.get("status"),
            real_seconds=log_seconds(ds, "compute_real"),
            sim_seconds=sim["seconds"],
            preprocess_seconds=tr.get("time_preprocess_s"),
            train_seconds=tr.get("time_train_s"),
            predict_seconds=tr.get("time_predict_s"),
            null_metrics_seconds=log_seconds(ds, "metrics_null"),
        ))

    summary = pd.concat(rows, ignore_index=True)
    summary.to_csv(C.TABLES / "fig3_summary.csv", index=False)
    pd.concat(null_rows, ignore_index=True).to_csv(
        C.TABLES / "null_summary.csv", index=False)
    qc = pd.DataFrame(qc_rows)
    qc.to_csv(C.TABLES / "qc.csv", index=False)

    print("\nmedian |r| summary (real / null / gap):")
    for ds in C.DATASETS:
        print(f"\n{ds}")
        sub = summary[summary.dataset == ds].set_index("method").reindex(C.METHODS)
        for meth in C.METHODS:
            r = sub.loc[meth]
            print(f"  {meth:9s} real={r['real']:.4f} null={r['null']:.4f} "
                  f"gap={r['gap']:+.4f}")

    print("\nmean gap per method:")
    mean_gap = summary.groupby("method")["gap"].mean().reindex(C.METHODS)
    for meth, v in mean_gap.items():
        print(f"  {meth:9s} {v:+.4f}")

    # rank of BurstKin per dataset
    wins = 0
    for ds in C.DATASETS:
        sub = summary[summary.dataset == ds]
        top = sub.sort_values("gap", ascending=False).iloc[0]
        if top["method"] == "BurstKin":
            wins += 1
        print(f"  {ds}: top gap = {top['method']} ({top['gap']:+.4f})")
    print(f"\nBurstKin highest in {wins}/{len(C.DATASETS)} datasets")
    print(f"\nwrote {C.TABLES / 'fig3_summary.csv'}")
    print(f"wrote {C.TABLES / 'null_summary.csv'}")
    print(f"wrote {C.TABLES / 'qc.csv'}")


if __name__ == "__main__":
    main()
