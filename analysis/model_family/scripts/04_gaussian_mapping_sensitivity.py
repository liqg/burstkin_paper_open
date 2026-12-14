#!/usr/bin/env python3
"""Gaussian-arm sensitivity to the log1p -> count mapping.

The Gaussian arm predicts ``m = E[log1p(Y)]`` with a constant residual
variance ``s2``.  The primary analysis maps it with the exact lognormal
moments of ``1 + Y`` (``mu = exp(m + s2/2) - 1``,
``var = (exp(s2) - 1) exp(2m + s2)``).  This script recomputes the same
held-out metrics under a naive mapping (``mu = expm1(m)`` and a delta-method
variance ``(1+mu)^2 s2``) without refitting, so the conclusion can be checked
against the mapping choice.

Output: tables/gaussian_mapping_sensitivity.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common
import evaluate
from local_models import GaussianLog1pPredictor

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results"
TABLE_DIR = ROOT / "tables"
CKPT_DIR = RESULT_DIR / "checkpoints"

KEYS = ("mean_gene_R", "mean_gene_slope", "mean_cell_R_median",
        "var_gene_R", "var_gene_slope", "var_cell_R_median",
        "variance_calibration_error", "common_nb2_logscore", "common_poisson_logscore",
        "native_logscore")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(common.DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    rows = []
    for dataset in args.datasets:
        adata = common.load_prepared(dataset)
        for seed in args.seeds:
            stem = f"{dataset}_gaussian_seed{seed}"
            summary_path = RESULT_DIR / f"{stem}_summary.json"
            ckpt_path = CKPT_DIR / f"{stem}.pt"
            if not ckpt_path.exists() or not summary_path.exists():
                print(f"[skip] missing {ckpt_path} or {summary_path}",
                      flush=True)
                continue
            with open(summary_path) as fh:
                summary = json.load(fh)
            sigma2 = float(summary["gaussian_sigma2"])
            net = GaussianLog1pPredictor(input_dim=31, hidden_dim=32)
            net.load_state_dict(torch.load(
                ckpt_path, map_location="cpu", weights_only=True))
            train_cells, held = common.split_cells(adata.n_obs, seed)
            for mapping in ("lognormal", "naive"):
                out = evaluate.evaluate_arm(
                    adata, net, "gaussian", held, device=args.device,
                    gaussian_sigma2=sigma2, gaussian_mapping=mapping)
                s = evaluate.summarise_genes(out, sigma2=sigma2)
                row = {"dataset": dataset, "seed": seed, "mapping": mapping,
                       "sigma2": sigma2}
                row.update({k: s[k] for k in KEYS})
                rows.append(row)
                print(f"[{dataset} seed={seed} {mapping}] "
                      f"common_nb2={s['common_nb2_logscore']:.4f} "
                      f"variance_calibration_error={s['variance_calibration_error']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / "gaussian_mapping_sensitivity.csv"
    df.to_csv(path, index=False)
    print(f"[write] {path}", flush=True)


if __name__ == "__main__":
    main()
