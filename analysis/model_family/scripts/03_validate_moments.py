#!/usr/bin/env python3
"""Validate the S6 evaluation against the package predictor and an independent
Beta-Poisson quadrature.

Checks
------
1. NB2D / BP3R: our blockwise moments from the checkpoint agree with the
   package ``burstkin.predict.predict`` layers (r/b or kon/koff/ksyn).
2. BP3R: ``evaluate.logp_bp`` (analytic 1F1) agrees with the independent
   Gauss-Legendre quadrature integrator on held-out parameter draws.
3. Gaussian: the discretised log1p-Normal PMF sums to one over y = 0..Y_MAX.

Output: results/moment_validation.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from burstkin.features import get_feature_extractor
from burstkin.models import BetaPoissonIntegratorQuad, sckModel
from burstkin.predict import predict

import common
import evaluate

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results"
CKPT_DIR = RESULT_DIR / "checkpoints"


def _load_package_model(dataset: str, arm: str, seed: int):
    name = "NB2D" if arm == "nb2d" else "BP3R"
    adata = common.load_prepared(dataset)
    target = float(adata.uns["burstkin_target_sum"])
    model = sckModel(name=name, input_dim=31, target_sum=target)
    path = CKPT_DIR / f"{dataset}_{arm}_seed{seed}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.model.load_state_dict(state)
    model.model.eval()
    return adata, model, target


def validate_package_arm(dataset: str, arm: str, seed: int,
                         n_genes: int = 20, n_cells: int = 200,
                         seed_data: int = 123) -> dict:
    adata, model, target = _load_package_model(dataset, arm, seed)
    rng = np.random.default_rng(seed_data)
    genes = np.sort(rng.choice(adata.n_vars, size=n_genes, replace=False))
    cells = np.sort(rng.choice(adata.n_obs, size=n_cells, replace=False))
    predict(adata, model, all_genes=genes, n_jobs=2, fast_threads=4)
    extractor = get_feature_extractor("v3")(adata)
    mom = evaluate.moments_for_block(
        adata, model.model, arm, cells, genes, extractor, device="cpu")
    scale = common.depth_scale(adata, cells)[None, :]

    if arm == "nb2d":
        r = np.asarray(adata.layers["r"])[cells][:, genes].T
        b = np.asarray(adata.layers["b"])[cells][:, genes].T
        mu = r * b * scale
        var = mu + mu ** 2 / np.maximum(r, 1e-12)
    else:
        kon = np.asarray(adata.layers["kon"])[cells][:, genes].T
        koff = np.asarray(adata.layers["koff"])[cells][:, genes].T
        ksyn = np.asarray(adata.layers["ksyn"])[cells][:, genes].T
        lam = ksyn * scale
        denom = kon + koff
        mu = lam * kon / np.maximum(denom, 1e-12)
        var = mu + lam ** 2 * kon * koff / (
            np.maximum(denom, 1e-12) ** 2 * (denom + 1.0))

    def _rel(a, b):
        denom = np.maximum(np.abs(b), 1e-12)
        return float(np.max(np.abs(a - b) / denom))

    return {
        "dataset": dataset,
        "arm": arm,
        "seed": seed,
        "n_genes": int(n_genes),
        "n_cells": int(n_cells),
        "mu_max_rel_diff": _rel(mom["mu"], mu),
        "var_max_rel_diff": _rel(mom["var"], var),
    }


def validate_bp_quadrature(n: int = 400, seed: int = 7,
                           reasonable: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    if reasonable:
        kon = 10 ** rng.uniform(-1.0, 1.0, n)
        koff = 10 ** rng.uniform(-1.0, 1.0, n)
        ksyn = 10 ** rng.uniform(-1.0, 1.0, n)
        scale = 10 ** rng.uniform(-0.5, 0.5, n)
        x = rng.integers(0, 25, n).astype(np.float64)
    else:
        kon = 10 ** rng.uniform(-1.5, 2.0, n)
        koff = 10 ** rng.uniform(-1.5, 2.0, n)
        ksyn = 10 ** rng.uniform(-1.0, 2.5, n)
        scale = 10 ** rng.uniform(-1.0, 1.0, n)
        x = rng.integers(0, 40, n).astype(np.float64)
    analytic = evaluate.logp_bp(x, kon, koff, ksyn, scale)
    quad = BetaPoissonIntegratorQuad(n_nodes=96)
    with torch.no_grad():
        prob = quad(
            torch.from_numpy(kon), torch.from_numpy(koff),
            torch.from_numpy(ksyn * scale), torch.from_numpy(x)).numpy()
    log_quad = np.log(np.clip(prob, 1e-300, 1.0))
    diff = np.abs(analytic - log_quad)
    return {
        "n": int(n),
        "grid": "reasonable" if reasonable else "wide",
        "median_abs_log_diff": float(np.median(diff)),
        "max_abs_log_diff": float(np.max(diff)),
        "p95_abs_log_diff": float(np.quantile(diff, 0.95)),
    }


def validate_gaussian_pmf(n: int = 200, seed: int = 11,
                          y_max: int = 20000) -> dict:
    rng = np.random.default_rng(seed)
    m = rng.uniform(-2.0, 5.0, n)
    sigma2 = rng.uniform(0.05, 2.0, n)
    y = np.arange(0, y_max + 1, dtype=np.float64)[None, :]
    # sigma2 is scalar in the function signature; test each row separately.
    totals = []
    for i in range(n):
        lp = evaluate.logp_gaussian_log1p(
            y.ravel(), np.full(y.shape[1], m[i]), sigma2[i])
        totals.append(float(np.exp(lp).sum()))
    totals = np.asarray(totals)
    return {
        "n": int(n),
        "min_pmf_sum": float(totals.min()),
        "max_pmf_sum": float(totals.max()),
        "max_abs_sum_minus_one": float(np.max(np.abs(totals - 1.0))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="e14")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = {
        "package_moments": [],
        "bp_quadrature_wide": validate_bp_quadrature(reasonable=False),
        "bp_quadrature_reasonable": validate_bp_quadrature(reasonable=True),
        "gaussian_pmf": validate_gaussian_pmf(),
    }
    for arm in ("nb2d", "bp3r"):
        if (CKPT_DIR / f"{args.dataset}_{arm}_seed{args.seed}.pt").exists():
            out["package_moments"].append(
                validate_package_arm(args.dataset, arm, args.seed))
    path = RESULT_DIR / "moment_validation.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2), flush=True)
    print(f"[write] {path}", flush=True)


if __name__ == "__main__":
    main()
