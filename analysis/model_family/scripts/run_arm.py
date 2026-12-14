#!/usr/bin/env python3
"""Fit one objective arm on one real dataset and score its held-out cells.

Usage
-----
python run_arm.py --dataset nasc --arm nb2d --seed 0
python run_arm.py --dataset e14 --arm gaussian --seed 0 --native-bp

Every arm uses the same prepared object, the same 80/20 cell split, the same
31-feature extractor, the same 31 -> 32 -> 32 -> 32 softplus trunk, the same 600
optimisation steps, the same stratified gene sampling and the same
``cutoff_sampling`` cell sampling.  Only the training objective differs.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import burstkin
from burstkin.train import train
from burstkin.utils import set_global_seed

import common
import evaluate
from local_models import (GaussianLog1pMSELoss, GaussianLog1pPredictor,
                          PoissonNLLLoss, PoissonPredictor,
                          estimate_gaussian_sigma2, train_local)

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results"
LOG_DIR = ROOT / "logs"
CKPT_DIR = RESULT_DIR / "checkpoints"

ARMS = ("nb2d", "bp3r", "poisson", "gaussian", "gaussian_norm")

# Shared training budget (identical to the production denoising run and S1).
TRAIN_CONFIG = dict(
    max_steps=600,
    n_genes_step=200,
    n_cells_step=200,
    min_pcnt=0.02,
    lr=3e-3,
    l2_lambda=1e-4,
    smooth_lambda=1e-4,
)


def _stem(dataset: str, arm: str, seed: int) -> str:
    return f"{dataset}_{arm}_seed{seed}"


def _save_checkpoint(net, path: Path) -> None:
    import shutil
    tmp = Path("/tmp") / f"{path.name}.{os.getpid()}.tmp.pt"
    torch.save(net.state_dict(), tmp)
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp), str(path))


def fit_package_arm(adata, arm: str, train_cells: np.ndarray,
                    config: dict, device: str):
    model = train(
        adata, max_epochs=config["max_steps"],
        n_genes=config["n_genes_step"], n_cells=config["n_cells_step"],
        min_pcnt=config["min_pcnt"], lr=config["lr"],
        l2_lambda=config["l2_lambda"], smooth_lambda=config["smooth_lambda"],
        device=device, train_cells=train_cells,
        model_name="NB2D" if arm == "nb2d" else "BP3R")
    loss_df = model.loss_history.copy()
    net = model.model
    return net, loss_df, float(model.target_sum)


def fit_local_arm(adata, arm: str, train_cells: np.ndarray,
                  config: dict, device: str, seed: int):
    if arm == "poisson":
        predictor = PoissonPredictor(input_dim=31, hidden_dim=32)
        loss_fn = PoissonNLLLoss(l2_lambda=config["l2_lambda"],
                                 smooth_lambda=config["smooth_lambda"])
    elif arm in ("gaussian", "gaussian_norm"):
        predictor = GaussianLog1pPredictor(input_dim=31, hidden_dim=32)
        loss_fn = GaussianLog1pMSELoss(
            l2_lambda=config["l2_lambda"],
            smooth_lambda=config["smooth_lambda"],
            normalized=(arm == "gaussian_norm"))
    else:
        raise ValueError(arm)
    predictor, history = train_local(
        adata, predictor, loss_fn,
        lr=config["lr"], max_epochs=config["max_steps"],
        n_genes=config["n_genes_step"], n_cells=config["n_cells_step"],
        min_pcnt=config["min_pcnt"], device=device,
        train_cells=train_cells)
    loss_df = pd.DataFrame(history)
    target_sum = float(np.median(adata.obs["library_size"]))
    sigma2 = None
    if arm in ("gaussian", "gaussian_norm"):
        sigma2 = estimate_gaussian_sigma2(
            adata, predictor, train_cells, device=device, seed=seed,
            normalized=(arm == "gaussian_norm"))
    return predictor, loss_df, target_sum, sigma2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(common.DATASETS), required=True)
    parser.add_argument("--arm", choices=list(ARMS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=TRAIN_CONFIG["max_steps"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--native-bp", action="store_true",
                        help="also compute the Beta-Poisson native score "
                             "(slow; common NB2 score is the primary metric)")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--print-loss", action="store_true")
    args = parser.parse_args()

    config = dict(TRAIN_CONFIG)
    config["max_steps"] = int(args.steps)
    stem = _stem(args.dataset, args.arm, args.seed)
    result_path = RESULT_DIR / f"{stem}.npz"
    summary_path = RESULT_DIR / f"{stem}_summary.json"
    loss_path = RESULT_DIR / f"{stem}_loss.csv"
    ckpt_path = CKPT_DIR / f"{stem}.pt"

    if result_path.exists() and not args.force:
        print(f"[skip] {result_path} exists (use --force to refit)", flush=True)
        return

    print(f"[config] {json.dumps(config, sort_keys=True)}", flush=True)
    print(f"[config] dataset={args.dataset} arm={args.arm} "
          f"seed={args.seed} device={args.device}", flush=True)
    set_global_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    t_load = time.perf_counter()
    adata = common.load_prepared(args.dataset)
    train_cells, held = common.split_cells(adata.n_obs, args.seed)
    print(f"[data] {args.dataset} shape={adata.shape} "
          f"train={train_cells.size} held={held.size} "
          f"target_sum={float(adata.uns['burstkin_target_sum']):.1f} "
          f"load={time.perf_counter() - t_load:.1f}s", flush=True)

    t0 = time.perf_counter()
    sigma2 = None
    if args.arm in ("nb2d", "bp3r"):
        net, loss_df, target_sum = fit_package_arm(
            adata, args.arm, train_cells, config, args.device)
    else:
        net, loss_df, target_sum, sigma2 = fit_local_arm(
            adata, args.arm, train_cells, config, args.device, args.seed)
    fit_seconds = time.perf_counter() - t0
    total_col = "loss_total" if "loss_total" in loss_df else "total"
    print(f"[fit] {args.arm} {fit_seconds:.1f}s final_total="
          f"{float(loss_df[total_col].tail(10).mean()):.4f}", flush=True)

    _save_checkpoint(net, ckpt_path)
    loss_df.to_csv(loss_path, index=False)

    t0 = time.perf_counter()
    rows = evaluate.evaluate_arm(
        adata, net, args.arm, held, device=args.device,
        gaussian_sigma2=sigma2, native_bp=args.native_bp)
    eval_seconds = time.perf_counter() - t0
    summary = evaluate.summarise_genes(rows, sigma2=sigma2)
    summary.update({
        "dataset": args.dataset,
        "dataset_label": common.DATASET_INFO[args.dataset]["label"],
        "arm": args.arm,
        "seed": args.seed,
        "n_train": int(train_cells.size),
        "n_held": int(held.size),
        "n_genes": int(adata.n_vars),
        "target_sum": float(target_sum),
        "fit_seconds": float(fit_seconds),
        "eval_seconds": float(eval_seconds),
        "max_steps": int(config["max_steps"]),
        "n_genes_step": int(config["n_genes_step"]),
        "n_cells_step": int(config["n_cells_step"]),
        "min_pcnt": float(config["min_pcnt"]),
        "lr": float(config["lr"]),
        "l2_lambda": float(config["l2_lambda"]),
        "smooth_lambda": float(config["smooth_lambda"]),
        "device": args.device,
        "native_bp": bool(args.native_bp),
        "burstkin_version": burstkin.__version__,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "command": " ".join(os.sys.argv),
    })
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    payload = {k: np.asarray(v) for k, v in rows.items()}
    payload["summary_json"] = np.asarray(json.dumps(summary, sort_keys=True))
    common.npz_write(result_path, payload)
    print(f"[done] {stem}: fit={fit_seconds:.1f}s eval={eval_seconds:.1f}s "
          f"common_nb2={summary['common_nb2_logscore']:.4f} "
          f"variance_calibration_error={summary['variance_calibration_error']:.4f} -> {result_path}", flush=True)


if __name__ == "__main__":
    main()
