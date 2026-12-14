#!/usr/bin/env python3
"""Time a few BP3R / NB2D steps on the real NASC cache.

Used to decide whether the BP3R arm is feasible at the shared 600-step
budget.  Writes nothing except a log line; safe to rerun.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

import burstkin
from burstkin.train import train
from burstkin.utils import set_global_seed

import common


def timed_fit(adata, arm, steps, train_cells, device):
    set_global_seed(0)
    t0 = time.perf_counter()
    model = train(
        adata, max_epochs=steps, n_genes=200, n_cells=200,
        min_pcnt=0.02, lr=3e-3, device=device,
        train_cells=train_cells, model_name=arm)
    seconds = time.perf_counter() - t0
    final = float(model.loss_history["loss_total"].tail(10).mean())
    print(f"[bench] {arm}: {steps} steps in {seconds:.1f}s "
          f"({seconds / steps:.3f}s/step), final total={final:.4f}",
          flush=True)
    return seconds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="nasc")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    adata = common.load_prepared(args.dataset)
    train_cells, held = common.split_cells(adata.n_obs, 0)
    print(f"[bench] {args.dataset} shape={adata.shape} "
          f"train={len(train_cells)} held={len(held)} "
          f"cuda={torch.cuda.is_available()} "
          f"burstkin={burstkin.__version__}", flush=True)

    # Warm up the extractor / CUDA context with NB2D first.
    timed_fit(adata, "NB2D", args.steps, train_cells, args.device)
    timed_fit(adata, "BP3R", args.steps, train_cells, args.device)


if __name__ == "__main__":
    main()
