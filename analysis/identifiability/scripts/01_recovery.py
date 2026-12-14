#!/usr/bin/env python3
"""Fit NB2D to three synthetic scenarios and write recovery tables.

The fit uses the public BurstKin path: preprocess_data -> train -> predict.
Twenty per cent of cells are held out from training and used for evaluation.
The null distribution is a within-gene permutation of the true parameter
values; no additional model is fitted for the null.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

import burstkin
from burstkin.data import preprocess_data
from burstkin.predict import predict
from burstkin.train import train
from burstkin.utils import set_global_seed

from simulate import burst, effective_from_nb2d, mean_only, smooth_nb2d

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "analysis/identifiability"
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)

N_CELLS = 1000
N_GENES = 200
N_PERM = 20
MAX_EPOCHS = 600
SEED = 0


def within_gene(pred: np.ndarray, true: np.ndarray, cells: np.ndarray,
                genes: np.ndarray):
    """Median within-gene Pearson and Spearman correlation."""
    pear, spear = [], []
    for j in genes:
        x = true[cells, j]
        y = pred[cells, j]
        if np.std(x) < 1e-9 or np.std(y) < 1e-9:
            continue
        pear.append(pearsonr(y, x)[0])
        spear.append(spearmanr(y, x)[0])
    return (float(np.nanmedian(pear)) if pear else np.nan,
            float(np.nanmedian(spear)) if spear else np.nan,
            len(pear))


def null_within_gene(pred: np.ndarray, true: np.ndarray, cells: np.ndarray,
                     genes: np.ndarray, rng: np.random.Generator):
    """Null medians from within-gene permutations of the true values."""
    out = []
    for _ in range(N_PERM):
        vals = []
        for j in genes:
            x = true[cells, j]
            y = pred[cells, j]
            if np.std(x) < 1e-9 or np.std(y) < 1e-9:
                continue
            vals.append(pearsonr(y, rng.permutation(x))[0])
        out.append(float(np.nanmedian(vals)) if vals else np.nan)
    return np.asarray(out)


def fit_scenario(name: str, data, true: dict, seed: int = SEED):
    set_global_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    rng = np.random.default_rng(seed)
    n_cells = data.n_obs
    held = rng.choice(n_cells, size=int(round(0.2 * n_cells)), replace=False)
    train_cells = np.setdiff1d(np.arange(n_cells), held)

    print(f"[{name}] preprocess {data.shape}", flush=True)
    t0 = time.perf_counter()
    preprocess_data(data, n_neighbors=200, n_pca=50,
                    n_top_genes=N_GENES, velocity_n_neighbors=30)
    preprocess_s = time.perf_counter() - t0
    print(f"[{name}] preprocess done {preprocess_s:.1f}s", flush=True)
    t0 = time.perf_counter()
    model = train(data, max_epochs=MAX_EPOCHS, n_genes=200, n_cells=200,
                  min_pcnt=0.02, device="cuda", train_cells=train_cells)
    train_s = time.perf_counter() - t0
    print(f"[{name}] train done {train_s:.1f}s", flush=True)
    t0 = time.perf_counter()
    predict(data, model, fast_threads=16)
    predict_s = time.perf_counter() - t0

    pred = effective_from_nb2d(data.layers["r"], data.layers["b"])
    genes = np.arange(N_GENES)
    rows = []
    scatter = []
    for target in ("log_mu", "log_r", "log_b", "log_F", "log_B"):
        if true.get(target) is None:
            continue
        pear, spear, n_gene = within_gene(pred[target], true[target],
                                          held, genes)
        null = null_within_gene(pred[target], true[target], held, genes,
                                np.random.default_rng(seed + 17))
        null = null[np.isfinite(null)]
        p_value = ((1.0 + np.sum(null >= pear)) / (1.0 + len(null))
                   if len(null) else np.nan)
        rows.append(dict(
            scenario=name, target=target, n_genes=n_gene,
            pearson=pear, spearman=spear,
            pearson_null_mean=float(np.nanmean(null)) if len(null) else np.nan,
            pearson_null_q95=float(np.nanquantile(null, 0.95))
            if len(null) else np.nan,
            empirical_p=p_value,
        ))
        # Compact scatter sample: the 20 genes with the largest true spread.
        var = np.nanvar(true[target][held], axis=0)
        pick = np.argsort(var)[-20:]
        for j in pick:
            take = rng.choice(held, size=min(200, len(held)), replace=False)
            for cell in take:
                scatter.append(dict(
                    scenario=name, target=target, gene=int(j),
                    true=float(true[target][cell, j]),
                    pred=float(pred[target][cell, j]),
                ))

    fit = dict(scenario=name, n_cells=n_cells, n_genes=N_GENES,
               n_train_cells=int(len(train_cells)),
               n_heldout_cells=int(len(held)), seed=seed,
               max_epochs=MAX_EPOCHS,
               preprocess_seconds=preprocess_s, train_seconds=train_s,
               predict_seconds=predict_s,
               r_min=float(np.nanmin(data.layers["r"])),
               r_max=float(np.nanmax(data.layers["r"])),
               b_min=float(np.nanmin(data.layers["b"])),
               b_max=float(np.nanmax(data.layers["b"])))
    return pd.DataFrame(rows), pd.DataFrame(scatter), fit


def main() -> None:
    scenarios = [
        ("smooth_nb2d", smooth_nb2d),
        ("mean_only", mean_only),
        ("burst", burst),
    ]
    rec, fits, scatters = [], [], []
    for name, generator in scenarios:
        data, true = generator(seed=SEED, n_cells=N_CELLS, n_genes=N_GENES)
        r, s, fit = fit_scenario(name, data, true)
        rec.append(r)
        fits.append(pd.DataFrame([fit]))
        scatters.append(s)
        print(r.to_string(index=False))
        print(fit)
    pd.concat(rec, ignore_index=True).to_csv(
        TAB / "recovery.csv", index=False)
    pd.concat(fits, ignore_index=True).to_csv(
        TAB / "fit_summary.csv", index=False)
    pd.concat(scatters, ignore_index=True).to_csv(
        TAB / "scatter.csv", index=False)
    (TAB / "recovery_config.json").write_text(
        json.dumps(dict(n_cells=N_CELLS, n_genes=N_GENES,
                        max_epochs=MAX_EPOCHS, seed=SEED,
                        n_perm=N_PERM), indent=2) + "\n",
        encoding="utf-8")
    print("wrote", TAB.relative_to(ROOT))


if __name__ == "__main__":
    main()
