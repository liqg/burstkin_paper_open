#!/usr/bin/env python3
"""Retrain NB2D on the strict-null counts and store its r/b layers.

The null AnnData is preprocessed with :func:`preprocess_null.preprocess_with_real_lib`
so that the depth covariate stays the real library size and the target sum is
T = median(real lib).  Training uses the same settings as the real processed
objects: NB2D, 31-feature extractor, min_pcnt=0.02, max_epochs=600, seed 111.

Outputs (results/matrices/null/<ds>/)
  r.npy, b.npy              predicted NB2D parameters (all filtered genes)
  loss_history.csv          per-step training loss
  null_train.json           gene counts, convergence, failures, timings
  model.pt                  trained checkpoint
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("NUMBA_NUM_THREADS", "32")
os.environ.setdefault("BURSTKIN_NTHREADS", "16")

import numpy as np
import pandas as pd

import fig3_core as C
from preprocess_null import preprocess_with_real_lib


def train(ds: str, force: bool = False):
    log = C.make_logger(f"train_null_{ds}")
    outdir = C.MATRICES / "null" / ds
    rpath, bpath = outdir / "r.npy", outdir / "b.npy"
    metapath = outdir / "null_train.json"
    if rpath.exists() and bpath.exists() and metapath.exists() and not force:
        log(f"[{ds}] null NB2D already trained -> {outdir}")
        return

    import burstkin as bk
    from anndata import read_h5ad

    t_all = time.time()
    a = read_h5ad(outdir / "null_counts.h5ad")
    lib = np.asarray(a.obs["library_size"], dtype=np.float64)
    target = float(np.median(lib))
    log(f"[{ds}] null preprocess: {a.n_obs} cells x {a.n_vars} genes, T={target:.2f}")

    t0 = time.time()
    an = preprocess_with_real_lib(a, lib)
    time_pre = time.time() - t0
    log(f"[{ds}] preprocess done in {time_pre:.0f}s")

    # --- validate the depth covariate and target sum before training --------
    assert np.allclose(np.asarray(an.obs["library_size"], dtype=float), lib)
    assert np.isclose(float(np.median(an.obs["library_size"])), target)
    assert np.isclose(float(an.uns["burstkin_target_sum"]), target)
    n_train_genes = int((an.var["expr_cell_pcnt"] > 0.02).sum())
    log(f"[{ds}] validation ok: target_sum={target:.2f}, "
        f"train genes (expr_cell_pcnt>0.02) = {n_train_genes}/{an.n_vars}")

    meta = dict(dataset=ds, n_cells=int(an.n_obs), n_genes=int(an.n_vars),
                target_sum=target, seed=C.SEED, min_pcnt=0.02,
                max_epochs=600, model_name="NB2D", feature_extractor="v3",
                n_train_genes=n_train_genes,
                time_preprocess_s=float(time_pre), status="running")
    try:
        bk.set_global_seed(C.SEED)
        t0 = time.time()
        model = bk.train(
            an, model_name="NB2D", min_pcnt=0.02, max_epochs=600,
            target_sum=target,
        )
        time_train = time.time() - t0
        log(f"[{ds}] NB2D trained in {time_train:.0f}s "
            f"({len(model.loss_history)} steps)")
        model.save(outdir / "model.pt")

        t0 = time.time()
        an = bk.predict(an, model, all_genes=np.arange(an.n_vars),
                        n_jobs=16, fast_threads=32, use_fast=True)
        time_pred = time.time() - t0
        log(f"[{ds}] prediction done in {time_pred:.0f}s")
    except Exception as exc:  # noqa: BLE001 - record and re-raise
        meta.update(status="failed", error=repr(exc),
                    seconds=float(time.time() - t_all))
        C.save_json(meta, metapath)
        raise

    r = np.array(an.layers["r"], dtype=np.float32)
    b = np.array(an.layers["b"], dtype=np.float32)
    C.atomic_save_npy(rpath, r)
    C.atomic_save_npy(bpath, b)

    hist = model.loss_history
    hist.to_csv(outdir / "loss_history.csv", index=False)
    loss_total = pd.to_numeric(hist["loss_total"], errors="coerce")
    finite = np.isfinite(r) & np.isfinite(b)
    bad_genes = int((~finite.all(axis=0)).sum())
    meta.update(
        status="ok",
        n_steps=int(len(hist)),
        loss_first=float(loss_total.iloc[0]),
        loss_last=float(loss_total.iloc[-1]),
        loss_last10_mean=float(loss_total.tail(10).mean()),
        loss_min=float(loss_total.min()),
        n_bad_genes=bad_genes,
        nonfinite_fraction=float(1.0 - finite.mean()),
        r_min=float(np.nanmin(r)), r_max=float(np.nanmax(r)),
        b_min=float(np.nanmin(b)), b_max=float(np.nanmax(b)),
        time_train_s=float(time_train), time_predict_s=float(time_pred),
        seconds=float(time.time() - t_all),
    )
    C.save_json(meta, metapath)
    log(f"[{ds}] null NB2D done: loss {meta['loss_first']:.3f} -> "
        f"{meta['loss_last']:.3f} (last10 {meta['loss_last10_mean']:.3f}), "
        f"bad genes {bad_genes}, total {meta['seconds']:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=C.DATASETS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    C.ensure_dirs()
    train(args.dataset, force=args.force)


if __name__ == "__main__":
    main()
