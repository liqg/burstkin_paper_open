"""Run the unified filter, burstkin preprocessing, NB2D training and prediction.

Datasets are processed strictly sequentially (one large job at a time) to avoid
container OOM.  Usage::

    python scripts/run_all.py --datasets all
    python scripts/run_all.py --datasets nasc
    python scripts/run_all.py --manifest-only

The script never reads cached/derived results: inputs come exclusively from
the raw paths declared in ``common.py``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (DATASETS, DATA_DIR, LOGS, PROCESSED, QC_DIR, READERS,
                    UNIVERSE, ensure_dirs, tee_stdout, write_manifest, write_qc)
from filter import unified_filter

N_NEIGHBORS = 200
N_PCA = 50
N_TOP_GENES = 2000
MAX_EPOCHS = 600
MIN_PCNT = 0.02
MODEL_NAME = "NB2D"
SEED = 0

THREADS = int(os.environ.get("BURSTKIN_NTHREADS", "16"))


def _median_library_size(adata) -> float:
    return float(np.median(adata.obs["library_size"]))


def run_dataset(name: str) -> bool:
    """Process one dataset end to end.  Returns True on success."""
    from burstkin.data import preprocess_data
    from burstkin.predict import predict
    from burstkin.train import train
    from burstkin.utils import set_global_seed

    import anndata as ad  # noqa: F401  (kept for type parity / writers)

    log_path = LOGS / f"{name}.log"
    started = time.time()
    qc = {"dataset": name, "status": "failed", "error": ""}
    try:
        with tee_stdout(log_path):
            set_global_seed(SEED)
            print(f"=== {name}: reading raw data ===", flush=True)
            raw = READERS[name]()
            print(f"raw counts: {raw.counts.shape[0]} cells x "
                  f"{raw.counts.shape[1]} genes ({raw.species})", flush=True)
            for note in raw.notes:
                print(f"  note: {note}", flush=True)

            print(f"=== {name}: unified filter ===", flush=True)
            adata, qc = unified_filter(raw)
            print(f"filtered: {adata.n_obs} cells x {adata.n_vars} genes",
                  flush=True)
            print(f"  mt filter applied: {qc['mt_filter_applied']} "
                  f"(threshold={qc['mt_threshold']})", flush=True)

            print(f"=== {name}: burstkin preprocess_data ===", flush=True)
            t0 = time.time()
            adata = preprocess_data(
                adata,
                n_neighbors=N_NEIGHBORS,
                n_pca=N_PCA,
                n_top_genes=N_TOP_GENES,
            )
            print(f"preprocess done in {time.time() - t0:.1f}s", flush=True)
            n_hvg = int(adata.var["highly_variable"].sum())
            print(f"HVG: {n_hvg} | Leiden clusters: "
                  f"{adata.obs['leiden'].nunique()}", flush=True)

            print(f"=== {name}: train {MODEL_NAME} "
                  f"({MAX_EPOCHS} epochs, min_pcnt={MIN_PCNT}) ===", flush=True)
            t0 = time.time()
            model = train(
                adata,
                model_name=MODEL_NAME,
                min_pcnt=MIN_PCNT,
                max_epochs=MAX_EPOCHS,
            )
            print(f"training done in {time.time() - t0:.1f}s", flush=True)

            target_sum = float(adata.uns["burstkin_target_sum"])
            median_lib = _median_library_size(adata)
            if not np.isclose(target_sum, median_lib, rtol=1e-6, atol=1e-6):
                raise RuntimeError(
                    f"burstkin_target_sum={target_sum} != "
                    f"median(library_size)={median_lib}")
            print(f"burstkin_target_sum == median(library_size) == "
                  f"{target_sum:.6f}", flush=True)

            print(f"=== {name}: predict all filtered genes ===", flush=True)
            t0 = time.time()
            fast_dirs_before = set(
                glob.glob(os.path.join(tempfile.gettempdir(), "burstkin_fast_*")))
            predict(adata, model, all_genes=None, fast_threads=THREADS)
            # The fast path returns memmaps; copy them into plain arrays so the
            # h5ad writer (and downstream users) get ordinary ndarrays.
            for layer in ("r", "b"):
                arr = adata.layers[layer]
                if isinstance(arr, np.memmap) or not arr.flags.c_contiguous:
                    adata.layers[layer] = np.array(arr, copy=True, order="C")
            for tmp_dir in set(
                    glob.glob(os.path.join(tempfile.gettempdir(),
                                           "burstkin_fast_*"))) - fast_dirs_before:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            print(f"prediction done in {time.time() - t0:.1f}s", flush=True)

            r = np.asarray(adata.layers["r"])
            b = np.asarray(adata.layers["b"])
            if r.shape != (adata.n_obs, adata.n_vars):
                raise RuntimeError(f"unexpected r shape {r.shape}")
            if b.shape != r.shape:
                raise RuntimeError(f"unexpected b shape {b.shape}")
            n_na_r = int(np.isnan(r).sum() + np.isinf(r).sum())
            n_na_b = int(np.isnan(b).sum() + np.isinf(b).sum())
            if n_na_r or n_na_b:
                raise RuntimeError(f"non-finite predictions: r={n_na_r}, b={n_na_b}")

            adata.obs["cluster"] = adata.obs["leiden"].astype("category")

            # Persist only the required payload: counts + r + b + graphs.
            for layer in ["scale_counts", "dense_expr", "neighbor_means"]:
                if layer in adata.layers:
                    del adata.layers[layer]
            adata.layers["counts"] = adata.layers["counts"].astype(np.float32)

            n_training_genes = int(
                (adata.var["expr_cell_pcnt"] > MIN_PCNT).sum())
            adata.uns["nb2d_training"] = json.dumps({
                "model_name": MODEL_NAME,
                "feature_set": "default",
                "max_epochs": MAX_EPOCHS,
                "min_pcnt": MIN_PCNT,
                "n_genes_variable": n_hvg,
                "n_training_genes": n_training_genes,
                "n_predicted_genes": int(adata.n_vars),
                "target_sum": target_sum,
                "seed": SEED,
            })

            qc.update({
                "status": "ok",
                "error": "",
                "n_hvg": n_hvg,
                "n_training_genes": n_training_genes,
                "n_predicted_genes": int(adata.n_vars),
                "n_na_r": n_na_r,
                "n_na_b": n_na_b,
                "n_leiden_clusters": int(adata.obs["leiden"].nunique()),
                "burstkin_target_sum": target_sum,
                "median_library_size_final": median_lib,
            })

            PROCESSED.mkdir(parents=True, exist_ok=True)
            out_path = PROCESSED / f"{name}.h5ad"
            print(f"=== {name}: writing {out_path} ===", flush=True)
            t0 = time.time()
            adata.write_h5ad(out_path, compression="gzip")
            print(f"write done in {time.time() - t0:.1f}s, "
                  f"size={out_path.stat().st_size / 1e9:.2f} GB", flush=True)

            hvg_symbols = adata.var_names[
                adata.var["highly_variable"].astype(bool)].to_numpy(dtype=str)
            pd.DataFrame({"symbol": hvg_symbols}).to_csv(
                UNIVERSE / f"{name}_hvg2000.csv", index=False)

            write_qc(qc)
            print(f"=== {name}: finished in {time.time() - started:.1f}s ===",
                  flush=True)
        return True

    except Exception as exc:  # noqa: BLE001 - record and continue with others
        qc = dict(qc)
        qc["status"] = "failed"
        qc["error"] = f"{type(exc).__name__}: {exc}"
        try:
            write_qc(qc)
            with open(LOGS / f"{name}.log", "a") as handle:
                handle.write("\n" + traceback.format_exc() + "\n")
        except Exception:  # noqa: BLE001
            pass
        print(f"!!! {name} FAILED: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        return False


def parse_datasets(value: str):
    if value.strip().lower() == "all":
        return list(DATASETS)
    names = [x.strip() for x in value.split(",") if x.strip()]
    unknown = [x for x in names if x not in DATASETS]
    if unknown:
        raise SystemExit(f"unknown datasets: {unknown}; choose from {DATASETS}")
    return names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="all",
                        help="'all' or comma-separated subset of "
                             f"{DATASETS}")
    parser.add_argument("--manifest-only", action="store_true",
                        help="only (re)build data/MANIFEST.csv")
    parser.add_argument("--skip-manifest", action="store_true",
                        help="do not build the manifest if it is missing")
    args = parser.parse_args()

    ensure_dirs()
    manifest_path = DATA_DIR / "MANIFEST.csv"
    if args.manifest_only:
        frame = write_manifest(manifest_path)
        print(frame.to_string(index=False))
        return 0
    if not args.skip_manifest and not manifest_path.exists():
        print("=== building data/MANIFEST.csv ===", flush=True)
        write_manifest(manifest_path)

    names = parse_datasets(args.datasets)
    print(f"Datasets to process sequentially: {names}", flush=True)
    results = {}
    for name in names:
        print(f"\n{'=' * 70}\nStarting dataset: {name}\n{'=' * 70}",
              flush=True)
        results[name] = run_dataset(name)

    print("\n" + "=" * 70)
    for name, ok in results.items():
        print(f"{name:12s} {'OK' if ok else 'FAILED'}")
    print("=" * 70)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
