#!/usr/bin/env python3
"""Shared data utilities for the S6 real-data objective ablation.

The processed denoising objects store the raw counts, the fitted ``r`` / ``b``
layers and the PCA/kNN graph, but the large training layers
(``dense_expr``, ``neighbor_means``) were dropped before saving.  This module
rebuilds them exactly as ``burstkin.data.preprocess_data`` does and caches the
result in the container ``/tmp`` (never on NFS) so every arm starts from the
same object.

Key reconstruction details (verified in ``00_verify_data.py``):
- saved ``X`` is ``log1p(counts / library_size * median(library_size))``;
- ``dense_expr`` is that saved ``X``;
- production ``compute_neighbor_means`` runs on the log-normalised ``X`` and
  computes ``log1p(mean_j(counts_j / lib_j * target_sum))`` over the first 30
  exact neighbours, i.e. depth-normalised counts, not raw counts.

All code is English only.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Tuple

import anndata as ad
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = (ROOT.parents[1] / "denoising_preprocess" /
                 "results" / "processed")
CACHE_DIR = Path(os.environ.get("S6_CACHE_DIR", "/tmp/s6_model_family"))
DATA_VERIFICATION = ROOT / "results" / "data_verification.json"

DATASETS = ("nasc", "e14")

DATASET_INFO = {
    "nasc": {
        "label": "NASC-seq2",
        "species": "mouse",
        "n_cells": 8789,
        "n_genes": 14642,
        "target_sum": 86572.0,
    },
    "e14": {
        "label": "E14 mESC",
        "species": "mouse",
        "n_cells": 1526,
        "n_genes": 12062,
        "target_sum": 18840.5,
    },
}


def _cache_path(name: str) -> Path:
    return CACHE_DIR / f"{name}_prepared.h5ad"


def _cache_meta_path(name: str) -> Path:
    return CACHE_DIR / f"{name}_prepared.json"


def _rebuild_neighbor_means(adata: ad.AnnData) -> None:
    """Run the production neighbour-mean code on the saved log-normalised X."""
    from burstkin.data import compute_neighbor_means
    indices = np.asarray(adata.uns["neighbor_indices"])
    n_nm = int(adata.uns.get("neighbor_means_neighbors", 30))
    compute_neighbor_means(adata, indices, n_neighbor=n_nm)


def prepare_dataset(name: str) -> ad.AnnData:
    """Load a processed object and rebuild the training layers in memory."""
    path = PROCESSED_DIR / f"{name}.h5ad"
    adata = ad.read_h5ad(path)
    print(f"[prepare] loaded {path} shape={adata.shape}", flush=True)

    counts = adata.layers["counts"]
    if not sp.issparse(counts):
        counts = sp.csr_matrix(counts)
    # The training loop slices one gene column at a time; on a 14k-gene CSR
    # matrix that costs ~50 ms per gene.  CSC makes the column slice cheap and
    # is numerically identical (same integer counts).
    counts = counts.tocsc()
    lib = np.asarray(adata.obs["library_size"], dtype=np.float64)
    target = float(adata.uns["burstkin_target_sum"])
    if not np.isclose(target, float(np.median(lib)), rtol=1e-9, atol=1e-9):
        raise ValueError(
            f"{name}: burstkin_target_sum={target} is not median(library_size)="
            f"{float(np.median(lib))}")

    # Drop the large fitted kinetic layers; they are not used by training.
    for layer in ("r", "b"):
        if layer in adata.layers:
            del adata.layers[layer]

    X = adata.X
    X_dense = np.asarray(X.toarray() if sp.issparse(X) else X, dtype=np.float32)
    adata.X = X_dense
    adata.layers["counts"] = counts.astype(np.float64)

    _rebuild_neighbor_means(adata)
    adata.layers["dense_expr"] = X_dense
    # X is redundant with dense_expr; release the reference to save memory.
    adata.X = None
    adata.layers["neighbor_means"] = np.asarray(
        adata.layers["neighbor_means"], dtype=np.float32)

    adata.uns["s6_preparation"] = json.dumps({
        "source": str(path),
        "target_sum": target,
        "dense_expr": "saved X (log1p normalized counts)",
        "neighbor_means": "production compute_neighbor_means, 30 NN",
        "n_features_neighbors": int(np.asarray(
            adata.uns["neighbor_indices"]).shape[1]),
    })
    print(f"[prepare] rebuilt dense_expr and neighbor_means for {name}: "
          f"dense_expr={adata.layers['dense_expr'].shape} "
          f"neighbor_means={adata.layers['neighbor_means'].shape}",
          flush=True)
    return adata


def make_cache(name: str, force: bool = False) -> Path:
    """Prepare one dataset and write the /tmp cache (system temp only)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(name)
    meta_path = _cache_meta_path(name)
    if path.exists() and meta_path.exists() and not force:
        print(f"[cache] reuse {path}", flush=True)
        return path
    adata = prepare_dataset(name)
    tmp_path = Path("/tmp") / f"{path.name}.{os.getpid()}.tmp.h5ad"
    adata.write_h5ad(tmp_path, compression=None)
    os.replace(tmp_path, path)
    meta = {
        "dataset": name,
        "shape": [int(adata.n_obs), int(adata.n_vars)],
        "target_sum": float(adata.uns["burstkin_target_sum"]),
        "layers": sorted(adata.layers.keys()),
        "data_verification": str(DATA_VERIFICATION),
    }
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[cache] wrote {path} ({path.stat().st_size / 1e9:.2f} GB)",
          flush=True)
    del adata
    return path


def load_prepared(name: str, force_prepare: bool = False) -> ad.AnnData:
    """Load the cached prepared object, creating the cache if needed."""
    path = make_cache(name, force=force_prepare)
    adata = ad.read_h5ad(path)
    if "dense_expr" not in adata.layers or "neighbor_means" not in adata.layers:
        raise RuntimeError(f"{path} lacks dense_expr / neighbor_means")
    return adata


def split_cells(n_cells: int, seed: int,
                heldout_fraction: float = 0.2) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic 80/20 cell split used by every arm of one seed.

    Uses the same rule as the S1 simulation (``seed + 10007``) so the two
    model-family analyses use an identical split convention.
    """
    rng = np.random.default_rng(seed + 10007)
    n_held = int(round(heldout_fraction * n_cells))
    held = np.sort(rng.choice(n_cells, size=n_held, replace=False))
    train = np.setdiff1d(np.arange(n_cells), held)
    return train.astype(np.int64), held.astype(np.int64)


def depth_scale(adata: ad.AnnData, cells: np.ndarray) -> np.ndarray:
    """``library_size / target_sum`` for the selected cells."""
    target = float(adata.uns["burstkin_target_sum"])
    lib = np.asarray(adata.obs["library_size"], dtype=np.float64)[cells]
    return lib / target


def counts_dense(adata: ad.AnnData, cells: np.ndarray,
                 gene: int) -> np.ndarray:
    """Held-out counts for one gene as float64."""
    return np.asarray(adata.layers["counts"][cells, gene].toarray()).ravel()


def npz_write(path: Path, payload: Dict[str, np.ndarray]) -> None:
    """Write an npz through /tmp and move it to the NFS destination."""
    import shutil
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path("/tmp") / f"{path.name}.{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, **payload)
    shutil.move(str(tmp), str(path))
