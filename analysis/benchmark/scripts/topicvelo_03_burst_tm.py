#!/usr/bin/env python3
"""TopicVelo step 3: per-topic burst inference and integrated transition matrix.

Implements the official TopicVelo ``Combined_Topics_Transitions`` flow
(topicvelo/transition_matrix.py) with the official helper functions imported
from the TopicVelo repository:

  * topic cells        : L[:, k] >= 35th percentile
  * steady-state cells : L[:, k] >= 95th percentile
  * per-topic subset   : topic cells x topic genes, ``scv.pp.neighbors``
  * burst inference    : ``Burst_Inference`` on the steady-state subset
                         (burn-in 50,000; 500,000 reactions; maxfev 50)
  * topic velocity     : ``Mu - gamma_k * Ms`` (official ``velocity_graph``)
  * topic transition   : scVelo velocity graph -> ``get_transition_matrix``
  * integration        : per-cell topic weights (row-normalised L restricted
                         to the topic cell sets), zero rows fall back to a
                         uniform distribution over the scVelo 30-NN graph.

Deviations from the literal tutorial call (all recorded in REPORT.md):
  * infer_xkey/ukey = raw_spliced/raw_unspliced.  The tutorial default is
    ``spliced``/``unspliced``; our scVelo-0.3.4 pipeline keeps those layers
    size-normalised (not integer), so raw counts are the correct input to
    the burst model.  This matches the established TopicVelo protocol used
    in the project benchmark.
  * the official TM cleanup ``np.squeeze(np.asarray(csr))`` returns a 0-d
    object array with scipy 1.17 / numpy 2.4; we convert with ``.toarray()``
    and guard the row normalisation (zero rows are filled by the same
    official nearest-neighbour fallback).  Arithmetic is unchanged.
  * the per-cell accumulation loop is vectorised (same sums).
  * topics with fewer than 2 genes are skipped (scVelo neighbours need a PCA).

Outputs (``external/topicvelo/cache/<ds>/``):
    <ds>_T{k}_raw_spliced_Ms.npz   gamma / KL per topic gene
    <ds>_TransitionMatrix.npz      combined transition matrix
    <ds>_topicvelo_tm_meta.json    K, per-topic cell/gene counts, runtimes

Usage:
    python3 scripts/topicvelo_03_burst_tm.py --dataset DS [--recompute]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("NUMBA_NUM_THREADS", "16")

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / "external/topicvelo/cache"
LOG = ROOT / "logs"
REPO = ROOT / "external/topicvelo/repo"
STUBS = ROOT / "external/topicvelo/stubs"
sys.path.insert(0, str(STUBS))
sys.path.insert(0, str(REPO))

from topicvelo.inference_tools import Burst_Inference  # noqa: E402
from topicvelo.transition_matrix import (  # noqa: E402
    get_cells_indices, velocity_graph)

DATASETS = ["pancreas", "dentategyrus", "erythroid", "gastrulation",
            "bonemarrow", "gastr_sub300", "arabidopsis_root"]
K = 8
TOPIC_PERCENTILE = 35
STEADY_STATE_PERCENTILE = 95


class Tee:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a", buffering=1)
        self.stdout = sys.stdout
        self.stderr = sys.stderr

    def __enter__(self):
        sys.stdout = self
        sys.stderr = self
        return self

    def __exit__(self, *exc):
        sys.stdout = self.stdout
        sys.stderr = self.stderr
        self.fh.close()

    def write(self, s):
        self.stdout.write(s)
        self.stdout.flush()
        self.fh.write(s)

    def flush(self):
        self.stdout.flush()
        self.fh.flush()

    def close(self):
        try:
            self.fh.close()
        except Exception:
            pass


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def patch_stochastic_numpy2():
    """scVelo 0.3.4 + numpy 2: the no-offset stochastic fit assigns a (1,)-
    array to a float, which numpy >= 2 rejects.  Same runtime patch accepted
    for the scVelo method (numerically equivalent; site-packages untouched).
    """
    import importlib
    import inspect
    import scvelo.tools.optimization as so
    sv = importlib.import_module("scvelo.tools.velocity")
    src = inspect.getsource(so.leastsq_generalized)
    bad = ("gamma[i] = np.linalg.pinv(A.T.dot(A)).dot(A.T.dot(y[:, i]))")
    good = ("gamma[i] = float(np.asarray("
            "np.linalg.pinv(A.T.dot(A)).dot(A.T.dot(y[:, i]))"
            ").ravel()[0])")
    if bad not in src:
        log("stochastic numpy-2 patch: target line not found; "
            "using package default")
        return False
    src = src.replace(bad, good)
    ns = dict(so.__dict__)
    exec(compile(src, "<scvelo_leastsq_patched>", "exec"), ns)
    so.leastsq_generalized = ns["leastsq_generalized"]
    sv.leastsq_generalized = ns["leastsq_generalized"]
    return True


def combined_transitions(n, topics, ttc_indices, TMs, L, connectivities):
    """Faithful (vectorised) copy of the official integration step."""
    K2 = len(topics)
    W = np.zeros((n, K2), dtype=np.float64)
    for x, k in enumerate(topics):
        idx = np.asarray(ttc_indices[x], dtype=np.int64)
        W[idx, x] = L[idx, k]
    rs = W.sum(1)
    nz = rs > 0
    W[nz] /= rs[nz, None]

    rows, cols, vals = [], [], []
    for x, k in enumerate(topics):
        idx = np.asarray(ttc_indices[x], dtype=np.int64)
        TM = sp.csr_matrix(TMs[x])
        coo = TM.tocoo()
        w = W[idx, x][coo.row]
        keep = w > 0
        if not keep.any():
            continue
        rows.append(idx[coo.row[keep]])
        cols.append(idx[coo.col[keep]])
        vals.append(coo.data[keep] * w[keep])
    if rows:
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        vals = np.concatenate(vals)
    else:
        rows = np.array([], dtype=np.int64)
        cols = np.array([], dtype=np.int64)
        vals = np.array([], dtype=np.float64)
    M = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)

    # official row normalisation (guarded for empty rows)
    rowsum = np.asarray(M.sum(1)).ravel()
    ok = rowsum > 0
    D = sp.diags(np.where(ok, 1.0 / np.where(ok, rowsum, 1.0), 0.0))
    M = sp.csr_matrix(D @ M)
    M = sp.csr_matrix(np.round(M.toarray(), 6))
    rowsum = np.asarray(M.sum(1)).ravel()
    ok = rowsum > 0
    M = sp.csr_matrix(sp.diags(
        np.where(ok, 1.0 / np.where(ok, rowsum, 1.0), 0.0)) @ M)
    M = M.tocsr()

    # official fallback: cells with no outgoing mass get a uniform
    # distribution over their scVelo 30-NN connectivities neighbours
    C = sp.csr_matrix(connectivities).tocsr()
    zero_rows = np.flatnonzero(np.asarray(M.sum(1)).ravel() == 0)
    if zero_rows.size:
        M = M.tolil()
        for i in zero_rows:
            neigh = C[i].nonzero()[1]
            if neigh.size:
                M[i, neigh] = 1.0 / neigh.size
        M = M.tocsr()
    return M, W, int(zero_rows.size)


def run_dataset(ds, recompute=False):
    import anndata as ad
    import scanpy as sc
    import scipy.sparse as sp
    import scvelo as scv

    d = CACHE / ds
    out_tm = d / f"{ds}_TransitionMatrix.npz"
    out_meta = d / f"{ds}_topicvelo_tm_meta.json"
    if out_tm.exists() and out_meta.exists() and not recompute:
        log(f"[{ds}] burst/TM cached -- skip (--recompute to rerun)")
        return None

    t_all = time.time()
    ok = patch_stochastic_numpy2()
    log(f"[{ds}] scVelo numpy-2 stochastic patch applied: {ok}")
    a = ad.read_h5ad(d / f"{ds}_prepped.h5ad")
    tg = np.load(d / f"{ds}_topic_genes.npz", allow_pickle=True)
    L = np.asarray(tg["L"], dtype=np.float64)
    top_genes = [sorted(str(g) for g in t) for t in tg["top_genes"]]
    if L.shape != (a.n_obs, K):
        raise ValueError(f"{ds}: L shape {L.shape} vs {a.shape}")
    if "X_pca" not in a.obsm:
        raise ValueError(f"{ds}: prepped object has no X_pca")

    var_names = list(map(str, a.var_names))
    var_pos = {g: i for i, g in enumerate(var_names)}
    topics, ttc_idx_all, ttg_clean, skipped = [], [], [], []
    for k, genes in enumerate(top_genes):
        keep = [g for g in genes if g in var_pos]
        if len(keep) < 2:
            skipped.append(k)
            continue
        topics.append(k)
        ttg_clean.append(keep)
        if len(keep) != len(genes):
            log(f"[{ds}] T{k}: {len(genes) - len(keep)} topic genes absent "
                f"from the HVG-2000 universe")
    if not topics:
        raise RuntimeError(f"{ds}: no usable topic gene sets")
    log(f"[{ds}] K={K}; topics used {topics}; skipped {skipped}; "
        f"genes/topic {[len(g) for g in ttg_clean]}")

    for k in range(K):
        a.obs[f"fastTopics_{k}"] = L[:, k]
    a.obs["fastTopics_cluster"] = L.argmax(1).astype(int)
    a.uns["top_genes"] = top_genes

    ttc_indices, other_cells = get_cells_indices(
        a, topics, topic_weights_th_percentile=TOPIC_PERCENTILE,
        topic_type="fastTopics")
    ttc_ss_indices, _ = get_cells_indices(
        a, topics, topic_weights_th_percentile=STEADY_STATE_PERCENTILE,
        topic_type="fastTopics")
    log(f"[{ds}] topic cells {[len(i) for i in ttc_indices]}; "
        f"steady-state {[len(i) for i in ttc_ss_indices]}; "
        f"cells outside all topics {len(other_cells)}")

    # official global stochastic velocity (called by the official function
    # before the topic loop; not used for the burst transition matrices)
    scv.tl.velocity(a, vkey="velocity")

    prefix = str(d) + f"/{ds}_"
    TMs, conf, rows_meta = [], [], []
    for x, k in enumerate(topics):
        t0 = time.time()
        genes = ttg_clean[x]
        gi = [var_pos[g] for g in genes]
        sub = a[ttc_indices[x], gi].copy()
        sub_ss = a[ttc_ss_indices[x], gi].copy()
        scv.pp.neighbors(sub, n_neighbors=30)
        scv.tl.velocity(sub, vkey="velocity", show_progress_bar=False)
        save_path = prefix + f"T{k}_raw_spliced_Ms.npz"
        if not Path(save_path).exists() or recompute:
            log(f"[{ds}] T{k}: Burst_Inference on {sub_ss.n_obs} cells x "
                f"{len(genes)} genes ...")
            Burst_Inference(sub_ss, savestring=save_path, report_freq=50,
                            xkey="raw_spliced", ukey="raw_unspliced",
                            vkey="burst_velocity")
        zz = np.load(save_path)
        params = np.asarray(zz["Optimzal Parameters"], dtype=np.float64)
        sub.var["burst_velocity_gamma"] = params[:, 2]
        sub.var["burst_velocity_KLdiv"] = np.asarray(zz["KLdiv"])
        velocity_graph(sub, transition_matrix_mode="count",
                       xkey="Ms", ukey="Mu", gene_subset=genes, n_jobs=1)
        scv.tl.velocity_confidence(sub, vkey="burst_velocity")
        conf.append(np.asarray(sub.obs["burst_velocity_confidence"]))
        TM = scv.utils.get_transition_matrix(sub, vkey="burst_velocity")
        TM = sp.csr_matrix(TM)
        TMs.append(TM)
        dt = time.time() - t0
        gamma = params[:, 2]
        n_gamma = int((gamma > 0).sum())
        rows_meta.append(dict(
            topic=k, n_topic_cells=int(len(ttc_indices[x])),
            n_steady_state=int(len(ttc_ss_indices[x])), n_genes=len(genes),
            n_gamma_positive=n_gamma,
            gamma_median=float(np.median(gamma[gamma > 0]))
            if n_gamma else 0.0,
            tm_nnz=int(TM.nnz), runtime_s=round(dt, 1)))
        log(f"[{ds}] T{k}: gamma>0 {n_gamma}/{len(genes)}, "
            f"gamma_med={rows_meta[-1]['gamma_median']:.4f}, "
            f"TM nnz={TM.nnz}, {dt:.0f}s")

    M, W, n_fallback = combined_transitions(
        a.n_obs, topics, ttc_indices, TMs, L, a.obsp["connectivities"])
    sp.save_npz(out_tm, M)
    np.savez_compressed(
        d / f"{ds}_topic_weights_used.npz",
        W=W, topics=np.asarray(topics), cell_topic_percentile=TOPIC_PERCENTILE)
    meta = dict(
        dataset=ds, K=K, topics=topics, topics_skipped=skipped,
        topic_percentile=TOPIC_PERCENTILE,
        steady_state_percentile=STEADY_STATE_PERCENTILE,
        n_cells=int(a.n_obs), n_genes=int(a.n_vars),
        infer_xkey="raw_spliced", infer_ukey="raw_unspliced",
        embed_xkey="Ms", embed_ukey="Mu",
        transition_matrix_mode="count",
        n_fallback_uniform_rows=n_fallback,
        tm_nnz=int(M.nnz), topic_rows=rows_meta,
        runtime_s=round(time.time() - t_all, 1),
        neighbors="scVelo 30-NN on the global PCA of the HVG-2000 object "
                  "(recomputed on each topic-cell subset, reusing X_pca)",
    )
    with open(out_meta, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    pd.DataFrame(rows_meta).to_csv(
        d / f"{ds}_topicvelo_topic_timing.csv", index=False)
    log(f"[{ds}] TM done: nnz={M.nnz}, fallback rows={n_fallback}, "
        f"{time.time() - t_all:.0f}s")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", default=None,
                    choices=DATASETS)
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    for ds in (args.dataset or DATASETS):
        with Tee(LOG / f"TopicVelo_burst_{ds}.log"):
            log(f"command: topicvelo_03_burst_tm.py --dataset {ds}")
            try:
                run_dataset(ds, recompute=args.recompute)
            except Exception:
                log(f"[{ds}] BURST/TM FAILED:\n{traceback.format_exc()}")
                raise


if __name__ == "__main__":
    main()
