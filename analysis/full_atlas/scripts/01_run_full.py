#!/usr/bin/env python3
"""Run the current BurstKin 0.2.0 protocol on the full gastrulation atlas.

The input is the complete 89,267-cell Pijuan-Sala atlas with raw spliced and
unspliced layers.  The run uses the same current official-protocol call as the
sub300 figure field: NB2D, exact 200-neighbour features, exact 30-neighbour
velocity graph, 2,000-PCA HVGs, min_pcnt=0.02, max_genes=4,000 and no
library-size correction.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "64")
os.environ.setdefault("NUMBA_NUM_THREADS", "64")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
CACHE = OUT / "cache"
TAB = OUT / "tables"
LOG = OUT / "logs"
for _d in (CACHE, TAB, LOG):
    _d.mkdir(parents=True, exist_ok=True)

PAPER = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("BURSTKIN_DATA", PAPER / "download"))
INPUT = DATA / "Gastrulation/gastrulation.h5ad"
TRUTH = PAPER / "analysis/paga_truth/tables/edge_truth_54.csv"
LOG_PATH = LOG / "01_run_full.log"
SEED = 0
N_CELLS_EXPECTED = 89267
N_GENES_EXPECTED = 53801


class Tee:
    def __init__(self, stream, path):
        self.stream = stream
        self.fh = open(path, "w", encoding="utf-8")

    def write(self, s):
        self.stream.write(s)
        self.fh.write(s)
        return len(s)

    def flush(self):
        self.stream.flush()
        self.fh.flush()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9


def sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def package_provenance():
    import burstkin
    return {"version": getattr(burstkin, "__version__", None)}


def transition_enrichment(adata):
    import scvelo as scv  # noqa: F401  (ensures the same environment)
    labels = np.asarray(adata.obs["clusters"].astype(str))
    cats = list(pd.Categorical(labels).categories)
    codes = pd.Categorical(labels, categories=cats).codes.astype(np.int64)
    frac = np.bincount(codes, minlength=len(cats)).astype(np.float64)
    frac /= frac.sum()
    G = adata.uns.get("velocity_graph", None)
    if G is None:
        G = adata.obsp.get("velocity_graph", None)
    G = sp.csr_matrix(G, dtype=np.float64)
    row = np.asarray(G.sum(axis=1)).ravel()
    row[row == 0] = 1.0
    G = G.multiply(1.0 / row[:, None]).tocsr()
    C = sp.csr_matrix(
        (np.ones(codes.size, dtype=np.float64),
         (np.arange(codes.size), codes)),
        shape=(codes.size, len(cats)))
    M = np.asarray((C.T @ G @ C).todense(), dtype=np.float64)
    M = M / np.maximum(M.sum(axis=1, keepdims=True), 1e-12)
    E = M / np.maximum(frac[None, :], 1e-12)
    return cats, frac, M, E


def edge_call(E, cats, a, b, truth_src, truth_dst):
    pos = {c: i for i, c in enumerate(cats)}
    if a not in pos or b not in pos:
        return dict(E_ab=np.nan, E_ba=np.nan, ratio=np.nan,
                    directed=False, status="missing")
    i, j = pos[a], pos[b]
    eab, eba = float(E[i, j]), float(E[j, i])
    hi, lo = max(eab, eba), min(eab, eba)
    ratio = hi / lo if lo > 0 else np.inf
    directed = bool(ratio >= 1.3 and abs(eab - eba) > 0.05)
    if not directed:
        status = "undirected"
    elif (truth_src == a and truth_dst == b and eab > eba) or (
            truth_src == b and truth_dst == a and eba > eab):
        status = "correct"
    else:
        status = "reverse"
    return dict(E_ab=eab, E_ba=eba, ratio=ratio,
                directed=directed, status=status)


def main():
    import burstkin
    import torch

    tee = Tee(sys.stdout, LOG_PATH)
    sys.stdout = tee
    log(f"burstkin {getattr(burstkin, '__version__', None)} from "
        f"{burstkin.__file__}")
    prov = package_provenance()
    log("package provenance: " + json.dumps(prov, ensure_ascii=False))

    if not INPUT.exists():
        raise SystemExit(f"missing input: {INPUT}")
    log(f"reading {INPUT}")
    t0 = time.perf_counter()
    a = ad.read_h5ad(INPUT)
    read_s = time.perf_counter() - t0
    log(f"input {a.shape}; read {read_s:.1f}s; rss={rss_gb():.2f} GB")
    if tuple(a.shape) != (N_CELLS_EXPECTED, N_GENES_EXPECTED):
        raise SystemExit(f"unexpected input shape {a.shape}")
    for key in ("spliced", "unspliced"):
        if key not in a.layers:
            raise SystemExit(f"missing layer {key}")
    if "celltype" not in a.obs or "stage" not in a.obs:
        raise SystemExit("atlas is missing celltype/stage labels")
    a.obs["clusters"] = pd.Categorical(a.obs["celltype"].astype(str))
    a.obs["stage"] = pd.Categorical(a.obs["stage"].astype(str))
    log(f"labels: {a.obs['clusters'].nunique()} cell types, "
        f"{a.obs['stage'].nunique()} stages")

    config = dict(
        model_name="NB2D", method="exact", n_top_genes=2000, n_pca=50,
        feature_n_neighbors=200, velocity_n_neighbors=30, max_epochs=600,
        min_pcnt=0.02, moment_norm="per_layer", min_shared_counts=20,
        min_r2=0.01, min_gamma=0.01, max_genes=4000,
        libsize_correction=False, field_smooth_w=0.5, seed=SEED,
        deterministic=True, n_threads=64,
    )
    log("running run_velocity_pipeline with current protocol")
    t_run = time.perf_counter()
    a = burstkin.run_velocity_pipeline(a, **config, verbose=True)
    run_s = time.perf_counter() - t_run
    log(f"pipeline done in {run_s:.1f}s; rss={rss_gb():.2f} GB")

    sel = np.asarray(a.var["velocity_genes"], dtype=bool)
    genes = np.asarray(a.var_names, dtype=str)[sel]
    V = np.asarray(a.layers["velocity"][:, sel].toarray(), dtype=np.float32)
    Ms = np.asarray(a.layers["Ms"][:, sel].toarray(), dtype=np.float32)
    Mu = np.asarray(a.layers["Mu"][:, sel].toarray(), dtype=np.float32)
    G = a.uns.get("velocity_graph", None)
    if G is None:
        G = a.obsp.get("velocity_graph", None)
    G = sp.csr_matrix(G, dtype=np.float32)
    knn = np.asarray(a.uns["neighbors"]["indices"], dtype=np.int64)
    if knn.shape[1] < 30:
        raise SystemExit(f"expected >=30 neighbours, got {knn.shape}")
    knn = knn[:, :30]
    clusters = np.asarray(a.obs["clusters"].astype(str))
    stage = np.asarray(a.obs["stage"].astype(str))
    x_umap = np.asarray(a.obsm["X_umap"], dtype=np.float32)
    velocity_umap = np.asarray(a.obsm["velocity_umap"], dtype=np.float32)
    log(f"selected {genes.size} velocity genes; field {V.shape}")

    field = CACHE / "field_0.2.0.npz"
    np.savez_compressed(
        field,
        V=V, Ms=Ms, Mu=Mu, genes=genes,
        cells=np.asarray(a.obs_names, dtype=str),
        clusters=clusters, stage=stage,
        x_umap=x_umap, velocity_umap=velocity_umap, knn30=knn,
        graph_data=G.data, graph_indices=G.indices,
        graph_indptr=G.indptr,
        graph_shape=np.asarray(G.shape, dtype=np.int64),
    )
    del V, Ms, Mu
    gc.collect()
    log(f"wrote {field} ({field.stat().st_size / 1e9:.2f} GB)")

    truth = pd.read_csv(TRUTH)
    cats, frac, M, E = transition_enrichment(a)
    # Full 54-edge status table.
    rows = []
    for r in truth.itertuples(index=False):
        call = edge_call(E, cats, str(r.a), str(r.b),
                         str(r.truth_src), str(r.truth_dst))
        rows.append(dict(
            edge_id=int(r.edge_id), a=str(r.a), b=str(r.b),
            role=str(r.role), truth_src=str(r.truth_src),
            truth_dst=str(r.truth_dst), **call))
    calls = pd.DataFrame(rows)
    calls.to_csv(TAB / "paga54_full_calls_0.2.0.csv", index=False)
    for name, mask in [
            ("T1", calls.role == "primary"),
            ("T1T2", calls.role.isin(["primary", "secondary"]))]:
        q = calls[mask]
        vc = q.status.value_counts()
        log(f"{name}: correct={int(vc.get('correct', 0))} "
            f"reverse={int(vc.get('reverse', 0))} "
            f"undirected={int(vc.get('undirected', 0))} "
            f"missing={int(vc.get('missing', 0))}")
    root = calls[(calls.a == "Epiblast") &
                 (calls.b == "Primitive Streak")]
    if len(root):
        root = root.iloc[0]
        log(f"root: E_ab={root.E_ab:.4f} E_ba={root.E_ba:.4f} "
            f"ratio={root.ratio:.4f} status={root.status}")

    metrics = {k: (v.item() if isinstance(v, np.generic) else v)
               for k, v in dict(
                   n_cells=int(a.n_obs), n_genes=int(a.n_vars),
                   n_velocity_genes=int(genes.size),
                   n_candidates=int(a.uns["burstkin_velocity"]["n_candidates"]),
                   n_gate_pass=int(a.uns["burstkin_velocity"]["n_gate_pass"]),
                   coherence=None,
                   root_E_ab=float(root.E_ab) if len(root) else None,
                   root_E_ba=float(root.E_ba) if len(root) else None,
                   root_ratio=float(root.ratio) if len(root) else None,
                   root_status=str(root.status) if len(root) else None,
               ).items()}
    for name, mask in [
            ("T1", calls.role == "primary"),
            ("T1T2", calls.role.isin(["primary", "secondary"]))]:
        vc = calls.loc[mask, "status"].value_counts()
        for status in ("correct", "reverse", "undirected", "missing"):
            metrics[f"{name}_{status}"] = int(vc.get(status, 0))
    metrics.update(dict(
        run_seconds=run_s,
        read_seconds=read_s,
        peak_rss_gb=rss_gb(),
        field=field.name,
    ))
    (TAB / "full_metrics_0.2.0.json").write_text(
        json.dumps(to_jsonable(metrics), indent=2), encoding="utf-8")
    (TAB / "run_config_0.2.0.json").write_text(
        json.dumps(to_jsonable(dict(config=config, package=prov,
                                    input=str(INPUT),
                                    input_sha256=sha256(INPUT),
                                    shape=list(a.shape))), indent=2),
        encoding="utf-8")
    log("metrics: " + json.dumps(to_jsonable(metrics), ensure_ascii=False))
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        log("FAILED:\n" + traceback.format_exc())
        raise
