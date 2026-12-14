#!/usr/bin/env python3
"""Shared constants and helpers for the CellRank 8-method analysis.

All paths are read-only outside ``analysis/cellrank_gastrulation``.  The
analysis uses the 2935-gene sub300 field.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("NUMBA_NUM_THREADS", "16")

import numpy as np
import pandas as pd
import scipy.sparse as sp

BASE = Path(__file__).resolve().parents[3]
PKG = BASE
AN = PKG / "analysis"
HERE = AN / "cellrank_gastrulation"
CACHE = HERE / "cache"
TAB = HERE / "results/tables"
FIG = HERE / "figures"
LOG = HERE / "logs"
for _d in (CACHE, TAB, FIG, LOG):
    _d.mkdir(parents=True, exist_ok=True)

OFF = AN / "edge_protocol"
PN = AN / "sub300_native"
FIELD = OFF / "results/sub300_burstkin_nb2d_exact30_seed0_field.npz"
FIELD_META = OFF / "tables/meta_sub300_burstkin_nb2d_exact30_seed0.json"
T1_CSV = OFF / "inputs/sub300_t1_edges.csv"
PAGA54_CSV = OFF / "tables/paga54_sub300_burstkin_nb2d_exact30_seed0.csv"
PAGA_ORIENT = (Path(os.environ.get("BURSTKIN_DATA", PKG / "data")) /
               "sub300/paga54_all_method_orientations.csv")
OBS_CSV = Path(os.environ.get("SUB300_OBS_CSV",
                             PKG / "data/sub300/obs.csv"))
KNN_IDX = Path(os.environ.get("SUB300_KNN_IDX",
                             PKG / "data/sub300/knn_pub50_idx.npy"))
MS_FULL = PN / "cache/Ms_exact30_full25608.npy"
MS_FULL_META = PN / "cache/Ms_exact30_full25608.json"
TV_T = PN / "cache/topicvelo/topicvelo_combined_T.npz"
FIG4_METHODS = AN / "fig4/results/tables/fig4_methods.csv"
BP_H5AD = Path(os.environ.get("SUB300_BP_H5AD",
                             PKG / "data/sub300/bp_params.h5ad"))
SHA_AUDIT = CACHE / "_sha256_audit.txt"

METHODS = ["BurstKin", "scVelo_stochastic", "scVelo_deterministic",
           "scVelo_dynamical", "velocyto", "UniTVelo", "cell2fate",
           "TopicVelo"]
V_METHODS = METHODS[:7]
EXTERNAL_V = METHODS[1:7]
ARMS = ["common", "native"]

DIR_RATIO = 1.3
DIR_ABS = 0.05
STAGE_AUC_MIN = 0.65
ROOT = ("Epiblast", "Primitive Streak")
EARLY_SIX = [
    ("Epiblast", "Primitive Streak"),
    ("Caudal epiblast", "NMP"),
    ("Nascent mesoderm", "Mixed mesoderm"),
    ("Primitive Streak", "Nascent mesoderm"),
    ("Anterior Primitive Streak", "Def. endoderm"),
    ("Rostral neurectoderm", "Forebrain/Midbrain/Hindbrain"),
]
EARLY_LABELS = {f"{a}->{b}" for a, b in EARLY_SIX}

# Native velocity caches: velocity, genes, cells, mask.
VEL_SPEC = {
    "scVelo_stochastic": ("scVelo_stochastic_velocity.npy",
                          "scVelo_stochastic_genes.npy",
                          "scVelo_stochastic_cells.npy",
                          "scVelo_stochastic_mask.npy"),
    "scVelo_deterministic": ("scVelo_deterministic_velocity.npy",
                             "scVelo_deterministic_genes.npy",
                             "scVelo_deterministic_cells.npy",
                             "scVelo_deterministic_mask.npy"),
    "scVelo_dynamical": ("scVelo_dynamical_velocity.npy",
                         "scVelo_dynamical_genes.npy",
                         "scVelo_dynamical_cells.npy",
                         "scVelo_dynamical_mask.npy"),
    "velocyto": ("velocyto_velocity.npy", "velocyto_genes.npy",
                 "velocyto_cells.npy", "velocyto_mask.npy"),
    "UniTVelo": ("UniTVelo_velocity.npy", "UniTVelo_genes.npy",
                 "UniTVelo_cells.npy", "UniTVelo_mask.npy"),
    "cell2fate": ("cell2fate_velocity.npy", "cell2fate_genes.npy",
                  "cell2fate_cells.npy", "cell2fate_mask.npy"),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Tee:
    def __init__(self, path: Path):
        self.fh = open(path, "w", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        log(msg)
        self.fh.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


def sha256(path: Path | str, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(obj, path: Path) -> None:
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, Path):
            return str(o)
        return o

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(clean(obj), fh, indent=2, ensure_ascii=False)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_field():
    z = np.load(FIELD, allow_pickle=True)
    cells = np.array([str(c) for c in z["cells"]])
    genes = np.array([str(g) for g in z["genes"]])
    clusters = np.array([str(c) for c in z["clusters"]])
    stage = np.array([str(s) for s in z["stage"]])
    cats = list(pd.Categorical(clusters).categories)
    codes = pd.Categorical(clusters, categories=cats).codes.astype(np.int64)
    frac = np.bincount(codes, minlength=len(cats)).astype(float)
    frac /= frac.sum()
    return dict(z=z, cells=cells, genes=genes, clusters=clusters,
                stage=stage, cats=cats, codes=codes, frac=frac,
                pos={c: i for i, c in enumerate(cats)})


def load_obs():
    obs = pd.read_csv(OBS_CSV)
    return obs


def load_bp_genes() -> np.ndarray:
    """Gene order of the raw bp universe (read from the h5ad index)."""
    cache = CACHE / "bp_genes.npy"
    if cache.exists():
        return np.load(cache, allow_pickle=True)
    import h5py

    with h5py.File(BP_H5AD, "r") as f:
        genes = np.array([x.decode() if isinstance(x, bytes) else str(x)
                          for x in f["var/index"][:]])
    np.save(cache, genes)
    return genes


def load_knn_common() -> np.ndarray:
    return np.load(KNN_IDX)[:, :30].astype(np.int64)


def sym_union_graph(knn: np.ndarray) -> sp.csr_matrix:
    """Symmetric binary union of a kNN index matrix plus self loops."""
    knn = np.asarray(knn, dtype=np.int64)
    n, k = knn.shape
    rows = np.repeat(np.arange(n, dtype=np.int64), k)
    A = sp.csr_matrix((np.ones(n * k, dtype=np.float32),
                       (rows, knn.ravel())), shape=(n, n))
    A.sum_duplicates()
    A.data[:] = 1.0
    A = ((A + A.T) > 0).astype(np.float32)
    A.setdiag(1.0)
    A = A.tocsr()
    A.sort_indices()
    return A


def build_common_conn(force: bool = False) -> sp.csr_matrix:
    path = CACHE / "common_conn.npz"
    if path.exists() and not force:
        return sp.load_npz(path).tocsr()
    conn = sym_union_graph(load_knn_common())
    sp.save_npz(path, conn)
    return conn


def load_vel(method: str):
    """Load a method's native velocity field in its native gene order."""
    if method == "BurstKin":
        z = np.load(FIELD, allow_pickle=True)
        return (np.asarray(z["V"], dtype=np.float32),
                np.array([str(g) for g in z["genes"]]),
                np.ones(len(z["genes"]), dtype=bool))
    vf, gf, cf, mf = VEL_SPEC[method]
    V = np.load(PN / "cache" / vf)
    genes = np.load(PN / "cache" / gf, allow_pickle=True)
    genes = np.array([str(g) for g in genes])
    mask = np.load(PN / "cache" / mf)
    return np.asarray(V, dtype=np.float32), genes, np.asarray(mask, bool)


def method_gene_space(method: str):
    """Genes and velocity mask used for a method in both arms."""
    V, genes, mask = load_vel(method)
    if method == "TopicVelo":
        raise ValueError("TopicVelo has no per-gene velocity field")
    if not mask.any():
        raise ValueError(f"{method}: empty native mask")
    return V[:, mask], genes[mask], mask


def ms_exact30_subset(genes: np.ndarray) -> np.ndarray:
    """Exact-30 Ms columns for ``genes`` (native order)."""
    bp = load_bp_genes()
    idx = pd.Index(bp).get_indexer(np.asarray(genes, dtype=str))
    if (idx < 0).any():
        missing = np.asarray(genes)[idx < 0][:5]
        raise RuntimeError(f"genes absent from bp universe: {missing}")
    ms = np.load(MS_FULL, mmap_mode="r")
    return np.asarray(ms[:, idx], dtype=np.float32)


def load_direct_t1() -> pd.DataFrame:
    d = pd.read_csv(PN / "tables/t1_edges_native.csv")
    d["status_new"] = [direction_status(a, b)
                       for a, b in zip(d.E_ab, d.E_ba)]
    return d


def load_direct_paga() -> pd.DataFrame:
    d = pd.read_csv(PN / "tables/paga54_native.csv")
    d["status_new"] = [direction_status(a, b)
                       for a, b in zip(d.E_ab, d.E_ba)]
    return d


def direct_burstkin_E():
    """Direct BurstKin 2935 E matrix from the current field velocity graph."""
    f = load_field()
    z = f["z"]
    G = sp.csr_matrix(
        (np.asarray(z["graph_data"], dtype=np.float32),
         np.asarray(z["graph_indices"], dtype=np.int32),
         np.asarray(z["graph_indptr"], dtype=np.int64)),
        shape=tuple(int(x) for x in z["graph_shape"]))
    rs = np.asarray(G.sum(1)).ravel()
    rs[rs == 0] = 1.0
    Gn = sp.diags(1.0 / rs) @ G
    C = sp.csr_matrix((np.ones(len(f["codes"]), dtype=np.float32),
                       (np.arange(len(f["codes"])), f["codes"])),
                      shape=(len(f["codes"]), len(f["cats"])))
    M = np.asarray((C.T @ Gn @ C).todense(), dtype=np.float64)
    row = M.sum(1, keepdims=True)
    M = np.divide(M, row, out=np.zeros_like(M), where=row > 0)
    E = M / f["frac"][None, :]
    return E, f


def direction_status(e_ab: float, e_ba: float) -> str:
    if not np.isfinite(e_ab) or not np.isfinite(e_ba):
        return "not_testable"
    hi, lo = max(e_ab, e_ba), min(e_ab, e_ba)
    ratio = hi / lo if lo > 0 else np.inf
    if ratio < DIR_RATIO or abs(e_ab - e_ba) <= DIR_ABS:
        return "undirected"
    return "correct" if e_ab > e_ba else "reverse"


def direction_ratio(e_ab: float, e_ba: float) -> float:
    hi, lo = max(e_ab, e_ba), min(e_ab, e_ba)
    return hi / lo if lo > 0 else np.inf


def orientation_label(a: str, b: str, e_ab: float, e_ba: float):
    if not np.isfinite(e_ab) or not np.isfinite(e_ba) or e_ab == e_ba:
        return ("", "")
    return (a, b) if e_ab > e_ba else (b, a)


def aggregate_transition(T: sp.spmatrix, codes: np.ndarray, ncat: int,
                         frac: np.ndarray):
    """M = C^T T C with row-normalized T and M; E = M / frac."""
    T = sp.csr_matrix(T, dtype=np.float64)
    rs = np.asarray(T.sum(1)).ravel()
    zero_rows = int((rs == 0).sum())
    rs[rs == 0] = 1.0
    T = sp.diags(1.0 / rs) @ T
    n = T.shape[0]
    C = sp.csr_matrix((np.ones(n, dtype=np.float64),
                       (np.arange(n, dtype=np.int64), codes)),
                      shape=(n, ncat))
    M = np.asarray((C.T @ T @ C).todense(), dtype=np.float64)
    row = M.sum(1, keepdims=True)
    row[row == 0] = 1.0
    M = M / row
    E = M / frac[None, :]
    return M, E, zero_rows


def stage_auc_matrix(stage_codes: np.ndarray, codes: np.ndarray, n_cat: int,
                     n_stage: int) -> np.ndarray:
    """P(stage_i > stage_j), ties contribute 0.5."""
    counts = np.zeros((n_cat, n_stage), dtype=np.float64)
    np.add.at(counts, (np.asarray(codes, dtype=int),
                       np.asarray(stage_codes, dtype=int)), 1.0)
    n = counts.sum(axis=1)
    csum = counts.cumsum(axis=1)
    auc = np.zeros((n_cat, n_cat), dtype=np.float64)
    for i in range(n_cat):
        for j in range(n_cat):
            if n[i] == 0 or n[j] == 0:
                auc[i, j] = np.nan
                continue
            lt = np.concatenate([[0.0], csum[j][:-1]])
            auc[i, j] = (counts[i] * (lt + 0.5 * counts[j])).sum() / (
                n[i] * n[j])
    return auc


def paga_reference(E_bk: np.ndarray, f) -> pd.DataFrame:
    """PAGA54 topology with the direct BurstKin reference orientation."""
    p = pd.read_csv(PAGA54_CSV)
    if len(p) != 54:
        raise RuntimeError(f"expected 54 PAGA edges, got {len(p)}")
    # Fixed stage-order reference (BurstKin rows of the orientation table).
    o = pd.read_csv(PAGA_ORIENT)
    ob = o[o["method"] == "BurstKin"].set_index(["a", "b"])
    if len(ob) != 54:
        raise RuntimeError(f"expected 54 orientation rows, got {len(ob)}")
    rows = []
    for k, r in enumerate(p.itertuples(index=False), start=1):
        i, j = f["pos"][r.a], f["pos"][r.b]
        eab, eba = float(E_bk[i, j]), float(E_bk[j, i])
        st = direction_status(eab, eba)
        src, dst = orientation_label(r.a, r.b, eab, eba)
        ref = ob.loc[(r.a, r.b)]
        rows.append(dict(
            edge_id=k, a=r.a, b=r.b, E_ab=eab, E_ba=eba,
            ratio=direction_ratio(eab, eba), source_status=st,
            source_src=src, source_dst=dst,
            ref_src="" if pd.isna(ref.src) else str(ref.src),
            ref_dst="" if pd.isna(ref.dst) else str(ref.dst),
            ref_auc=(float(ref.stage_auc_src_dst)
                     if pd.notna(ref.stage_auc_src_dst) else np.nan),
        ))
    return pd.DataFrame(rows)


def paga_against(src: str, dst: str, row, stage_auc: np.ndarray,
                 f) -> tuple[bool, float]:
    """Stage-order conflict for a directed PAGA edge."""
    if row.ref_src and row.ref_dst and np.isfinite(row.ref_auc):
        auc_or = (row.ref_auc if (src, dst) == (row.ref_src, row.ref_dst)
                  else 1.0 - row.ref_auc)
    else:
        auc_or = float(stage_auc[f["pos"][src], f["pos"][dst]])
    return bool(auc_or >= STAGE_AUC_MIN), auc_or


def edge_relation(direct_directed: bool, direct_src: str, direct_dst: str,
                  cr_directed: bool, cr_src: str, cr_dst: str) -> str:
    if not direct_directed and not cr_directed:
        return "both_undirected"
    if direct_directed and not cr_directed:
        return "lost"
    if not direct_directed and cr_directed:
        return "new"
    if (direct_src, direct_dst) == (cr_src, cr_dst):
        return "same"
    return "opposite"


def knn_to_conn(path: Path, force: bool = False) -> sp.csr_matrix:
    if path.exists() and not force:
        return sp.load_npz(path).tocsr()
    idx = np.load(path.with_suffix(".npy"))
    conn = sym_union_graph(idx)
    sp.save_npz(path, conn)
    return conn
