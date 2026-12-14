#!/usr/bin/env python3
"""Shared constants and helpers for the Arabidopsis root CellRank analysis.

All writes stay inside ``analysis/cellrank_arabidopsis``.  Inputs are
read-only; the canonical BurstKin field is the current Fig5 field
(5,475 cells x 2,038 genes).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("NUMBA_NUM_THREADS", "16")

import numpy as np
import pandas as pd
import scipy.sparse as sp

BASE = Path(__file__).resolve().parents[3]
PKG = BASE
AN = PKG / "analysis"
HERE = AN / "cellrank_arabidopsis"
CACHE = HERE / "cache"
TAB = HERE / "results/tables"
FIG = HERE / "figures"
LOG = HERE / "logs"
for _d in (CACHE, TAB, FIG, LOG):
    _d.mkdir(parents=True, exist_ok=True)

# ---- inputs (read-only) -----------------------------------------------------
FIELD = AN / "fig5/results/latest_nb2d_exact30_seed0_field.npz"
FIELD_ALT = (AN / "edge_protocol/results/"
             "root_burstkin_nb2d_exact30_seed0_field.npz")
PRE_H5AD = (AN / "edge_protocol/inputs/"
            "root_pre_with_labels.h5ad")
STATE_LABELS_CSV = AN / "fig5/root_velo/inputs/state_labels.csv"
OBS_CSV = AN / "fig5/root_velo/inputs/cell_annotation.csv"
CELL_LABELS_CSV = AN / "fig5/annotation/cell_labels.csv"

QC_CSV = AN / "fig5/results/tables/fig5_qc_methods.csv"
MEM18_CSV = AN / "fig5/results/tables/fig5_mem18_edges.csv"
MEM18_METHODS = AN / "fig5/results/tables/fig5_mem18_methods.csv"
DIRECTION_EDGES = AN / "fig5/results/tables/direction_edges.csv"
ZONE_TABLE = (AN / "edge_protocol/tables/"
              "zone_root_burstkin_nb2d_exact30_seed0.csv")

SCV_DIR = AN / "scvelo_official/results"
EXT_NPZ = {
    "scVelo_stochastic":
        SCV_DIR / "arabidopsis_root_stochastic.npz",
    "scVelo_deterministic":
        SCV_DIR / "arabidopsis_root_deterministic.npz",
    "scVelo_dynamical":
        SCV_DIR / "arabidopsis_root_dynamical.npz",
    "velocyto": (AN / "benchmark/external/velocyto/results/"
                 "arabidopsis_root_velocyto.npz"),
    "UniTVelo": (AN / "benchmark/external/unitvelo/results/"
                 "arabidopsis_root_UniTVelo.npz"),
    "cell2fate": (AN / "benchmark/external/cell2fate/results/"
                  "arabidopsis_root_cell2fate.npz"),
    "TopicVelo": (AN / "benchmark/results/"
                  "arabidopsis_root_TopicVelo.npz"),
}

METHODS = ["BurstKin", "scVelo_stochastic", "scVelo_deterministic",
           "scVelo_dynamical", "velocyto", "UniTVelo", "cell2fate",
           "TopicVelo"]
V_METHODS = METHODS[:7]
EXTERNAL_V = METHODS[1:7]
ARMS = ["common", "native"]

DIR_RATIO = 1.3
DIR_ABS = 0.05

QC_CLUSTERS = (11, 12)
QC_SOURCE = "Quiescent center"
QC_TARGETS = [
    "Cortex (early/meristematic)",
    "Xylem",
    "Endodermis ERS+",
    "LRC/epidermis initial",
    "Vascular initial",
]

MEM_EDGES = [
    ("Cortex", "Meristem", "Elongation", True),
    ("Cortex", "Elongation", "Maturation", True),
    ("Endodermis", "Meristem", "Elongation", True),
    ("Endodermis", "Elongation", "Maturation", True),
    ("Epidermis", "Meristem", "Elongation", True),
    ("Epidermis", "Elongation", "Maturation", True),
    ("LRC", "Meristem", "Elongation", True),
    ("LRC", "Elongation", "Maturation", True),
    ("LRC_initial", "Proximal", "Distal", True),
    ("Xylem", "Meristem", "Elongation", True),
    ("Xylem", "Elongation", "Maturation", True),
    ("XPP", "Meristem", "Elongation", True),
    ("XPP", "Elongation", "Maturation", True),
    ("MCC", "Meristem", "Elongation", True),
    ("MCC", "Elongation", "Maturation", True),
    ("RootCap_early", "Meristem", "Elongation", False),
    ("RootCap_early", "Elongation", "Maturation", False),
    ("RootCap_PD", "Proximal", "Distal", False),
]
MEM18_LABELS = {f"{g}:{z1}->{z2}" for g, z1, z2, _ in MEM_EDGES}

N_CELLS = 5475
N_GENES_H5AD = 23409

# Expected graph sizes (frozen by the pre-run audit).
COMMON_GRAPH_NNZ = 240487
NATIVE_GRAPH_NNZ = {
    "BurstKin": 240487,
    "scVelo_stochastic": 219280,
    "scVelo_deterministic": 219280,
    "scVelo_dynamical": 219280,
    "velocyto": 240487,
    "UniTVelo": 224755,
    "cell2fate": 183099,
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


# ---- field ------------------------------------------------------------------
def load_field(path: Path = FIELD):
    z = np.load(path, allow_pickle=True)
    cells = np.array([str(c) for c in z["cells"]])
    genes = np.array([str(g) for g in z["genes"]])
    clusters = np.array([str(c) for c in z["clusters"]])
    if len(cells) != N_CELLS or len(genes) != 2038:
        raise RuntimeError(f"unexpected field shape {len(cells)} x "
                           f"{len(genes)}")
    return dict(z=z, cells=cells, genes=genes, clusters=clusters)


def field_graph(z) -> sp.csr_matrix:
    """The directed weighted velocity graph stored in the field."""
    return sp.csr_matrix(
        (np.asarray(z["graph_data"], dtype=np.float32),
         np.asarray(z["graph_indices"], dtype=np.int32),
         np.asarray(z["graph_indptr"], dtype=np.int64)),
        shape=tuple(int(x) for x in z["graph_shape"]))


# ---- annotation -------------------------------------------------------------
def load_annotations(cells: np.ndarray):
    cell_labels = pd.read_csv(CELL_LABELS_CSV).set_index("barcode")
    state_labels = pd.read_csv(STATE_LABELS_CSV).set_index("barcode")
    obs = pd.read_csv(OBS_CSV, index_col=0)
    for name, df in [("cell_labels", cell_labels), ("state_labels", state_labels),
                     ("cell_annotation", obs)]:
        missing = set(cells) - set(df.index.astype(str))
        if missing:
            raise RuntimeError(f"{name}: {len(missing)} field cells missing")
    return cell_labels.loc[cells], state_labels.loc[cells], obs.loc[cells]


def group_labels(ct, lin) -> np.ndarray:
    """Verbatim lineage grouping from the frozen eval_root_zone conventions."""
    out = np.full(len(ct), "excluded", dtype=object)
    for i, (c, L) in enumerate(zip(ct, lin)):
        c, L = str(c), str(L)
        if L == "QC/niche":
            out[i] = "QC"
        elif L == "Cortex":
            out[i] = "Cortex"
        elif L == "Endodermis":
            out[i] = "Endodermis"
        elif L == "Epidermis":
            out[i] = "Epidermis"
        elif L == "LRC/epidermis":
            if "initial" in c:
                out[i] = "LRC_initial"
            elif "Lateral root cap" in c:
                out[i] = "LRC"
            elif "Trichoblast" in c or "Atrichoblast" in c:
                out[i] = "Epidermis"
        elif L == "Vascular/stele":
            if "Xylem pole pericycle" in c:
                out[i] = "XPP"
            elif "Phloem companion" in c:
                out[i] = "MCC"
            elif "Xylem" in c:
                out[i] = "Xylem"
            elif "initial" in c:
                out[i] = "VascInitial"
        elif L == "Root cap/columella":
            if "MRN1+" in c:
                out[i] = "RootCap_early"
            elif "MRN1-high" in c:
                out[i] = "RootCap_PD"
            else:
                out[i] = "RootCap_other"
        elif L == "Cortex / root cap (ambiguous)":
            out[i] = "CortexAmb"
    return out


def mem_labels(state_labels: pd.DataFrame, obs: pd.DataFrame):
    """state ``group|zone`` labels used by the MEM18 evaluation."""
    grp = group_labels(state_labels["cell_type"].astype(str).values,
                       state_labels["lineage"].astype(str).values)
    zone = obs["zone"].astype(str).values
    labels = np.array(
        [f"{g}|{z}" if g != "excluded" else "excluded"
         for g, z in zip(grp, zone)], dtype=object)
    mask = labels != "excluded"
    cats = list(np.unique(labels[mask]))
    codes = np.array([{c: i for i, c in enumerate(cats)}[c]
                      for c in labels[mask]], dtype=np.int64)
    counts = np.bincount(codes, minlength=len(cats)).astype(float)
    frac = counts / counts.sum()
    return dict(labels=labels, mask=mask, cats=cats, codes=codes,
                frac=frac, pos={c: i for i, c in enumerate(cats)})


def qc_classes(cell_labels: pd.DataFrame):
    """16 cell classes; QC source = leiden 11 + 12."""
    ct = cell_labels["cell_type"].astype(str).values
    cats = sorted(pd.unique(ct))
    pos = {c: i for i, c in enumerate(cats)}
    codes = np.array([pos[c] for c in ct], dtype=np.int64)
    counts = np.bincount(codes, minlength=len(cats)).astype(float)
    frac = counts / counts.sum()
    qc = np.where(np.isin(cell_labels["leiden"].values, QC_CLUSTERS))[0]
    return dict(ct=ct, cats=cats, pos=pos, codes=codes, frac=frac, qc=qc)


# ---- graphs -----------------------------------------------------------------
def sym_union_graph(knn, n: int | None = None) -> sp.csr_matrix:
    """Symmetric binary union of a kNN index matrix plus self loops.

    Invalid indices (-1 / out of range) are dropped; duplicate indices are
    collapsed; self entries are absorbed by the explicit self loop.
    """
    knn = np.asarray(knn, dtype=np.int64)
    if n is None:
        n = knn.shape[0]
    valid = (knn >= 0) & (knn < n)
    rows = np.repeat(np.arange(knn.shape[0], dtype=np.int64), knn.shape[1])
    cols = knn.ravel()
    keep = valid.ravel()
    A = sp.csr_matrix(
        (np.ones(int(keep.sum()), dtype=np.float32), (rows[keep], cols[keep])),
        shape=(n, n))
    A.sum_duplicates()
    A.data[:] = 1.0
    A = ((A + A.T) > 0).astype(np.float32)
    A.setdiag(1.0)
    A = A.tocsr()
    A.sort_indices()
    return A


def knn_stats(knn, n: int) -> dict:
    knn = np.asarray(knn, dtype=np.int64)
    invalid = (knn < 0) | (knn >= n)
    self_rows = int(sum(i in set(row) for i, row in enumerate(knn)))
    dup_rows = int(sum(len(set(row[~invalid[i]])) != int((~invalid[i]).sum())
                       for i, row in enumerate(knn)))
    return dict(shape=list(knn.shape), n_columns=int(knn.shape[1]),
                n_invalid=int(invalid.sum()),
                rows_with_invalid=int(invalid.any(1).sum()),
                rows_with_self=self_rows, rows_with_duplicates=dup_rows)


def graph_stats(A: sp.spmatrix) -> dict:
    A = sp.csr_matrix(A)
    rs = np.asarray(A.sum(1)).ravel()
    deg = np.diff(A.indptr)
    return dict(shape=list(A.shape), nnz=int(A.nnz),
                mean_degree=float(deg.mean()), min_degree=int(deg.min()),
                max_degree=int(deg.max()), zero_rows=int((rs == 0).sum()),
                diagonal_mean=float(A.diagonal().mean()))


# ---- velocity fields --------------------------------------------------------
def _load_npz_velocity(path: Path):
    z = np.load(path, allow_pickle=True)
    if "V_data" in z.files:
        V = sp.csr_matrix(
            (z["V_data"], z["V_indices"], z["V_indptr"]),
            shape=tuple(int(x) for x in z["V_shape"])).astype(np.float32)
    else:
        V = sp.csr_matrix(
            (z["data"], z["indices"], z["indptr"]),
            shape=tuple(int(x) for x in z["shape"])).astype(np.float32)
    genes = np.array([str(g) for g in z["genes"]])
    cells = np.array([str(c) for c in z["cells"]])
    mask = (np.asarray(z["velocity_genes"], dtype=bool)
            if "velocity_genes" in z.files else None)
    return V, genes, cells, mask, z


def load_velocity(method: str):
    """Dense native velocity field, native gene vector, native mask."""
    if method == "BurstKin":
        f = load_field()
        return dict(V=np.asarray(f["z"]["V"], dtype=np.float32),
                    V_sparse=None, genes=f["genes"],
                    mask=np.ones(len(f["genes"]), dtype=bool),
                    cells=f["cells"], source=str(FIELD))
    if method == "TopicVelo":
        V, genes, cells, mask, _ = _load_npz_velocity(EXT_NPZ[method])
        return dict(V=None, V_sparse=V, genes=genes, mask=mask,
                    cells=cells, source=str(EXT_NPZ[method]))
    V, genes, cells, mask, _ = _load_npz_velocity(EXT_NPZ[method])
    return dict(V=np.asarray(V.toarray(), dtype=np.float32),
                V_sparse=V, genes=genes, mask=mask, cells=cells,
                source=str(EXT_NPZ[method]))


def method_gene_space(method: str):
    """(V, genes) restricted to the method's saved native gene vector."""
    d = load_velocity(method)
    if d["V"] is None:
        raise ValueError("TopicVelo has no per-gene velocity field")
    return d["V"], d["genes"], d


def method_gene_source(method: str) -> str:
    return {
        "BurstKin": "BurstKin Fig5 field genes (all 2,038)",
        "scVelo_stochastic": "scVelo saved velocity-gene subset (npz genes)",
        "scVelo_deterministic": "scVelo saved velocity-gene subset (npz genes)",
        "scVelo_dynamical": "scVelo saved velocity-gene subset (npz genes)",
        "velocyto": "velocyto saved native field genes (23,409)",
        "UniTVelo": "UniTVelo saved native field genes (2,000)",
        "cell2fate": "cell2fate saved native field genes (2,000)",
        "TopicVelo": "TopicVelo native 2,000-gene field (auxiliary)",
    }[method]


# ---- Ms ---------------------------------------------------------------------
def common_ms_path() -> Path:
    return CACHE / "ms_common_full.npy"


def read_h5ad_spliced() -> sp.csr_matrix:
    """Read ``layers/spliced`` directly from HDF5 (avoids loading all layers)."""
    import h5py

    with h5py.File(PRE_H5AD, "r") as fh:
        g = fh["layers/spliced"]
        shape = tuple(int(x) for x in g.attrs["shape"])
        S = sp.csr_matrix((g["data"][:], g["indices"][:], g["indptr"][:]),
                          shape=shape).astype(np.float32)
    return S


def h5ad_index(key: str) -> np.ndarray:
    """Read ``obs/_index`` or ``var/_index`` as strings."""
    import h5py

    with h5py.File(PRE_H5AD, "r") as fh:
        raw = fh[f"{key}/_index"][:]
    return np.array([x.decode() if isinstance(x, bytes) else str(x)
                     for x in raw])


def build_common_ms(force: bool = False) -> Path:
    """Ms = D^{-1} A S over the common exact-30 graph (all h5ad genes)."""
    path = common_ms_path()
    if path.exists() and not force:
        return path
    f = load_field()
    conn = sym_union_graph(np.asarray(f["z"]["knn30"], dtype=np.int64))
    d = np.asarray(conn.sum(1)).ravel().astype(np.float32)
    if not np.array_equal(h5ad_index("obs"), f["cells"]):
        raise RuntimeError("h5ad cell order differs from the field")
    S = read_h5ad_spliced()
    Ms = sp.diags(1.0 / d) @ conn @ S
    Mden = np.asarray(Ms.todense(), dtype=np.float32)
    if not np.isfinite(Mden).all():
        raise RuntimeError("common Ms contains non-finite values")
    import shutil

    tmp = Path("/tmp") / "cellrank_arabidopsis_ms_common_full.npy"
    np.save(tmp, Mden)
    shutil.move(str(tmp), str(path))
    return path


def h5ad_genes() -> np.ndarray:
    cache = CACHE / "h5ad_genes.npy"
    if cache.exists():
        return np.load(cache, allow_pickle=True)
    genes = h5ad_index("var")
    np.save(cache, genes)
    return genes


def ms_common_subset(genes: np.ndarray) -> np.ndarray:
    bp = h5ad_genes()
    idx = pd.Index(bp).get_indexer(np.asarray(genes, dtype=str))
    if (idx < 0).any():
        missing = np.asarray(genes)[idx < 0][:5]
        raise RuntimeError(f"genes absent from h5ad var: {missing}")
    ms = np.load(common_ms_path(), mmap_mode="r")
    out = np.array(ms[:, idx], dtype=np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError("common Ms subset has non-finite values")
    return out


# ---- status and aggregation -------------------------------------------------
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


def aggregate_transition(T, codes: np.ndarray, n_cat: int, frac: np.ndarray):
    """M = C^T T C with row-normalized T and M; E = M / frac."""
    T = sp.csr_matrix(T, dtype=np.float64)
    rs = np.asarray(T.sum(1)).ravel()
    zero_rows = int((rs == 0).sum())
    rs[rs == 0] = 1.0
    T = sp.diags(1.0 / rs) @ T
    n = T.shape[0]
    C = sp.csr_matrix((np.ones(n, dtype=np.float64),
                       (np.arange(n, dtype=np.int64), codes)),
                      shape=(n, n_cat))
    M = np.asarray((C.T @ T @ C).todense(), dtype=np.float64)
    row = M.sum(1, keepdims=True)
    row[row == 0] = 1.0
    M = M / row
    E = M / frac[None, :]
    return M, E, zero_rows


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


# ---- direct Fig5 evaluation -------------------------------------------------
def load_direct_tables():
    qc = pd.read_csv(QC_CSV)
    mem = pd.read_csv(MEM18_CSV)
    summ = pd.read_csv(MEM18_METHODS)
    if len(qc) != 40 or sorted(qc.method.unique()) != sorted(METHODS):
        raise RuntimeError("fig5_qc_methods.csv is not 8 methods x 5 edges")
    counts = mem.groupby("method").size()
    if any(int(counts.get(m, 0)) != 18 for m in METHODS):
        raise RuntimeError("fig5_mem18_edges.csv is missing an 18-edge method")
    if "TopicVelo_TM" not in counts.index:
        raise RuntimeError("fig5_mem18_edges.csv has no TopicVelo_TM rows")
    if len(summ) != 8:
        raise RuntimeError("fig5_mem18_methods.csv is not 8 methods")
    return qc, mem, summ


def direct_qc_from_graph(G, cell_labels: pd.DataFrame, qc: np.ndarray):
    """Fig5 direct QC score: total transition mass / class fraction."""
    n = G.shape[0]
    ct = cell_labels["cell_type"].astype(str).values
    f_qc = len(qc) / n
    rows = []
    for t in QC_TARGETS:
        idx = np.where(ct == t)[0]
        f_t = len(idx) / n
        m_qt = float(G[qc][:, idx].sum())
        m_tq = float(G[idx][:, qc].sum())
        e_qt = m_qt / f_t if f_t > 0 else np.nan
        e_tq = m_tq / f_qc if f_qc > 0 else np.nan
        rows.append(dict(target=t, n_target=len(idx),
                         E_qt=e_qt, E_tq=e_tq,
                         ratio=direction_ratio(e_qt, e_tq),
                         status=direction_status(e_qt, e_tq)))
    return pd.DataFrame(rows)


def direct_mem_from_graph(G, ml: dict):
    """Fig5 direct MEM score: per-cell-normalized cluster transition / frac."""
    labels, mask, cats = ml["labels"], ml["mask"], ml["cats"]
    pos, frac = ml["pos"], ml["frac"]
    Gs = sp.csr_matrix(G)[mask][:, mask]
    n = Gs.shape[0]
    codes = ml["codes"]
    rs = np.asarray(Gs.sum(1)).ravel()
    rs[rs == 0] = 1.0
    Gn = sp.diags(1.0 / rs) @ Gs
    C = sp.csr_matrix((np.ones(n, dtype=np.float32),
                       (np.arange(n), codes)), shape=(n, len(cats)))
    M = np.asarray((Gn @ C).toarray(), dtype=np.float64)
    S = sp.csr_matrix((np.ones(n, dtype=np.float32),
                       (codes, np.arange(n))), shape=(len(cats), n))
    Mc = np.asarray(S @ M, dtype=np.float64)
    row = Mc.sum(1, keepdims=True)
    row[row == 0] = 1.0
    Mc = Mc / row
    rows = []
    for k, (g, z1, z2, primary) in enumerate(MEM_EDGES):
        a, b = f"{g}|{z1}", f"{g}|{z2}"
        if a not in pos or b not in pos:
            rows.append(dict(group=g, edge=f"{z1}->{z2}",
                             E_ab=np.nan, E_ba=np.nan, ratio=np.nan,
                             status="not_testable", n_a=0, n_b=0,
                             primary=primary, edge_id=k + 1))
            continue
        i, j = pos[a], pos[b]
        eab, eba = Mc[i, j] / frac[j], Mc[j, i] / frac[i]
        rows.append(dict(group=g, edge=f"{z1}->{z2}",
                         E_ab=eab, E_ba=eba,
                         ratio=direction_ratio(eab, eba),
                         status=direction_status(eab, eba),
                         n_a=int((labels == a).sum()),
                         n_b=int((labels == b).sum()),
                         primary=primary, edge_id=k + 1))
    return pd.DataFrame(rows)


def npz_graph(path: Path) -> sp.csr_matrix:
    z = np.load(path, allow_pickle=True)
    return sp.csr_matrix(
        (z["graph_data"], z["graph_indices"], z["graph_indptr"]),
        shape=tuple(int(x) for x in z["graph_shape"]))


def direct_check_rows(method: str, G, cell_labels: pd.DataFrame, ml: dict,
                      qc_ref: pd.DataFrame, mem_ref: pd.DataFrame,
                      stage: str) -> list[dict]:
    """Per-row reproduction of a method's Fig5 direct QC and MEM18 rows."""
    qc = direct_qc_from_graph(G, cell_labels, np.where(
        np.isin(cell_labels["leiden"].values, QC_CLUSTERS))[0])
    mem = direct_mem_from_graph(G, ml)
    rq = qc_ref[qc_ref.method == method]
    rm = mem_ref[mem_ref.method == method]
    cq = compare_direct_table(qc, rq, "target", ("E_qt", "E_tq"))
    cm = compare_direct_table(mem, rm, ["group", "edge"], ("E_ab", "E_ba"))
    mvc = mem.status.value_counts()
    qvc = qc.status.value_counts()
    q_counts_ok = all(
        int(qvc.get(k, 0)) == int((rq.status == k).sum())
        for k in ("correct", "reverse", "undirected"))
    m_counts_ok = all(
        int(mvc.get(k, 0)) == int((rm.status == k).sum())
        for k in ("correct", "reverse", "undirected"))
    q_ok = (cq["status_mismatch"] == 0 and q_counts_ok
            and cq["max_rel_E"] < 1e-3)
    m_ok = (cm["status_mismatch"] == 0 and m_counts_ok
            and cm["max_rel_E"] < 1e-3)
    return [
        dict(stage=stage, method=method, edge_set="QC",
             check="5 rows = fig5_qc_methods",
             observed=f"{cq['matched']}/{cq['rows']} rows; status "
                      f"C/R/U {int(qvc.get('correct', 0))}/"
                      f"{int(qvc.get('reverse', 0))}/"
                      f"{int(qvc.get('undirected', 0))}",
             max_rel_E=cq["max_rel_E"], pass_=bool(q_ok)),
        dict(stage=stage, method=method, edge_set="MEM18",
             check="18 rows = fig5_mem18_edges",
             observed=f"{cm['matched']}/{cm['rows']} rows; status "
                      f"C/R/U {int(mvc.get('correct', 0))}/"
                      f"{int(mvc.get('reverse', 0))}/"
                      f"{int(mvc.get('undirected', 0))}",
             max_rel_E=cm["max_rel_E"], pass_=bool(m_ok)),
    ]


def compare_direct_table(computed: pd.DataFrame, reference: pd.DataFrame,
                         key: str, e_keys=("E_qt", "E_tq")) -> dict:
    """Per-row status and E agreement with a frozen Fig5 reference table."""
    c = computed.set_index(key)
    r = reference.set_index(key)
    if set(c.index) != set(r.index):
        return dict(rows=0, matched=0, status_mismatch=-1, max_rel_E=np.nan)
    status_bad = int((c.loc[r.index, "status"] != r["status"]).sum())
    rels = []
    for a in e_keys:
        x = c.loc[r.index, a].astype(float).values
        y = r[a].astype(float).values
        den = np.maximum(np.abs(y), 1e-12)
        rels.append(float(np.max(np.abs(x - y) / den)))
    return dict(rows=len(r), matched=len(r) - status_bad,
                status_mismatch=status_bad,
                max_rel_E=float(np.max(rels)))
