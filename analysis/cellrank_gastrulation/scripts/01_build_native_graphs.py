#!/usr/bin/env python3
"""Step 01: rebuild method-native cell graphs (and native Ms where defined).

Run with the container system Python 3.10 (scVelo 0.3.4 / velocyto 0.17.17),
i.e. the environment that produced the pure-native fields.  No velocity model
is refitted: this script only rebuilds the preprocessing graph and, for
scVelo / UniTVelo / velocyto, the native Ms layer.

Methods and native graph definitions:
  scvelo    scanpy connectivities on 30 PCs / 30 NN of the native 9,697-gene
            filtered, normalized data (shared by the three scVelo modes).
  unitvelo  scanpy connectivities on the native 2,000-HVG PCA (30 PCs, 30 NN).
  cell2fate scanpy connectivities on the native 2,000-gene normalized PCA
            (30 PCs, 30 NN).  Cell2fate defines no cell-cell graph: PROXY.
  velocyto kNN (k=30) in velocyto PCA space (30 PCs), used by
            knn_imputation(pca_space=True).

Every reconstructed gene set is checked against the cached native field gene
set; a mismatch aborts the run.

Outputs (cache/):
  native_scvelo_conn.npz, native_scvelo_Ms.npy, native_scvelo_Ms_genes.npy,
  native_scvelo_knn.npy, native_scvelo_meta.json
  native_unitvelo_conn.npz, native_unitvelo_Ms.npy,
  native_unitvelo_Ms_genes.npy, native_unitvelo_knn.npy,
  native_unitvelo_meta.json
  native_cell2fate_conn.npz, native_cell2fate_knn.npy,
  native_cell2fate_meta.json
  native_velocyto_conn.npz, native_velocyto_Ms.npy,
  native_velocyto_Ms_genes.npy, native_velocyto_knn.npy,
  native_velocyto_meta.json
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_USE_REFERENCE_KERAS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("NUMBA_NUM_THREADS", "16")

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str((HERE.parents[1] / "sub300_native"
                        / "scripts")))
import common as C  # noqa: E402
import native_common as NC  # noqa: E402

N_PCS = 30
N_NEIGHBORS = 30
SEED = 0


def build_base(normalize: bool = False):
    """35,605 x 25,608 AnnData with spliced/unspliced layers."""
    import anndata as ad

    d = NC.load_bp_counts()
    obs = NC.load_obs()
    genes, cells, S, U = d["genes"], d["cells"], d["S"], d["U"]
    a = ad.AnnData(X=sp.csr_matrix((S + U).astype(np.float32)))
    a.obs_names = pd.Index(cells)
    a.var_names = pd.Index(genes)
    a.layers["spliced"] = sp.csr_matrix(S)
    a.layers["unspliced"] = sp.csr_matrix(U)
    cats = NC.celltype_categories(obs)
    a.obs["celltype"] = pd.Categorical.from_codes(
        obs["celltype_code"].values, cats)
    return a


def check_genes(label: str, got, expected) -> None:
    got = np.array([str(g) for g in got])
    expected = np.array([str(g) for g in expected])
    if not np.array_equal(got, expected):
        shared = len(set(got) & set(expected))
        raise RuntimeError(
            f"{label}: reconstructed gene set differs from cached field "
            f"(got {len(got)}, expected {len(expected)}, shared {shared})")


def save_conn(name: str, conn) -> None:
    sp.save_npz(C.CACHE / f"{name}_conn.npz", sp.csr_matrix(conn))


def extract_knn(a, k: int = N_NEIGHBORS) -> np.ndarray:
    """Extract a row-sorted kNN index matrix from scanpy's neighbors."""
    nb = a.uns.get("neighbors", {})
    if "indices" in nb:
        return np.asarray(nb["indices"], dtype=np.int64)[:, :k]
    D = a.obsp.get("distances")
    if D is None:
        raise RuntimeError("no neighbors indices or distances in AnnData")
    D = sp.csr_matrix(D)
    n = D.shape[0]
    out = np.full((n, k), -1, dtype=np.int64)
    for i in range(n):
        lo, hi = D.indptr[i], D.indptr[i + 1]
        idx = D.indices[lo:hi]
        dist = D.data[lo:hi]
        order = np.argsort(dist)
        take = idx[order][:k]
        out[i, :len(take)] = take
    if (out < 0).any():
        raise RuntimeError("fewer than k neighbors for some cells")
    return out


def run_scvelo(tee) -> None:
    import anndata as ad
    import scanpy as sc
    import scvelo as scv

    t0 = time.time()
    tee(f"scVelo {scv.__version__}, scanpy {sc.__version__}, "
        f"anndata {ad.__version__}, numpy {np.__version__}")
    a = build_base()
    n0 = a.n_vars
    scv.pp.filter_genes(a, min_shared_counts=20)
    n1 = a.n_vars
    cached = np.load(C.PN / "cache/scVelo_deterministic_genes.npy",
                     allow_pickle=True)
    check_genes("scVelo", a.var_names, cached)
    tee(f"scVelo native filter: {n0} -> {n1} genes; gene set matches cache")
    scv.pp.normalize_per_cell(a)
    sc.pp.log1p(a)
    sc.pp.pca(a, n_comps=N_PCS, random_state=SEED)
    sc.pp.neighbors(a, n_neighbors=N_NEIGHBORS, n_pcs=N_PCS,
                    random_state=SEED)
    scv.pp.moments(a, n_pcs=N_PCS, n_neighbors=N_NEIGHBORS)
    conn = sp.csr_matrix(a.obsp["connectivities"])
    knn = extract_knn(a)
    Ms = a.layers["Ms"]
    if sp.issparse(Ms):
        Ms = Ms.toarray()
    Ms = np.asarray(Ms, dtype=np.float32)
    if Ms.shape != (a.n_obs, a.n_vars):
        raise RuntimeError(f"scVelo Ms shape {Ms.shape}")
    if not np.isfinite(Ms).all():
        raise RuntimeError("scVelo Ms contains non-finite values")
    save_conn("native_scvelo", conn)
    np.save(C.CACHE / "native_scvelo_Ms.npy", Ms)
    np.save(C.CACHE / "native_scvelo_Ms_genes.npy",
            np.asarray(a.var_names, dtype=str))
    np.save(C.CACHE / "native_scvelo_knn.npy", knn)
    meta = dict(
        method="scVelo", graph="scanpy connectivities on 30 PCs, 30 NN",
        graph_nnz=int(conn.nnz), n_pcs=N_PCS, n_neighbors=N_NEIGHBORS,
        n_cells=int(a.n_obs), n_genes=int(a.n_vars),
        Ms_shape=list(Ms.shape), Ms_source="scv.pp.moments native Ms",
        genes_checked=True, knn_shape=list(knn.shape),
        versions=dict(scvelo=scv.__version__, scanpy=sc.__version__,
                      anndata=ad.__version__, numpy=np.__version__),
        runtime_s=round(time.time() - t0, 1),
    )
    C.save_json(meta, C.CACHE / "native_scvelo_meta.json")
    tee(f"scVelo native graph: conn nnz={conn.nnz}; Ms {Ms.shape}; "
        f"{time.time()-t0:.0f}s")


def run_unitvelo(tee) -> None:
    import anndata as ad
    import scanpy as sc
    import scvelo as scv

    t0 = time.time()
    np.random.seed(42)
    a = build_base()
    n0 = a.n_vars
    scv.pp.filter_genes(a, min_shared_counts=20)
    n1 = a.n_vars
    scv.pp.normalize_per_cell(a)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor="seurat")
    a = a[:, a.var["highly_variable"].values].copy()
    cached = np.load(C.PN / "cache/UniTVelo_genes.npy", allow_pickle=True)
    check_genes("UniTVelo", a.var_names, cached)
    tee(f"UniTVelo native selection: {n0} -> shared>=20: {n1} -> "
        f"{a.n_vars} HVG; gene set matches cache")
    sc.pp.pca(a, n_comps=N_PCS, random_state=SEED)
    sc.pp.neighbors(a, n_neighbors=N_NEIGHBORS, n_pcs=N_PCS,
                    random_state=SEED)
    scv.pp.moments(a, n_pcs=N_PCS, n_neighbors=N_NEIGHBORS)
    conn = sp.csr_matrix(a.obsp["connectivities"])
    knn = extract_knn(a)
    Ms = a.layers["Ms"]
    if sp.issparse(Ms):
        Ms = Ms.toarray()
    Ms = np.asarray(Ms, dtype=np.float32)
    if Ms.shape != (a.n_obs, a.n_vars) or not np.isfinite(Ms).all():
        raise RuntimeError(f"UniTVelo Ms invalid: {Ms.shape}")
    save_conn("native_unitvelo", conn)
    np.save(C.CACHE / "native_unitvelo_Ms.npy", Ms)
    np.save(C.CACHE / "native_unitvelo_Ms_genes.npy",
            np.asarray(a.var_names, dtype=str))
    np.save(C.CACHE / "native_unitvelo_knn.npy", knn)
    meta = dict(
        method="UniTVelo", graph="scanpy connectivities on 2,000-HVG PCA "
        "(30 PCs, 30 NN)", graph_nnz=int(conn.nnz),
        n_pcs=N_PCS, n_neighbors=N_NEIGHBORS,
        n_cells=int(a.n_obs), n_genes=int(a.n_vars),
        Ms_shape=list(Ms.shape), Ms_source="scv.pp.moments native Ms",
        genes_checked=True, knn_shape=list(knn.shape),
        versions=dict(scanpy=sc.__version__, scvelo=scv.__version__,
                      anndata=ad.__version__, numpy=np.__version__),
        runtime_s=round(time.time() - t0, 1),
    )
    C.save_json(meta, C.CACHE / "native_unitvelo_meta.json")
    tee(f"UniTVelo native graph: conn nnz={conn.nnz}; Ms {Ms.shape}; "
        f"{time.time()-t0:.0f}s")


def run_cell2fate(tee) -> None:
    import anndata as ad
    import scanpy as sc
    import scvelo as scv

    t0 = time.time()
    a = build_base()
    n0 = a.n_vars
    scv.pp.filter_genes(a, min_shared_counts=10)
    n1 = a.n_vars
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor="seurat")
    a = a[:, a.var["highly_variable"].values].copy()
    cached = np.load(C.PN / "cache/cell2fate_genes.npy", allow_pickle=True)
    check_genes("cell2fate", a.var_names, cached)
    tee(f"cell2fate native selection: {n0} -> shared>=10: {n1} -> "
        f"{a.n_vars} HVG; gene set matches cache")
    sc.pp.pca(a, n_comps=N_PCS, random_state=SEED)
    sc.pp.neighbors(a, n_neighbors=N_NEIGHBORS, n_pcs=N_PCS,
                    random_state=SEED)
    conn = sp.csr_matrix(a.obsp["connectivities"])
    knn = extract_knn(a)
    save_conn("native_cell2fate", conn)
    np.save(C.CACHE / "native_cell2fate_knn.npy", knn)
    meta = dict(
        method="cell2fate",
        graph="PROXY: scanpy connectivities on the native 2,000-gene "
              "normalized-expression PCA (30 PCs, 30 NN)",
        graph_native_defined=False, graph_nnz=int(conn.nnz),
        n_pcs=N_PCS, n_neighbors=N_NEIGHBORS,
        n_cells=int(a.n_obs), n_genes=int(a.n_vars),
        Ms_source="no method-native Ms; exact-30 Ms used in both arms",
        genes_checked=True, knn_shape=list(knn.shape),
        versions=dict(scanpy=sc.__version__, scvelo=scv.__version__,
                      anndata=ad.__version__, numpy=np.__version__),
        runtime_s=round(time.time() - t0, 1),
    )
    C.save_json(meta, C.CACHE / "native_cell2fate_meta.json")
    tee(f"cell2fate native PROXY graph: conn nnz={conn.nnz}; "
        f"{time.time()-t0:.0f}s")


# ---------------------------------------------------------------------------
# velocyto
# ---------------------------------------------------------------------------
def write_loom(path, S, U, cells, genes, block=1000):
    import h5py

    n_cells, n_genes = S.shape
    Sc, Uc = S.tocsc(), U.tocsc()
    dt = h5py.special_dtype(vlen=str)
    with h5py.File(path, "w") as f:
        ag = f.create_group("attrs")
        ag.create_dataset("LOOM_SPEC_VERSION", data="3.0.0", dtype=dt)
        ag.create_dataset("CreationDate", data=time.strftime("%Y-%m-%d"),
                          dtype=dt)
        dm = f.create_dataset("matrix", shape=(n_genes, n_cells),
                              dtype=np.float32, chunks=None)
        lg = f.create_group("layers")
        dsl = lg.create_dataset("spliced", shape=(n_genes, n_cells),
                                dtype=np.float32, chunks=None)
        dsu = lg.create_dataset("unspliced", shape=(n_genes, n_cells),
                                dtype=np.float32, chunks=None)
        dsa = lg.create_dataset("ambiguous", shape=(n_genes, n_cells),
                                dtype=np.float32, chunks=None)
        f.create_dataset("row_attrs/Gene",
                         data=np.asarray(genes, dtype=object), dtype=dt)
        f.create_dataset("col_attrs/CellID",
                         data=np.asarray(cells, dtype=object), dtype=dt)
        for g0 in range(0, n_genes, block):
            g1 = min(g0 + block, n_genes)
            sb = np.asarray(Sc[:, g0:g1].todense(), dtype=np.float32).T
            ub = np.asarray(Uc[:, g0:g1].todense(), dtype=np.float32).T
            dm[g0:g1, :] = sb
            dsl[g0:g1, :] = sb
            dsu[g0:g1, :] = ub
            dsa[g0:g1, :] = 0.0
        f.flush()


def install_numpy_aliases():
    for alias, value in [("NAN", np.nan), ("NINF", -np.inf), ("PINF", np.inf),
                         ("float", float), ("int", int), ("bool", bool),
                         ("object", object)]:
        if not hasattr(np, alias):
            setattr(np, alias, value)


def run_velocyto(tee) -> None:
    import anndata as ad
    import scanpy as sc
    import velocyto
    from sklearn.neighbors import NearestNeighbors

    t0 = time.time()
    install_numpy_aliases()
    d = NC.load_bp_counts()
    S, U, cells, genes = d["S"], d["U"], d["cells"], d["genes"]
    n_cells, n_genes = S.shape
    cached_genes = np.load(C.PN / "cache/velocyto_genes.npy",
                           allow_pickle=True)
    check_genes("velocyto", genes, cached_genes)
    loom_path = Path("/tmp/cellrank_velocyto_full25608.loom")
    if loom_path.exists():
        loom_path.unlink()
    tee("writing full-universe loom for velocyto PCA ...")
    write_loom(loom_path, S, U, cells, genes)
    tee(f"loom written {loom_path.stat().st_size/1e9:.2f} GB "
        f"({time.time()-t0:.0f}s)")
    del S, U
    from velocyto import VelocytoLoom

    vl = VelocytoLoom(str(loom_path))
    tee(f"VelocytoLoom loaded S={vl.S.shape} U={vl.U.shape}")
    vl.normalize(which="both")
    vl.perform_PCA(which="S_norm", n_components=N_PCS)
    pcs = np.asarray(vl.pcs)
    if pcs.shape[0] != n_cells or pcs.shape[1] != N_PCS:
        raise RuntimeError(f"unexpected velocyto PCA shape {pcs.shape}")
    tee(f"velocyto PCA {pcs.shape}")
    nn = NearestNeighbors(n_neighbors=N_NEIGHBORS, metric="euclidean",
                          n_jobs=16).fit(pcs)
    knn = np.asarray(nn.kneighbors(pcs, return_distance=False),
                     dtype=np.int64)
    vl.knn_imputation(k=N_NEIGHBORS, pca_space=True)
    tee(f"knn_imputation k={N_NEIGHBORS}")
    Ms_full = vl.Sx_sz
    if sp.issparse(Ms_full):
        Ms_full = Ms_full.toarray()
    Ms_full = np.asarray(Ms_full, dtype=np.float32)
    if Ms_full.shape[0] == n_genes and Ms_full.shape[1] == n_cells:
        Ms_full = Ms_full.T
    if Ms_full.shape != (n_cells, n_genes):
        raise RuntimeError(f"unexpected velocyto Sx_sz shape {Ms_full.shape}")
    mask = np.load(C.PN / "cache/velocyto_mask.npy").astype(bool)
    Ms = np.ascontiguousarray(Ms_full[:, mask], dtype=np.float32)
    if not np.isfinite(Ms).all():
        raise RuntimeError("velocyto native Ms contains non-finite values")
    conn = C.sym_union_graph(knn)
    save_conn("native_velocyto", conn)
    np.save(C.CACHE / "native_velocyto_Ms.npy", Ms)
    np.save(C.CACHE / "native_velocyto_Ms_genes.npy",
            np.asarray(genes, dtype=str)[mask])
    np.save(C.CACHE / "native_velocyto_knn.npy", knn)
    meta = dict(
        method="velocyto",
        graph="kNN k=30 in velocyto PCA space (30 PCs), symmetric binary "
              "union + self",
        graph_nnz=int(conn.nnz), n_pcs=N_PCS, n_neighbors=N_NEIGHBORS,
        n_cells=int(n_cells), n_genes_field=int(n_genes),
        n_mask_genes=int(mask.sum()), Ms_shape=list(Ms.shape),
        Ms_source="native Sx_sz (which_S_for_pred), mask genes",
        genes_checked=True, knn_shape=list(knn.shape),
        versions=dict(velocyto=velocyto.__version__,
                      numpy=np.__version__, scanpy=sc.__version__,
                      anndata=ad.__version__),
        runtime_s=round(time.time() - t0, 1),
    )
    C.save_json(meta, C.CACHE / "native_velocyto_meta.json")
    tee(f"velocyto native graph: conn nnz={conn.nnz}; "
        f"Ms {Ms.shape}; {time.time()-t0:.0f}s")
    try:
        loom_path.unlink()
        tee(f"removed {loom_path}")
    except OSError as exc:
        tee(f"could not remove loom: {exc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True,
                    choices=["scvelo", "unitvelo", "velocyto", "cell2fate"])
    args = ap.parse_args()
    tee = C.Tee(C.LOG / f"01_build_native_{args.method}.log")
    tee(f"command: python3 scripts/01_build_native_graphs.py "
        f"--method {args.method}")
    tee(f"python {sys.version.split()[0]}")
    try:
        {"scvelo": run_scvelo, "unitvelo": run_unitvelo,
         "velocyto": run_velocyto, "cell2fate": run_cell2fate}[
            args.method](tee)
    except Exception:
        import traceback
        tee("FAILED:\n" + traceback.format_exc())
        raise
    tee("DONE")
    tee.close()


if __name__ == "__main__":
    main()
