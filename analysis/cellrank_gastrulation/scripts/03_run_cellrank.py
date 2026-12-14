#!/usr/bin/env python3
"""Step 03: run CellRank 2.0.7 kernels from the frozen plan.

Run with the isolated environment:
    /tmp/cellrank_env/bin/python scripts/03_run_cellrank.py

Each plan row is one method x arm.  VelocityKernel rows use the frozen call:

    VelocityKernel(adata, xkey="Ms", vkey="velocity",
                   conn_key="connectivities", backward=False)
    compute_transition_matrix(model="deterministic",
                              similarity="correlation",
                              softmax_scale=None)

TopicVelo uses PrecomputedKernel on its native combined transition matrix and
is labelled auxiliary.

Outputs:
  cache/T_<method>_<arm>.npz
  cache/cellrank_run_<method>_<arm>.json
  results/tables/cellrank_run_diagnostics.csv
  logs/03_run_cellrank.log
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

N_JOBS = 16


def load_plan():
    plan = pd.read_csv(C.TAB / "cellrank_plan.csv")
    if len(plan) != 15:
        raise RuntimeError(f"expected 15 kernel rows, got {len(plan)}")
    return plan


def load_derived_hashes():
    m = C.load_json(C.CACHE / "derived_manifest.json")
    out = {k: v.get("sha256") for k, v in m["derived"].items()}
    im = C.load_json(C.CACHE / "input_manifest.json")["hashes"]
    for path, h in im.items():
        out.setdefault(Path(path).name, h)
    return out


def build_adata(row, f):
    import anndata as ad

    cells = f["cells"]
    if row["kernel"] == "PrecomputedKernel":
        a = ad.AnnData(X=sp.csr_matrix((len(cells), 1), dtype=np.float32))
        a.obs_names = pd.Index(cells)
        a.var_names = pd.Index(["TopicVelo"])
    else:
        genes = np.load(row["genes_path"], allow_pickle=True)
        genes = np.array([str(g) for g in genes])
        Ms = np.load(row["ms_path"])
        V = np.load(row["vel_path"])
        conn = sp.load_npz(row["graph_path"]).tocsr()
        if Ms.shape != (len(cells), len(genes)):
            raise RuntimeError(f"{row['method']}/{row['arm']}: Ms shape "
                               f"{Ms.shape} != {(len(cells), len(genes))}")
        if V.shape != Ms.shape:
            raise RuntimeError(f"{row['method']}/{row['arm']}: V shape "
                               f"{V.shape} != Ms shape {Ms.shape}")
        if conn.shape != (len(cells), len(cells)):
            raise RuntimeError(f"{row['method']}/{row['arm']}: graph shape "
                               f"{conn.shape}")
        if not np.isfinite(Ms).all() or not np.isfinite(V).all():
            raise RuntimeError(f"{row['method']}/{row['arm']}: non-finite "
                               "Ms or velocity")
        a = ad.AnnData(X=sp.csr_matrix((len(cells), len(genes)),
                                       dtype=np.float32))
        a.obs_names = pd.Index(cells)
        a.var_names = pd.Index(genes)
        a.layers["Ms"] = np.ascontiguousarray(Ms, dtype=np.float32)
        a.layers["velocity"] = np.ascontiguousarray(V, dtype=np.float32)
        a.obsp["connectivities"] = conn
        a.uns["neighbors"] = {
            "connectivities_key": "connectivities",
            "params": {"n_neighbors": 30, "method": "umap",
                       "metric": "euclidean", "random_state": 0},
        }
    a.obs["celltype"] = pd.Categorical.from_codes(
        f["codes"], f["cats"])
    a.obs["stage"] = pd.Categorical.from_codes(
        pd.Categorical(f["stage"]).codes,
        pd.Categorical(f["stage"]).categories)
    return a


def sval(row, key) -> str:
    """String value from a pandas row, mapping NaN/empty to ''."""
    v = row.get(key, "")
    return v if isinstance(v, str) else ""


def run_one(row, f, hashes):
    import cellrank as cr

    method, arm = row["method"], row["arm"]
    tag = f"{method}_{arm}"
    tpath = C.CACHE / f"T_{tag}.npz"
    jpath = C.CACHE / f"cellrank_run_{tag}.json"
    if tpath.exists() and jpath.exists():
        return C.load_json(jpath), True
    t0 = time.time()
    a = build_adata(row, f)
    n_genes = int(a.n_vars) if row["kernel"] == "VelocityKernel" else 0
    if row["kernel"] == "PrecomputedKernel":
        T_in = sp.load_npz(row["graph_path"]).tocsr()
        graph_nnz = int(T_in.nnz)
        kernel = cr.kernels.PrecomputedKernel(T_in, adata=a)
        kernel.compute_transition_matrix()
        kernel_type = "PrecomputedKernel"
        softmax_scale = None
    else:
        graph_nnz = int(a.obsp["connectivities"].nnz)
        kernel = cr.kernels.VelocityKernel(
            a, xkey="Ms", vkey="velocity",
            conn_key="connectivities", backward=False)
        kernel.compute_transition_matrix(
            model="deterministic", similarity="correlation",
            softmax_scale=None, n_jobs=N_JOBS, show_progress_bar=False)
        kernel_type = "VelocityKernel"
        softmax_scale = kernel.params.get("softmax_scale")
        if softmax_scale is None or not np.isfinite(softmax_scale):
            raise RuntimeError(f"{tag}: invalid softmax_scale")
    T = sp.csr_matrix(kernel.transition_matrix, dtype=np.float32)
    runtime = time.time() - t0
    if T.shape != (len(f["cells"]), len(f["cells"])):
        raise RuntimeError(f"{tag}: T shape {T.shape}")
    if not np.isfinite(T.data).all():
        raise RuntimeError(f"{tag}: non-finite T entries")
    rs = np.asarray(T.sum(1)).ravel()
    rowdev = float(np.abs(rs - 1.0).max())
    zero_rows = int((rs == 0).sum())
    if rowdev > 1e-6:
        raise RuntimeError(f"{tag}: row sums deviate by {rowdev}")
    sp.save_npz(tpath, T)
    n_zero_vel = 0
    if row["kernel"] == "VelocityKernel":
        n_zero_vel = int((np.abs(a.layers["velocity"]).sum(1) == 0).sum())
    meta = dict(
        method=method, arm=arm, kernel=kernel_type,
        cellrank_version=cr.__version__,
        n_cells=int(T.shape[0]), n_genes=n_genes,
        graph_kind=row["graph_kind"],
        graph_defined=bool(row["graph_defined"]),
        graph_proxy=bool(row["graph_proxy"]),
        graph_path=sval(row, "graph_path"),
        graph_sha256=hashes.get(Path(sval(row, "graph_path")).name),
        graph_nnz=graph_nnz,
        ms_path=sval(row, "ms_path"), ms_source=sval(row, "ms_source"),
        ms_defined=bool(row["ms_defined"]),
        ms_sha256=hashes.get(Path(sval(row, "ms_path")).name)
        if sval(row, "ms_path") else None,
        vel_path=sval(row, "vel_path"),
        vel_sha256=hashes.get(Path(sval(row, "vel_path")).name)
        if sval(row, "vel_path") else None,
        genes_path=sval(row, "genes_path"),
        genes_sha256=hashes.get(Path(sval(row, "genes_path")).name)
        if sval(row, "genes_path") else None,
        velocity_source=row["velocity_source"],
        mask_kind=row["mask_kind"],
        transition_nnz=int(T.nnz), zero_rows=zero_rows,
        rowsum_maxdev=rowdev, mean_self_prob=float(T.diagonal().mean()),
        n_zero_velocity_cells=n_zero_vel,
        softmax_scale=(float(softmax_scale) if softmax_scale is not None
                       else None),
        runtime_s=round(runtime, 2), note=sval(row, "note"),
    )
    C.save_json(meta, jpath)
    del a, kernel, T
    gc.collect()
    return meta, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    tee = C.Tee(C.LOG / "03_run_cellrank.log")
    tee("command: /tmp/cellrank_env/bin/python scripts/03_run_cellrank.py")
    hashes = load_derived_hashes()
    f = C.load_field()
    plan = load_plan()
    if args.methods:
        plan = plan[plan.method.isin(args.methods)]
    if args.arms:
        plan = plan[plan.arm.isin(args.arms)]
    if args.force:
        for row in plan.itertuples(index=False):
            for p in [C.CACHE / f"T_{row.method}_{row.arm}.npz",
                      C.CACHE / f"cellrank_run_{row.method}_{row.arm}.json"]:
                if p.exists():
                    p.unlink()
    rows = []
    failures = []
    for _, row in plan.iterrows():
        tag = f"{row.method}_{row.arm}"
        try:
            meta, cached = run_one(row, f, hashes)
            rows.append(meta)
            tee(f"{tag}: {'cached' if cached else 'ran'} "
                f"kernel={meta['kernel']} nnz={meta['transition_nnz']} "
                f"rowdev={meta['rowsum_maxdev']:.2e} "
                f"zero_rows={meta['zero_rows']} "
                f"scale={meta['softmax_scale']} "
                f"runtime={meta['runtime_s']}s")
            pd.DataFrame(rows).to_csv(
                C.TAB / "cellrank_run_diagnostics.csv", index=False)
        except Exception as exc:  # noqa: BLE001 - report exact failure
            import traceback
            failures.append(dict(method=row.method, arm=row.arm,
                                 error=repr(exc),
                                 traceback=traceback.format_exc()))
            tee(f"{tag}: FAILED: {exc!r}")
            tee(traceback.format_exc())
    if failures:
        C.save_json(dict(failures=failures),
                    C.CACHE / "cellrank_failures.json")
        raise RuntimeError(f"{len(failures)} kernel(s) failed")
    diag_path = C.TAB / "cellrank_run_diagnostics.csv"
    new = pd.DataFrame(rows)
    if diag_path.exists():
        old = pd.read_csv(diag_path)
        new = pd.concat([old, new], ignore_index=True)
        new = new.drop_duplicates(subset=["method", "arm"], keep="last")
    order = {f"{m}_{a}": i for i, (m, a) in enumerate(
        zip(load_plan().method, load_plan().arm))}
    new["_order"] = [order.get(f"{m}_{a}", 999)
                     for m, a in zip(new.method, new.arm)]
    new = new.sort_values("_order").drop(columns="_order")
    new.to_csv(diag_path, index=False)
    tee(f"DONE: {len(rows)} kernels")
    tee.close()


if __name__ == "__main__":
    main()
