#!/usr/bin/env python3
"""Compute CBDir for the official scVelo 2000-HVG runs on five datasets.

The official run saved ``velocity_umap`` and ``x_umap`` but not the 30-NN
indices, which CBDir needs.  The preprocessing in ``build_adata`` is fully
deterministic, so rebuilding it reproduces the same cells, UMAP and 30-NN
graph.  We verify UMAP identity before using the rebuilt graph.

CBDir definition is copied from
the official-protocol evaluation (``benchmark``).

Outputs:
    tables/cbdir_<mode>.csv        per-dataset CBDir
    tables/cbdir_all.csv           all modes stacked
    tables/cbdir_comparison.csv    official vs benchmark scVelo
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_official_scvelo import RAW, TRUTH, RES, TAB, log, build_adata

BASE = Path(__file__).resolve().parents[2]
BENCH_CBDIR = (BASE / "analysis/benchmark/tables/"
               "final/cbdir_by_dataset.csv")


def cbdir_edges(x_umap, v_emb, knn, clusters, truth_edges):
    vn = np.linalg.norm(v_emb, axis=1)
    scores = {}
    for u, t in truth_edges:
        sel = np.where(clusters == u)[0]
        vals = []
        for i in sel:
            if vn[i] <= 0:
                continue
            nb = knn[i]
            nb = nb[clusters[nb] == t]
            if len(nb) == 0:
                continue
            delta = x_umap[nb] - x_umap[i]
            dn = np.linalg.norm(delta, axis=1)
            ok = dn > 0
            if not ok.any():
                continue
            cos = (delta[ok] @ v_emb[i]) / (dn[ok] * vn[i])
            vals.append(float(cos.mean()))
        scores[(u, t)] = float(np.mean(vals)) if vals else np.nan
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(RAW))
    ap.add_argument("--modes", nargs="+",
                    default=["deterministic", "stochastic", "dynamical"])
    args = ap.parse_args()

    truth = pd.read_csv(TRUTH)
    rows = []
    for ds in args.datasets:
        a = build_adata(ds)
        # scanpy >=1.10 no longer stores `uns['neighbors']['indices']`;
        # the kNN set lives in the sparse `obsp['distances']` graph.
        knn_sp = a.obsp["distances"].tocsr()
        # scanpy 1.11 stores n_neighbors - 1 non-self neighbors per row.
        knn = [np.asarray(knn_sp.indices[knn_sp.indptr[i]:knn_sp.indptr[i + 1]],
                          dtype=np.int64) for i in range(a.n_obs)]
        xu_rebuilt = np.asarray(a.obsm["X_umap"], dtype=np.float32)
        clusters_a = a.obs["clusters"].astype(str).values

        d = truth[(truth["dataset"] == ds) & (truth["in_primary"] == True)]
        edges = [(str(r.source), str(r.target))
                 for r in d.itertuples(index=False)]

        for mode in args.modes:
            npz = np.load(RES / f"{ds}_{mode}.npz", allow_pickle=True)
            xu = npz["x_umap"]
            v_emb = npz["velocity_umap"]
            clusters = npz["clusters"].astype(str)
            drift = float(np.abs(xu_rebuilt - xu).max())
            if len(clusters) != len(knn) or not np.array_equal(
                    clusters, clusters_a):
                raise SystemExit(f"{ds}: cell order mismatch")
            if drift > 1e-3:
                raise SystemExit(f"{ds}: UMAP drift {drift:.3e}")
            scores = cbdir_edges(xu, v_emb, knn, clusters, edges)
            vals = [v for v in scores.values() if np.isfinite(v)]
            rows.append(dict(
                dataset=ds, method=f"scVelo_official_{mode}",
                CBDir=float(np.mean(vals)) if vals else np.nan,
                n_edges_evaluable=len(vals), n_edges=len(scores),
            ))
            log(f"{ds:14s} {mode:14s} CBDir="
                f"{rows[-1]['CBDir']:+.4f} ({len(vals)}/{len(scores)} edges; "
                f"UMAP drift {drift:.1e})")
        del a

    out = pd.DataFrame(rows)
    out.to_csv(TAB / "cbdir_all.csv", index=False)

    # comparison with the current official-protocol scVelo CBDir table
    bench = pd.read_csv(BENCH_CBDIR)
    bench = bench.melt(id_vars="dataset", var_name="method",
                       value_name="CBDir")
    bench_map = {
        "scVelo": "scVelo_protocol_stochastic",
        "scVelo_deterministic": "scVelo_protocol_deterministic",
        "scVelo_dynamical": "scVelo_protocol_dynamical",
    }
    bench = bench[bench["method"].isin(bench_map)].copy()
    bench["method"] = bench["method"].map(bench_map)
    comp = pd.concat([out, bench], ignore_index=True)
    comp = comp.sort_values(["dataset", "method"])
    comp.to_csv(TAB / "cbdir_comparison.csv", index=False)

    print("\n=== per-dataset CBDir ===")
    wide = comp.pivot(index="dataset", columns="method", values="CBDir")
    print(wide.to_string(float_format=lambda x: f"{x:+.3f}"))
    print("\n=== dataset mean ===")
    print(wide.mean().to_string(float_format=lambda x: f"{x:+.3f}"))
    print("\n=== pooled over edges (same edge set, unweighted) ===")
    pooled = out.groupby("method").apply(
        lambda g: np.average(g["CBDir"], weights=g["n_edges_evaluable"]))
    print(pooled.to_string(float_format=lambda x: f"{x:+.3f}"))


if __name__ == "__main__":
    main()
