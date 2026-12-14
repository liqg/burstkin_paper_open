#!/usr/bin/env python3
"""Cell-bootstrap 95% CIs for the 29 putative known Fig4 edges.

The 29 edges are the union of the T1 primary and T2 secondary truth
classes.  The figure no longer distinguishes the two classes; the
``role`` column is retained here only for the supplementary edge table.

The estimator is the same weighted-transition estimator used by
05_candidate_edge_robustness.py.  For every edge the truth orientation comes
from paga54_t1t2_edges.csv; the plotted point estimate is the frozen table
ratio, and the CI is the 2.5-97.5
percentile of the cell-bootstrap log2 ratio shifted so its median
matches that point estimate.

Output: analysis/fig4/validation/tables/known_edge_bootstrap.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

BASE = Path(__file__).resolve().parents[4]
PKG = BASE
FIELD = (PKG / "analysis/edge_protocol/results/"
         "sub300_burstkin_nb2d_exact30_seed0_field.npz")
EDGES = (PKG / "analysis/paga_truth/tables/"
         "paga54_t1t2_edges.csv")
OUT = (PKG / "analysis/fig4/validation/tables/"
       "known_edge_bootstrap.csv")

METHOD = "BurstKin_2935"
N_BOOT = 1000
SEED = 20261120


def load_field():
    z = np.load(FIELD, allow_pickle=True)
    clusters = np.asarray([str(c) for c in z["clusters"]])
    cats = list(pd.Categorical(clusters).categories)
    codes = pd.Categorical(clusters, categories=cats).codes.astype(np.int64)
    pos = {c: i for i, c in enumerate(cats)}
    n = len(codes)
    frac = np.bincount(codes, minlength=len(cats)).astype(np.float64)
    frac /= frac.sum()
    G = sp.csr_matrix(
        (np.asarray(z["graph_data"], dtype=np.float32),
         np.asarray(z["graph_indices"], dtype=np.int32),
         np.asarray(z["graph_indptr"], dtype=np.int64)),
        shape=tuple(int(x) for x in z["graph_shape"]))
    rs = np.asarray(G.sum(1)).ravel()
    valid = rs > 0
    rs[~valid] = 1.0
    C = sp.csr_matrix((np.ones(n, dtype=np.float32),
                       (np.arange(n), codes)),
                      shape=(n, len(cats)))
    P = np.asarray((sp.diags(1.0 / rs) @ G @ C).todense(),
                   dtype=np.float64)
    return cats, codes, pos, frac, P, valid, n


def edge_arrays(codes, P, pos, src, dst, valid):
    i, j = pos[src], pos[dst]
    idx_i = np.flatnonzero((codes == i) & valid)
    idx_j = np.flatnonzero((codes == j) & valid)
    return i, j, idx_i, idx_j, P[idx_i, j], P[idx_j, i]


def ratio_from_weights(w, frac_b, arrays):
    i, j, idx_i, idx_j, p_i_j, p_j_i = arrays
    den_i = w[idx_i].sum()
    den_j = w[idx_j].sum()
    if den_i <= 0 or den_j <= 0 or frac_b[i] <= 0 or frac_b[j] <= 0:
        return np.nan
    m_ab = float(w[idx_i] @ p_i_j / den_i)
    m_ba = float(w[idx_j] @ p_j_i / den_j)
    e_ab = m_ab / frac_b[j]
    e_ba = m_ba / frac_b[i]
    if e_ba <= 0:
        return np.inf
    return e_ab / e_ba


def main():
    cats, codes, pos, frac, P, valid, n = load_field()
    edges = pd.read_csv(EDGES)
    edges = edges[edges["method"] == METHOD].copy()
    if len(edges) != 29:
        raise RuntimeError(f"expected 29 known edges, got {len(edges)}")
    edges = edges.sort_values("edge_id").reset_index(drop=True)

    arrays = {}
    base = {}
    ones = np.ones(n, dtype=np.float64)
    for r in edges.itertuples(index=False):
        eid = int(r.edge_id)
        arrays[eid] = edge_arrays(codes, P, pos, r.truth_src, r.truth_dst,
                                  valid)
        base[eid] = ratio_from_weights(ones, frac, arrays[eid])

    def truth_ratio(r):
        return (r.E_ab / r.E_ba if r.truth_src == r.a
                else r.E_ba / r.E_ab)

    print("edge  role      truth_ratio  field_ratio  rel_diff")
    for r in edges.itertuples(index=False):
        eid = int(r.edge_id)
        tr = truth_ratio(r)
        rel = (base[eid] - tr) / tr
        print(f"{eid:>3}  {r.role:<8}  {tr:11.6f}  {base[eid]:11.6f}"
              f"  {rel:+.2e}")

    rng = np.random.default_rng(SEED)
    draws = {int(e): [] for e in edges["edge_id"]}
    for _ in range(N_BOOT):
        w = rng.multinomial(n, np.full(n, 1.0 / n)).astype(np.float64)
        frac_b = np.bincount(codes, weights=w, minlength=len(cats)) / n
        for r in edges.itertuples(index=False):
            eid = int(r.edge_id)
            draws[eid].append(ratio_from_weights(w, frac_b, arrays[eid]))

    rows = []
    for r in edges.itertuples(index=False):
        eid = int(r.edge_id)
        v = np.asarray(draws[eid], dtype=np.float64)
        v = v[np.isfinite(v) & (v > 0)]
        lv = np.log2(v)
        med = float(np.median(lv))
        raw_lo, raw_hi = np.percentile(lv, [2.5, 97.5])
        tr = truth_ratio(r)
        point = float(np.log2(tr))
        shift = point - med
        lo, hi = raw_lo + shift, raw_hi + shift
        rows.append(dict(
            method=METHOD,
            edge_id=eid,
            a=r.a,
            b=r.b,
            role=r.role,
            truth_src=r.truth_src,
            truth_dst=r.truth_dst,
            point_ratio=float(tr),
            point_log2=point,
            table_maxmin_ratio=float(r.ratio),
            baseline_ratio=base[eid],
            baseline_rel_diff=(base[eid] - float(tr)) / float(tr),
            boot_n=int(v.size),
            boot_median_ratio=float(2 ** med),
            shift_log2=shift,
            log2_ci_raw_lo=float(raw_lo),
            log2_ci_raw_hi=float(raw_hi),
            log2_ci_lo=float(lo),
            log2_ci_hi=float(hi),
            ratio_ci_lo=float(2 ** lo),
            ratio_ci_hi=float(2 ** hi),
            frac_ratio_gt1=float(np.mean(v > 1.0)),
            frac_ratio_ge_1p3=float(np.mean(v >= 1.3)),
            eval_status=r.eval_status,
        ))

    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
