"""Recompute Moran's I on the Fig. 3 canonical exact-30 graph.

Moran's I is cluster-independent but graph-dependent: the same 8,789 cells
and the same log-normalised expression are now weighted by the Fig. 3
BurstKin 200/30 exact-30 connectivities, so the values change with the graph.
Formula (unchanged):

    W   = obsp['connectivities'] (CSR)
    X   = X (log-normalised expression)
    Xc  = X - mean(X, axis=0)
    I_g = (n / sum(W)) * sum(Xc_g * (W @ Xc_g)) / (sum(Xc_g^2) + 1e-12)
    E[I] = -1 / (n - 1)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def main():
    t0 = time.time()
    a = ad.read_h5ad(C.DERIVED_H5AD)
    X = a.X
    if sp.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)
    W = a.obsp["connectivities"].tocsr().astype(np.float32)
    n = X.shape[0]
    s0 = float(W.sum())
    C.log(f"{n} cells x {X.shape[1]} genes | W nnz={W.nnz} | sum(W)={s0:.1f}")

    Xc = X - X.mean(axis=0, keepdims=True)
    WXc = W @ Xc
    num = (Xc * WXc).sum(axis=0)
    den = (Xc * Xc).sum(axis=0) + 1e-12
    moran = (n / s0) * num / den
    expected = -1.0 / (n - 1)

    out = pd.DataFrame({
        "gene": a.var_names.astype(str),
        "moran_i": moran.astype(float),
        "expected_i": np.full(len(moran), expected, dtype=float),
        "graph_source": f"Fig3 exact30 connectivities (nnz {W.nnz})",
    }).sort_values("moran_i", ascending=False).reset_index(drop=True)
    out.to_csv(C.TABLES / "nasc_moran_i.csv", index=False)
    C.log(f"Wrote {C.TABLES / 'nasc_moran_i.csv'}")

    key = ["Mki67", "Zfp420", "Top2a"]
    sub = out[out["gene"].isin(key)].set_index("gene").reindex(key)
    C.log("Example genes:\n" + sub.to_string())
    C.log("Top 15 Moran's I:\n" + out.head(15).to_string(index=False))
    C.log(f"Done ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
