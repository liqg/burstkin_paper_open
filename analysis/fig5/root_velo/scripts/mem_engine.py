"""Local numerical engine for the root velocity reproduction.

Self-contained implementation of the frozen root MEM conventions, so the
downstream evaluation scripts depend only on this file plus ``burstkin``:

* scVelo moments: per-layer per-cell normalisation to the layer median,
  then ``connectivities @ layer``;
* NB2D mean/variance: ``ne = r * b * lib / ts * ratio``,
  ``var = ne + ne^2 / r``;
* velocity field ``v = (Mu - ne) / sqrt(var + 1)`` with 0.5 kNN smoothing;
* r2/gamma gate (r2 > 0.01, gamma > 0.01, detected in both layers);
* exact scVelo cosine velocity graph on the two-hop kNN graph;
* cluster transition matrix, MEM edge score and direction rule
  (E = M / cluster_fraction; directed iff ``max(E) >= 1.0`` and
  ``max(E)/min(E) >= 1.3``);
* field coherence.

All functions operate on an AnnData carrying raw ``spliced`` and
``unspliced`` layers.  No file paths, cached results or external analysis
directories are referenced.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from numba import njit, prange
from scipy.sparse import csr_matrix, diags

FIELD_SMOOTH_W = 0.5
MIN_R2 = 0.01
MIN_GAMMA = 0.01
EPS = 1e-10


# ---------------------------------------------------------------------------
# moments
# ---------------------------------------------------------------------------
def moments_smoother(conn):
    """scVelo ``get_connectivities``: binarise, add self, row-normalise."""
    C = (conn.tocsr() > 0).astype(np.float32)
    C.setdiag(1.0)
    rs = np.asarray(C.sum(1)).ravel()
    rs[rs == 0] = 1.0
    return diags(1.0 / rs) @ C


def layer_totals(adata):
    st = np.asarray(adata.layers["spliced"].sum(1)).ravel().astype(np.float64)
    ut = np.asarray(adata.layers["unspliced"].sum(1)).ravel().astype(
        np.float64)
    return st, ut


def moments_for_genes(adata, cols, conn):
    """Return (Ms, Mu) for gene columns ``cols`` (scVelo moment convention)."""
    st, ut = layer_totals(adata)
    sfn = np.median(st) / np.where(st > 0, st, 1.0)
    ufn = np.median(ut) / np.where(ut > 0, ut, 1.0)
    S = adata.layers["spliced"][:, cols].astype(np.float32)
    U = adata.layers["unspliced"][:, cols].astype(np.float32)
    W = moments_smoother(conn)
    Ms = np.asarray((W @ S.multiply(sfn[:, None])).todense(),
                    dtype=np.float32)
    Mu = np.asarray((W @ U.multiply(ufn[:, None])).todense(),
                    dtype=np.float32)
    return Ms, Mu


# ---------------------------------------------------------------------------
# velocity field
# ---------------------------------------------------------------------------
def nb2_ne_var(r, b, lib, ratio, ts):
    r = np.asarray(r, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    # NB2D: mean = r * b * lib / ts; var = mean + mean^2 / r
    ne = r * b * (lib[:, None] / ts) * ratio[None, :]
    var = ne + ne ** 2 / (r + EPS)
    return ne, var


def velocity_from_ne_var(Mu, ne, var, smooth_w=FIELD_SMOOTH_W, conn=None):
    v = (np.asarray(Mu, dtype=np.float64)
         - np.asarray(ne, dtype=np.float64)) / np.sqrt(
             np.asarray(var, dtype=np.float64) + 1.0)
    v = np.nan_to_num(v, nan=0.0).astype(np.float32)
    if smooth_w > 0 and conn is not None:
        v = smooth_field(v, conn, w=smooth_w)
    return v


def smooth_field(v, conn, w=0.5):
    if w <= 0:
        return v.astype(np.float32)
    conn = conn.tocsr()
    deg = np.asarray(conn.sum(1)).ravel()
    deg[deg == 0] = 1.0
    nbr = np.asarray(conn @ v, dtype=np.float64) / deg[:, None]
    return (w * v + (1.0 - w) * nbr).astype(np.float32)


def arm_velocity(adata, params, genes_mask, conn, ts, lib,
                 model_family, smooth_w=FIELD_SMOOTH_W, return_ne=False,
                 param_cols=None):
    """Compute the smoothed velocity field for a gene subset.

    Parameters
    ----------
    params : dict with ``r`` and ``b`` arrays (columns follow ``param_cols``)
    genes_mask : bool array over ``adata.var``
    """
    if model_family != "NB2":
        raise ValueError(f"unsupported model_family {model_family!r}")
    cols = np.where(genes_mask)[0]
    pc = (np.arange(len(cols)) if param_cols is None
          else np.asarray(param_cols, dtype=int))
    Ms, Mu = moments_for_genes(adata, cols, conn)
    ratio = Mu.sum(0) / (Mu + Ms + EPS).sum(0)
    ne, var = nb2_ne_var(params["r"][:, pc], params["b"][:, pc],
                         lib, ratio, ts)
    V = velocity_from_ne_var(Mu, ne, var, smooth_w=smooth_w, conn=conn)
    out = dict(V=V, Ms=Ms, Mu=Mu, ratio=ratio,
               ne=ne.astype(np.float32), var=var.astype(np.float32))
    if return_ne:
        out["pon"] = None
    return out


# ---------------------------------------------------------------------------
# ratio-free gate
# ---------------------------------------------------------------------------
def gate(adata, params, model_family, cand_cols, hvg_mask, det_s,
         det_u, ribo, lib, ts, min_r2=MIN_R2, min_gamma=MIN_GAMMA,
         max_genes=700, param_cols=None):
    """Select genes by the r2/gamma gate, optionally capped by ``max_genes``.

    ``cand_cols`` are adata gene columns; ``param_cols`` are the matching
    columns in the prediction arrays (default: same order).
    """
    if model_family != "NB2":
        raise ValueError(f"unsupported model_family {model_family!r}")
    cols = np.asarray(cand_cols, dtype=int)
    pc = (np.arange(len(cols)) if param_cols is None
          else np.asarray(param_cols, dtype=int))
    Ms, Mu = moments_for_genes(adata, cols, adata.obsp["connectivities"])
    ratio = Mu.sum(0) / (Mu + Ms + EPS).sum(0)
    ne, var = nb2_ne_var(params["r"][:, pc], params["b"][:, pc],
                         lib, ratio, ts)
    v = (Mu - ne) / np.sqrt(var + 1.0)
    v = np.nan_to_num(v, nan=0.0).astype(np.float32)

    ss_tot = ((Mu - Mu.mean(axis=0)) ** 2).sum(axis=0) + EPS
    ss_res = ((Mu - ne) ** 2).sum(axis=0)
    r2 = 1.0 - ss_res / ss_tot
    uns_n = Mu / (Mu.sum(axis=1, keepdims=True) + EPS)
    spl_n = Ms / (Ms.sum(axis=1, keepdims=True) + EPS)
    gamma = ((spl_n * uns_n).sum(axis=0)
             / ((spl_n * spl_n).sum(axis=0) + EPS))
    std = np.nanstd(v, axis=0)

    base = (hvg_mask[cols] & det_s[cols] & det_u[cols]
            & (r2 > min_r2) & (gamma > min_gamma) & ~ribo[cols])
    mask = base.copy()
    std_masked = std.copy()
    std_masked[~mask] = -1.0
    if mask.sum() > max_genes:
        cand = np.where(mask)[0]
        keep = cand[np.argsort(std_masked[cand])[::-1][:max_genes]]
        mask = np.zeros(len(cols), dtype=bool)
        mask[keep] = True
    selected = np.zeros(adata.n_vars, dtype=bool)
    selected[cols[mask]] = True
    return dict(selected=selected, base=selected, cols=cols, r2=r2,
                gamma=gamma, ratio=ratio, std=std, v=v, mask=mask)


# ---------------------------------------------------------------------------
# velocity graph (exact scVelo cosine on the two-hop graph)
# ---------------------------------------------------------------------------
def indices_from_dist(dist):
    import importlib
    vg = importlib.import_module("scvelo.tools.velocity_graph")
    ind, _ = vg.get_indices(dist.copy(), n_neighbors=None,
                            mode_neighbors="distances")
    return np.asarray(ind, dtype=np.int32)


def twohop_from_indices(idx):
    n, k = idx.shape
    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    A = csr_matrix((np.ones(n * k, dtype=np.float32),
                    (rows, idx.ravel())), shape=(n, n))
    A.data[:] = 1.0
    A.sum_duplicates()
    I = sp.identity(n, dtype=np.float32, format="csr")
    B = (A + I) @ (A + I)
    B.data[:] = 1.0
    B.eliminate_zeros()
    return B.tocsr()


@njit(parallel=True, fastmath=True, cache=False)
def _graph_cosines(Ms, V, indptr, cols, sqrt_transform):
    n, g = Ms.shape
    npair = len(cols)
    vals = np.zeros(npair, dtype=np.float32)
    for i in prange(n):
        vi = np.empty(g, dtype=np.float32)
        if sqrt_transform:
            for k in range(g):
                x = V[i, k]
                vi[k] = np.sqrt(abs(x)) * np.sign(x)
        else:
            for k in range(g):
                vi[k] = V[i, k]
        m = 0.0
        for k in range(g):
            m += vi[k]
        m /= g
        vn = 0.0
        for k in range(g):
            vi[k] -= m
            vn += vi[k] * vi[k]
        vn = np.sqrt(vn)
        if vn == 0.0:
            continue
        for p in range(indptr[i], indptr[i + 1]):
            j = cols[p]
            sd = 0.0
            ss = 0.0
            dot = 0.0
            for k in range(g):
                if sqrt_transform:
                    d = Ms[j, k] - Ms[i, k]
                    d = np.sqrt(abs(d)) * np.sign(d)
                else:
                    d = Ms[j, k] - Ms[i, k]
                sd += d
                ss += d * d
                dot += d * vi[k]
            mean = sd / g
            var = ss - g * mean * mean
            if var <= 0.0:
                continue
            c = dot / (np.sqrt(var) * vn)
            if c > 0.0:
                vals[p] = c if c < 1.0 else 1.0
    return vals


def velocity_graph(V, Ms, twohop, sqrt_transform=False):
    n = V.shape[0]
    vals = _graph_cosines(np.ascontiguousarray(Ms, dtype=np.float32),
                          np.ascontiguousarray(V, dtype=np.float32),
                          twohop.indptr.astype(np.int64),
                          twohop.indices.astype(np.int64),
                          bool(sqrt_transform))
    G = csr_matrix((vals, twohop.indices.copy(), twohop.indptr.copy()),
                   shape=(n, n))
    G.eliminate_zeros()
    rowsum = np.asarray(G.sum(1)).ravel()
    return G, rowsum


def cluster_matrix(G, labels, categories):
    """Aggregate a cell-cell velocity graph to a cluster transition matrix."""
    n = G.shape[0]
    cat_pos = {c: i for i, c in enumerate(categories)}
    codes = np.array([cat_pos[c] for c in labels], dtype=int)
    rowsum = np.asarray(G.sum(1)).ravel()
    rs = np.where(rowsum > 0, rowsum, 1.0)
    # per-source-cell normalisation then sum to target clusters
    Gn = diags(1.0 / rs) @ G
    C = csr_matrix((np.ones(n, dtype=np.float32), (np.arange(n), codes)),
                   shape=(n, len(categories)))
    M = np.asarray((Gn @ C).toarray(), dtype=np.float64)   # cells x clusters
    # aggregate over source clusters
    S = csr_matrix((np.ones(n, dtype=np.float32), (codes, np.arange(n))),
                   shape=(len(categories), n))
    Mc = np.asarray((S @ M), dtype=np.float64)             # clusters x clusters
    row = Mc.sum(1, keepdims=True)
    row[row == 0] = 1.0
    return Mc / row


def cluster_fractions(labels, categories):
    counts = np.array([np.sum(labels == c) for c in categories], dtype=float)
    return counts / counts.sum()


# ---------------------------------------------------------------------------
# edge metrics
# ---------------------------------------------------------------------------
def status_e(eab, eba, rule=1.3):
    hi, lo = max(eab, eba), min(eab, eba)
    ratio = hi / lo if lo > 0 else (np.inf if hi > 0 else np.nan)
    directed = bool(hi > 0 and np.isfinite(ratio) and ratio >= rule
                    and hi >= 1.0)
    if not directed:
        return "undirected", ratio
    return ("correct" if eab >= eba else "reverse"), ratio


def coherence(V, conn):
    """Mean cosine between z-scored velocity and its kNN-mean direction."""
    V = np.nan_to_num(V).astype(np.float64)
    deg = np.asarray(conn.sum(1)).ravel()
    deg[deg == 0] = 1.0
    W = conn.multiply(1.0 / deg)
    z = (V - V.mean(0)) / (V.std(0) + 1e-10)
    zs = W @ z
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-10)
    zsn = zs / (np.linalg.norm(zs, axis=1, keepdims=True) + 1e-10)
    return float(np.mean((zn * zsn).sum(1)))
