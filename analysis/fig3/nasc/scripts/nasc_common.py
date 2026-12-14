"""Shared utilities for the NASC-seq2 Fig. 3 velocity analysis.

NASC-seq2 convention used throughout this analysis:

* new RNA  -> ``unspliced``
* old RNA  -> ``spliced``
* total RNA = new RNA + old RNA -> ``counts`` (and ``X`` of the built input)

The canonical denoising object is read-only.  Every count matrix in this
analysis is rebuilt from the raw NASC-seq2 new/old tables and mapped to
mouse GENCODE protein-coding symbols with the loader used by
``analysis/denoising_preprocess/scripts/common.py``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

PROJECT = Path(__file__).resolve().parents[1]
PAPER = PROJECT.parents[2]
REPO = PAPER

DENOISING_SCRIPTS = PAPER / "analysis/denoising_preprocess/scripts"
if str(DENOISING_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(DENOISING_SCRIPTS))

try:  # the preprocessing module is only needed to rebuild raw inputs
    from common import GTF, load_gencode  # noqa: E402
except ModuleNotFoundError:  # plotting from frozen tables
    GTF = None

    def load_gencode(*args, **kwargs):
        raise RuntimeError(
            "load_gencode requires analysis/denoising_preprocess/scripts")

CANONICAL_H5AD = (
    PAPER / "analysis/denoising_preprocess/results/processed/nasc.h5ad"
)
# Canonical cluster object.  Since 2026-11-17 this is the Fig. 3 object built
# by fig1/scripts/01_build_cluster8.py: it carries the exact30 graph, the
# Fig. 3 UMAP, cluster8 (Leiden 0.55 -> majority map -> renumber) and the
# reference 0-7 leiden8 labels used by build_nasc_input().
CLUSTER_H5AD = PAPER / "analysis/fig1/results/processed/nasc_leiden8.h5ad"
HVG_CSV = PAPER / "analysis/denoising_preprocess/results/universe/nasc_hvg3000.csv"
RAW_DIR = REPO / "download/NASC-seq2/data_tables/fibroblast_kinetics"
NEW_CSV = RAW_DIR / "newrna.csv.bz2"
OLD_CSV = RAW_DIR / "oldrna.csv.bz2"

RESULTS = PROJECT / "results"
TABLES = RESULTS / "tables"
FIGURES = PROJECT / "figures"
LOGS = PROJECT / "logs"
for _p in (RESULTS, TABLES, FIGURES, LOGS):
    _p.mkdir(parents=True, exist_ok=True)

CLUSTERS = [f"C{i}" for i in range(8)]
SEED = 0
N_BOOT = 1000
N_NULL = 100

MODULES = {
    "cycling": [
        "Mki67", "Top2a", "Cdk1", "Ccnb1", "Pclaf", "Birc5", "Cdc20",
        "Tk1", "Pbk", "Ube2c", "Ccna2", "Tyms",
    ],
    "tendon": ["Spp1", "Prg4", "Htra1", "Anxa8", "Edil3", "Gja1", "Scx"],
    "secretory": [
        "Saa3", "Ccl2", "Cxcl1", "Ccl7", "Cxcl5", "Ankrd1", "F3", "Thbs1",
        "Ccn2", "Timp3",
    ],
    "myo": ["Acta2", "Tagln", "Myh11", "Cnn1", "Myl9", "Actg2"],
    "pericyte": ["Dkk3", "Csrp2", "Podnl1", "Itga11", "Adgrf5", "Glipr1"],
    "fibro": [
        "Efemp2", "Sned1", "Sfrp2", "Ccl11", "Postn", "Col1a1", "Dcn",
        "Lum",
    ],
}

# Seurat cc.genes.updated.2019 (human symbols), converted to mouse title case
# and intersected with the canonical mouse gene names at run time.
CC_S_HUMAN = [
    "MCM5", "PCNA", "TYMS", "FEN1", "MCM7", "MCM4", "RRM1", "UNG", "GINS2",
    "MCM6", "CDCA7", "DTL", "PRIM1", "UHRF1", "CENPU", "HELLS", "RFC2",
    "POLR1B", "NASP", "RAD51AP1", "GMNN", "WDR76", "SLBP", "CCNE2", "UBR7",
    "POLD3", "MSH2", "ATAD2", "RAD51", "RRM2", "CDC45", "CDC6", "EXO1",
    "TIPIN", "DSCC1", "BLM", "CASP8AP2", "USP1", "CLSPN", "POLA1", "CHAF1B",
    "MRPL36", "E2F8",
]
CC_G2M_HUMAN = [
    "HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TPX2", "TOP2A", "NDC80",
    "CKS2", "NUF2", "CKS1B", "MKI67", "TMPO", "CENPF", "TACC3", "PIMREG",
    "SMC4", "CCNB2", "CKAP2L", "CKAP2", "AURKB", "BUB1", "KIF11", "ANP32E",
    "TUBB4B", "GTSE1", "KIF20B", "HJURP", "CDCA3", "JPT1", "CDC20", "TTK",
    "CDC25C", "KIF2C", "RANGAP1", "NCAPD2", "DLGAP5", "CDCA2", "CDCA8",
    "ECT2", "KIF23", "HMMR", "AURKA", "PSRC1", "ANLN", "LBR", "CKAP5",
    "CENPE", "CTCF", "NEK2", "G2E3", "GAS2L3", "CBX5", "CENPA",
]


def mouse_cc_genes(var_names):
    """Return mouse S/G2M gene lists intersected with ``var_names``."""
    present = set(map(str, var_names))

    def convert(genes):
        out = []
        for g in genes:
            mg = g[:1].upper() + g[1:].lower()
            if mg in present and mg not in out:
                out.append(mg)
        return out

    return convert(CC_S_HUMAN), convert(CC_G2M_HUMAN)


def log(msg: str) -> None:
    print(msg, flush=True)


def _map_raw_ids(raw_ids, canonical_genes):
    """Map versioned Ensembl IDs to canonical symbols (first occurrence).

    Returns
    -------
    rows : ndarray[int]
        Raw row positions aligned with ``canonical_genes``.
    stats : dict
        Mapping counters.
    """
    info = load_gencode(GTF["mouse"])
    raw_ids = np.asarray(raw_ids, dtype=str)
    if len(np.unique(raw_ids)) != len(raw_ids):
        raise ValueError("duplicated raw Ensembl gene IDs")

    mapped = np.empty(len(raw_ids), dtype=object)
    mapped[:] = ""
    for i, gene_id in enumerate(raw_ids):
        symbol = info.pc_id2sym.get(gene_id)
        if symbol is None:
            symbol = info.pc_id2sym_unversioned.get(gene_id.split(".")[0])
        if symbol is not None:
            mapped[i] = symbol
    symbols = np.asarray(mapped, dtype=str)
    pc_mask = symbols != ""

    pc_symbols = symbols[pc_mask]
    pc_rows = np.flatnonzero(pc_mask)
    duplicated = pd.Index(pc_symbols).duplicated(keep="first")
    dedup_symbols = pc_symbols[~duplicated]
    dedup_rows = pc_rows[~duplicated]

    pos = pd.Series(np.arange(dedup_symbols.size), index=dedup_symbols)
    canonical_genes = np.asarray(canonical_genes, dtype=str)
    missing = [g for g in canonical_genes if g not in pos.index]
    if missing:
        raise ValueError(
            f"{len(missing)} canonical genes do not map to protein-coding "
            f"symbols; first: {missing[:10]}")
    rows = dedup_rows[pos.loc[canonical_genes].to_numpy()]

    stats = {
        "genes_raw": int(len(raw_ids)),
        "genes_protein_coding": int(pc_mask.sum()),
        "genes_duplicate_symbols_removed": int(duplicated.sum()),
        "genes_protein_coding_dedup": int(dedup_symbols.size),
        "genes_canonical_requested": int(canonical_genes.size),
        "genes_canonical_mapped_unique": int(np.unique(rows).size),
    }
    if np.unique(rows).size != canonical_genes.size:
        raise ValueError("canonical gene mapping is not one-to-one")
    return rows, stats


def build_nasc_input(verbose=True):
    """Rebuild the exact Fig. 3 input from the raw new/old RNA tables.

    Returns
    -------
    adata : AnnData
        cells x genes, ``X`` = total raw counts (CSR float32), layers
        ``counts``/``spliced`` (old RNA)/``unspliced`` (new RNA), canonical
        obs/var names, canonical full-gene ``library_size``, and the
        ``cluster8``/``leiden8`` annotations.
    stats : dict
        Build provenance and the exact-match assertions.
    """
    import anndata as ad
    import scipy.sparse as sp

    if verbose:
        log(f"Reading canonical object {CANONICAL_H5AD}")
    canon = ad.read_h5ad(CANONICAL_H5AD, backed="r")
    canonical_obs = np.asarray(canon.obs_names, dtype=str)
    canonical_var = np.asarray(canon.var_names, dtype=str)
    canonical_lib = np.asarray(canon.obs["library_size"], dtype=np.float64)

    if verbose:
        log(f"Reading raw NASC-seq2 new RNA {NEW_CSV}")
    new = pd.read_csv(NEW_CSV, index_col=0).astype(np.float32)
    if verbose:
        log(f"Reading raw NASC-seq2 old RNA {OLD_CSV}")
    old = pd.read_csv(OLD_CSV, index_col=0).astype(np.float32)
    if not new.index.equals(old.index):
        raise ValueError("NASC new/old RNA gene indices differ")
    if not new.columns.equals(old.columns):
        raise ValueError("NASC new/old RNA cell columns differ")

    raw_cells = np.asarray(new.columns, dtype=str)
    missing_cells = [c for c in canonical_obs if c not in set(raw_cells)]
    if missing_cells:
        raise ValueError(
            f"{len(missing_cells)} canonical cells are absent from raw data; "
            f"first: {missing_cells[:10]}")
    if len(np.unique(raw_cells)) != len(raw_cells):
        raise ValueError("duplicated raw cell names")

    rows, map_stats = _map_raw_ids(new.index, canonical_var)
    new_sub = new.iloc[rows].loc[:, canonical_obs].copy()
    old_sub = old.iloc[rows].loc[:, canonical_obs].copy()
    new_sub.index = canonical_var
    old_sub.index = canonical_var
    del new, old

    total = new_sub.add(old_sub).astype(np.float32)
    counts = sp.csr_matrix(np.asarray(total.values.T, dtype=np.float32))
    spliced = sp.csr_matrix(np.asarray(old_sub.values.T, dtype=np.float32))
    unspliced = sp.csr_matrix(np.asarray(new_sub.values.T, dtype=np.float32))
    del total, new_sub, old_sub

    # Exact-match assertion against the canonical raw counts.
    canon_counts = canon.layers["counts"]
    if sp.issparse(canon_counts):
        canon_counts = canon_counts.tocsr()
    else:
        canon_counts = sp.csr_matrix(np.asarray(canon_counts))
    if counts.shape != canon_counts.shape:
        raise AssertionError(
            f"rebuilt shape {counts.shape} != canonical {canon_counts.shape}")
    diff = counts - canon_counts
    max_abs = float(np.abs(diff.data).max()) if diff.nnz else 0.0
    nnz_equal = int(counts.nnz) == int(canon_counts.nnz)
    sum_equal = float(counts.sum(dtype=np.float64)) == float(
        canon_counts.sum(dtype=np.float64))
    if verbose:
        log(f"Exact-match check: max|diff|={max_abs:g}, "
            f"nnz {counts.nnz} vs {canon_counts.nnz}, "
            f"sum {counts.sum():.6f} vs {canon_counts.sum():.6f}")
    if max_abs != 0.0 or not nnz_equal or not sum_equal:
        raise AssertionError(
            "rebuilt new+old counts do not exactly match canonical counts: "
            f"max|diff|={max_abs:g}, nnz_equal={nnz_equal}, "
            f"sum_equal={sum_equal}")

    # Cell-level consistency: the canonical library size is the full-gene
    # total over the retained 14,642 genes.
    rebuilt_lib = np.asarray(counts.sum(axis=1, dtype=np.float64)).ravel()
    lib_max_abs = float(np.abs(rebuilt_lib - canonical_lib).max())

    clu = ad.read_h5ad(CLUSTER_H5AD, backed="r")
    clu = clu.to_memory()
    if not np.array_equal(np.asarray(clu.obs_names, dtype=str), canonical_obs):
        raise ValueError("cluster object cells do not match canonical cells")
    cluster8 = np.asarray(clu.obs["cluster8"].astype(str), dtype=str)
    leiden8 = np.asarray(clu.obs["leiden8"].astype(str), dtype=str)
    del clu

    obs = pd.DataFrame(index=pd.Index(canonical_obs, name=None))
    obs["library_size"] = canonical_lib
    obs["cluster8"] = pd.Categorical(cluster8, categories=CLUSTERS, ordered=True)
    obs["leiden8"] = pd.Categorical(
        leiden8, categories=[str(i) for i in range(8)], ordered=True)
    var = pd.DataFrame(index=pd.Index(canonical_var, name=None))
    adata = ad.AnnData(X=counts.copy(), obs=obs, var=var)
    adata.layers["counts"] = counts
    adata.layers["spliced"] = spliced
    adata.layers["unspliced"] = unspliced
    adata.uns["nasc_convention"] = (
        "new RNA = unspliced; old RNA = spliced; total = new + old")

    stats = {
        "canonical_object": str(CANONICAL_H5AD),
        "cluster_object": str(CLUSTER_H5AD),
        "raw_new_csv": str(NEW_CSV),
        "raw_old_csv": str(OLD_CSV),
        "gencode_gtf": str(GTF["mouse"]),
        "n_cells_raw": int(len(raw_cells)),
        "n_cells_canonical": int(canonical_obs.size),
        "n_cells_rebuilt": int(counts.shape[0]),
        "n_genes_canonical": int(canonical_var.size),
        "n_genes_rebuilt": int(counts.shape[1]),
        "mapping": map_stats,
        "match_canonical_counts": {
            "max_abs_diff": max_abs,
            "nnz_rebuilt": int(counts.nnz),
            "nnz_canonical": int(canon_counts.nnz),
            "nnz_equal": bool(nnz_equal),
            "sum_rebuilt": float(counts.sum(dtype=np.float64)),
            "sum_canonical": float(canon_counts.sum(dtype=np.float64)),
            "sum_equal": bool(sum_equal),
            "library_size_max_abs_diff": lib_max_abs,
        },
        "n_new_rna_counts": float(unspliced.sum(dtype=np.float64)),
        "n_old_rna_counts": float(spliced.sum(dtype=np.float64)),
        "n_total_counts": float(counts.sum(dtype=np.float64)),
        "cluster_sizes": {
            c: int((cluster8 == c).sum()) for c in CLUSTERS
        },
        "library_size": {
            "median_full_gene": float(np.median(canonical_lib)),
            "min_full_gene": float(canonical_lib.min()),
            "max_full_gene": float(canonical_lib.max()),
        },
        "convention": "new RNA = unspliced; old RNA = spliced; total = new + old",
    }
    if lib_max_abs > 1e-6:
        raise AssertionError(
            "canonical library_size is not the full-gene rebuilt total: "
            f"max|diff|={lib_max_abs:g}")
    if verbose:
        log(f"Built {adata.n_obs} cells x {adata.n_vars} genes; "
            f"total counts {stats['n_total_counts']:.0f}")
    return adata, stats


# ---------------------------------------------------------------------------
# Transition matrix and evaluation
# ---------------------------------------------------------------------------
def transition_matrix(velocity, ms, neighbors, clusters, cluster_names=CLUSTERS,
                      return_targets=False, return_stats=False):
    """Cluster transition matrix from velocity-to-neighbour cosine.

    For cell ``i`` choose the neighbour ``j`` with the largest positive
    ``cos(velocity_i, Ms_j - Ms_i)``.  Counts are tallied at the cluster
    level and row-normalised.

    Parameters
    ----------
    velocity : (n_cells, n_genes) float
        Velocity restricted to the selected velocity genes.
    ms : (n_cells, n_genes) float
        Smoothed spliced moments on the same genes.
    neighbors : (n_cells, k) int
        Exact kNN indices (self excluded).
    clusters : (n_cells,) str
        Cluster labels.
    """
    velocity = np.asarray(velocity, dtype=np.float32)
    ms = np.asarray(ms, dtype=np.float32)
    neighbors = np.asarray(neighbors, dtype=np.int64)
    clusters = np.asarray(clusters, dtype=str)
    n, k = neighbors.shape
    if velocity.shape[0] != n or ms.shape[0] != n:
        raise ValueError("velocity/ms/neighbors have inconsistent n_cells")
    if velocity.shape[1] != ms.shape[1]:
        raise ValueError(
            f"velocity has {velocity.shape[1]} genes, ms has "
            f"{ms.shape[1]}; they must be aligned")

    v_norm = np.linalg.norm(velocity, axis=1)
    safe_v = np.where(v_norm > 0, v_norm, 1.0).astype(np.float32)
    v_unit = velocity / safe_v[:, None]

    n = velocity.shape[0]
    cos = np.zeros((n, k), dtype=np.float32)
    chunk = 512
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        delta = ms[neighbors[start:stop]] - ms[start:stop, None, :]
        d_norm = np.linalg.norm(delta, axis=2)
        dot = np.einsum("bg,bkg->bk", v_unit[start:stop], delta,
                        optimize=True)
        denom = np.where(d_norm > 0, d_norm, np.float32(1.0))
        cos[start:stop] = dot / denom
    cos[v_norm <= 0] = 0.0
    cos[~np.isfinite(cos)] = 0.0

    best = np.argmax(cos, axis=1)
    best_cos = cos[np.arange(n), best]
    valid = best_cos > 0
    target = np.full(n, -1, dtype=np.int64)
    target[valid] = neighbors[np.arange(n)[valid], best[valid]]

    clu_to_idx = {c: i for i, c in enumerate(cluster_names)}
    src_idx = np.array([clu_to_idx[c] for c in clusters], dtype=np.int64)
    dst_idx = np.full(n, -1, dtype=np.int64)
    dst_idx[valid] = src_idx[target[valid]]
    tally = np.zeros((len(cluster_names), len(cluster_names)), dtype=np.float64)
    for a, b in zip(src_idx[valid], dst_idx[valid]):
        tally[a, b] += 1.0
    row = tally.sum(axis=1, keepdims=True)
    M = np.divide(tally, row, out=np.zeros_like(tally), where=row > 0)

    out = [M]
    if return_targets:
        out.append(target)
    if return_stats:
        out_stats = {
            "n_cells": int(n),
            "n_valid_targets": int(valid.sum()),
            "valid_fraction": float(valid.mean()),
            "tally_counts": tally.astype(int).tolist(),
            "row_totals": row.ravel().astype(int).tolist(),
            "max_cos": best_cos,
        }
        out.append(out_stats)
    if len(out) == 1:
        return out[0]
    return tuple(out)


def enrichment(M, cluster_counts):
    """E_ab = M_ab / fraction_b."""
    counts = np.asarray(cluster_counts, dtype=np.float64)
    frac = counts / counts.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        E = M / frac[None, :]
    return E


def edge_status(E, a, b, names=CLUSTERS):
    """Directed call for a pair (a, b)."""
    i, j = names.index(a), names.index(b)
    e_ab, e_ba = float(E[i, j]), float(E[j, i])
    lo = min(e_ab, e_ba)
    ratio = max(e_ab, e_ba) / lo if lo > 0 else float("inf")
    directed = (ratio >= 1.3) and (max(e_ab, e_ba) >= 1.0)
    preferred = a if e_ab > e_ba else (b if e_ba > e_ab else "tie")
    return {
        "edge": f"{a}->{b}",
        "E_ab": e_ab,
        "E_ba": e_ba,
        "ratio": float(ratio),
        "max_E": float(max(e_ab, e_ba)),
        "directed": bool(directed),
        "preferred_direction": f"{a}->{b}" if preferred == a else (
            f"{b}->{a}" if preferred == b else "tie"),
    }


def module_scores(counts, library_size, var_names, modules=MODULES):
    """CP10K log1p expression, per-gene z-score, mean over module genes."""
    import scipy.sparse as sp

    counts = counts.tocsr() if sp.issparse(counts) else sp.csr_matrix(counts)
    lib = np.asarray(library_size, dtype=np.float64)
    scale = np.divide(1e4, lib, out=np.zeros_like(lib), where=lib > 0)
    norm = counts.multiply(scale[:, None]).tocsr()
    if norm.nnz:
        norm.data = np.log1p(norm.data)
    dense = np.asarray(norm.toarray(), dtype=np.float64)
    var_names = np.asarray(var_names, dtype=str)
    gene_pos = {g: i for i, g in enumerate(var_names)}

    mean = dense.mean(axis=0)
    sd = dense.std(axis=0, ddof=1)
    sd = np.where(sd > 0, sd, 1.0)
    z = (dense - mean[None, :]) / sd[None, :]

    scores = {}
    used = {}
    for name, genes in modules.items():
        idx = [gene_pos[g] for g in genes if g in gene_pos]
        used[name] = [g for g in genes if g in gene_pos]
        scores[name] = z[:, idx].mean(axis=1) if idx else np.zeros(dense.shape[0])
    return scores, used


def bootstrap_mean_ci(values, n_boot=N_BOOT, seed=SEED, alpha=0.05):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "n": 0,
                "frac_positive": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.quantile(means, alpha / 2)),
        "ci_high": float(np.quantile(means, 1 - alpha / 2)),
        "n": int(values.size),
        "frac_positive": float((values > 0).mean()),
    }


def write_json(path, obj):
    def convert(x):
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x))

    path = Path(path)
    path.write_text(json.dumps(obj, indent=2, default=convert) + "\n")
    return path
