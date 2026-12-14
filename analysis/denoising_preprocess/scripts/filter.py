"""The single unified denoising-input filter.

Every dataset is mapped to species-matched GENCODE ``protein_coding`` genes,
deduplicated by symbol (first occurrence wins), filtered at the cell level and
then at the gene level.  Nothing is normalised here: ``X`` stays a raw count
matrix.
"""
from __future__ import annotations

import json
import re
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from common import GTF, MT_PREFIX, RawDataset, load_gencode

# Strict ribosomal rule: RPS/RPL/MRPS/MRPL followed immediately by a digit.
RIBOSOMAL_RE = re.compile(r"^(RPS|RPL|MRPS|MRPL)[0-9]", re.IGNORECASE)

# Filter constants (recorded verbatim in ``uns`` and the QC table).
LIB_LOWER_FACTOR = 0.25
LIB_UPPER_FACTOR = 5.0
MIN_GENES = 200
MT_ABS_CAP = 0.10
MT_MEDIAN_FACTOR = 4.0
GENE_DETECT_MIN_FRAC = 0.01
GENE_MEAN_SHARE_MAX = 0.05


def map_to_protein_coding(raw: RawDataset) -> Tuple[sp.csr_matrix, np.ndarray, Dict[str, int]]:
    """Map raw gene identifiers to GENCODE protein-coding symbols.

    Returns the subset count matrix, the deduplicated symbol array (first
    occurrence of each symbol kept) and mapping statistics.
    """
    info = load_gencode(GTF[raw.species])
    raw_ids = np.asarray(raw.gene_ids, dtype=str)

    if raw.id_type == "symbol":
        symbols = raw_ids
        pc_mask = np.asarray([s in info.pc_symbols for s in symbols], dtype=bool)
    elif raw.id_type == "ensembl":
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
    else:
        raise ValueError(f"unknown gene id type: {raw.id_type}")

    stats = {
        "genes_raw": int(len(raw_ids)),
        "genes_protein_coding": int(pc_mask.sum()),
    }

    symbols = symbols[pc_mask]
    counts = raw.counts[:, np.where(pc_mask)[0]].tocsr()

    # Deduplicate symbols keeping the first occurrence.
    duplicated = pd.Index(symbols).duplicated(keep="first")
    stats["genes_duplicate_symbols_removed"] = int(duplicated.sum())
    if duplicated.any():
        symbols = symbols[~duplicated]
        counts = counts[:, np.where(~duplicated)[0]].tocsr()

    stats["genes_protein_coding_dedup"] = int(counts.shape[1])
    return counts, symbols, stats


def unified_filter(raw: RawDataset) -> Tuple[AnnData, Dict[str, object]]:
    """Apply the project-wide cell/gene filter to one raw dataset."""
    counts, symbols, map_stats = map_to_protein_coding(raw)
    n_cells, n_genes = counts.shape

    # ---- Per-cell QC on protein-coding counts ----
    library_size = np.asarray(
        counts.sum(axis=1, dtype=np.float64)).ravel()
    n_genes_per_cell = counts.getnnz(axis=1).astype(np.int64)

    mt_prefix = MT_PREFIX[raw.species]
    is_mt = np.asarray([s.startswith(mt_prefix) for s in symbols], dtype=bool)
    if is_mt.any():
        mt_counts = np.asarray(
            counts[:, np.where(is_mt)[0]].sum(axis=1, dtype=np.float64)).ravel()
    else:
        mt_counts = np.zeros(n_cells, dtype=np.float64)
    mt_pct = np.divide(
        mt_counts, library_size,
        out=np.zeros_like(mt_counts), where=library_size > 0)

    median_library_size = float(np.median(library_size))
    pass_library = ((library_size >= LIB_LOWER_FACTOR * median_library_size)
                    & (library_size <= LIB_UPPER_FACTOR * median_library_size))
    pass_n_genes = n_genes_per_cell >= MIN_GENES
    base_pass = pass_library & pass_n_genes

    # MT filter: skipped when the dataset carries no usable MT signal (this is
    # the case for NASC, which has no MT rows).
    mt_filter_applied = bool(is_mt.any() and mt_counts.sum() > 0 and base_pass.any())
    if mt_filter_applied:
        median_mt_pct = float(np.median(mt_pct[base_pass]))
        mt_threshold = float(min(MT_ABS_CAP, MT_MEDIAN_FACTOR * median_mt_pct))
        pass_mt = mt_pct <= mt_threshold
    else:
        median_mt_pct = float("nan")
        mt_threshold = float("nan")
        pass_mt = np.ones(n_cells, dtype=bool)

    retained = base_pass & pass_mt
    if retained.sum() < 3:
        raise RuntimeError(
            f"{raw.name}: only {int(retained.sum())} cells survive filtering")

    # ---- Gene filter on retained cells ----
    ret_counts = counts[retained]
    ret_lib = library_size[retained]
    n_ret = int(retained.sum())

    detect_frac = ret_counts.getnnz(axis=0) / float(n_ret)
    # mean over cells of counts_gene / library_size
    share_sums = np.asarray(
        ret_counts.T.dot(1.0 / ret_lib), dtype=np.float64).ravel()
    mean_share = share_sums / float(n_ret)

    is_ribosomal = np.asarray(
        [bool(RIBOSOMAL_RE.match(s)) for s in symbols], dtype=bool)
    keep_gene = (
        (~is_mt)
        & (~is_ribosomal)
        & (detect_frac >= GENE_DETECT_MIN_FRAC)
        & (mean_share < GENE_MEAN_SHARE_MAX)
    )
    if keep_gene.sum() < 1:
        raise RuntimeError(f"{raw.name}: no genes survive filtering")

    final_counts = ret_counts[:, np.where(keep_gene)[0]].tocsr().astype(np.float32)
    final_symbols = symbols[keep_gene]
    final_library_size = np.asarray(
        final_counts.sum(axis=1, dtype=np.float64)).ravel()
    final_n_genes = final_counts.getnnz(axis=1).astype(np.int64)

    adata = AnnData(
        X=final_counts,
        obs=pd.DataFrame(index=np.asarray(raw.obs_names)[retained].astype(str)),
        var=pd.DataFrame(index=final_symbols.astype(str)),
    )
    adata.obs["library_size"] = final_library_size
    adata.obs["n_genes"] = final_n_genes
    # MT fraction is measured before MT genes are removed, so it stays a QC
    # quantity rather than being identically zero in the saved object.
    adata.obs["mt_pct"] = mt_pct[retained]

    rule = {
        "gene_mapping": "species-matched GENCODE protein_coding; symbols; "
                        "duplicate symbols keep first occurrence",
        "library_size_bounds": [LIB_LOWER_FACTOR, LIB_UPPER_FACTOR],
        "min_genes": MIN_GENES,
        "mt_rule": "mt_pct <= min(0.10, 4 * median_mt_pct); median over cells "
                   "passing library-size and n_genes filters; skipped when the "
                   "dataset has no MT counts",
        "gene_remove_mt": True,
        "gene_remove_ribosomal": RIBOSOMAL_RE.pattern,
        "gene_detect_min_frac": GENE_DETECT_MIN_FRAC,
        "gene_mean_share_max": GENE_MEAN_SHARE_MAX,
        "normalization": "none (raw counts retained)",
    }
    adata.uns["filter_rule"] = json.dumps(rule, indent=2)
    adata.uns["filter_thresholds"] = {
        "library_size_lower": float(LIB_LOWER_FACTOR * median_library_size),
        "library_size_upper": float(LIB_UPPER_FACTOR * median_library_size),
        "min_genes": int(MIN_GENES),
        "mt_threshold": float(mt_threshold) if mt_filter_applied else -1.0,
        "median_mt_pct": float(median_mt_pct) if mt_filter_applied else -1.0,
        "gene_detect_min_frac": float(GENE_DETECT_MIN_FRAC),
        "gene_mean_share_max": float(GENE_MEAN_SHARE_MAX),
    }
    adata.uns["mt_filter_applied"] = bool(mt_filter_applied)
    adata.uns["protein_coding_gtf"] = str(GTF[raw.species])

    qc: Dict[str, object] = {
        "dataset": raw.name,
        "species": raw.species,
        "status": "filtered",
        "cells_before": int(n_cells),
        "cells_library_pass": int(pass_library.sum()),
        "cells_ngenes_pass": int(pass_n_genes.sum()),
        "cells_base_pass": int(base_pass.sum()),
        "cells_mt_pass": int((base_pass & pass_mt).sum()),
        "cells_after": int(retained.sum()),
        "genes_before": int(map_stats["genes_raw"]),
        "genes_protein_coding_dedup": int(map_stats["genes_protein_coding_dedup"]),
        "genes_duplicate_symbols_removed": int(
            map_stats["genes_duplicate_symbols_removed"]),
        "genes_after": int(keep_gene.sum()),
        "median_library_size_raw": median_library_size,
        "median_library_size_final": float(np.median(final_library_size)),
        "library_size_lower": float(LIB_LOWER_FACTOR * median_library_size),
        "library_size_upper": float(LIB_UPPER_FACTOR * median_library_size),
        "mt_filter_applied": bool(mt_filter_applied),
        "median_mt_pct": float(median_mt_pct),
        "mt_threshold": float(mt_threshold),
        "n_mt_genes": int(is_mt.sum()),
        "n_ribosomal_genes_removed": int((is_ribosomal & (~is_mt)).sum()),
        "gene_detect_min_frac": GENE_DETECT_MIN_FRAC,
        "gene_mean_share_max": GENE_MEAN_SHARE_MAX,
        "notes": "; ".join(raw.notes),
    }
    return adata, qc
