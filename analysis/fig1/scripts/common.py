"""Shared paths and helpers for Fig. 1 (canonical Fig. 3 eight clusters).

Canonical source (decided 2026-11-17): the Fig. 3 NASC-seq2 object
``fig3/nasc/results/nasc_velo.h5ad`` supplies the exact-30 graph, the new
UMAP and the ``cluster8`` labels (Leiden res=0.55 on the BurstKin 200/30
exact-30 graph, majority-mapped to the reference C0-C7 names and renumbered by
descending cell count).  Fig. 1 reads those arrays unchanged and writes a
slim processed object; no preprocessing, graph or UMAP is recomputed.

The reference object ``fig1/inputs/nasc_source.h5ad`` is kept only as the
frozen source of the old seven-cluster labels and for validation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
PROJ_ROOT = PROJECT.parents[1]              # 

# Single canonical NASC object: counts, NB2D r/b, exact-30 graph, UMAP, cluster8.
SOURCE_H5AD = (
    PROJ_ROOT / "analysis/fig3/nasc/results/nasc_velo.h5ad"
)
CANONICAL_H5AD = SOURCE_H5AD
# Frozen reference source (old seven-cluster labels, old graph/UMAP) for QA only.
REFERENCE_SOURCE_H5AD = PROJECT / "inputs/nasc_source.h5ad"
# Reference 0.70 contingency input (kept for provenance; not used by 01 anymore).
OLD_CONTINGENCY = PROJECT / "inputs/cluster_0.70_contingency.csv"

RAW_DIR = PROJ_ROOT / "download/NASC-seq2/data_tables/fibroblast_kinetics"
ML_DIR = PROJ_ROOT / "download/NASC-seq2/burst_kinetic_parameter_estimation"

NEWRNA_CSV = RAW_DIR / "newrna.csv.bz2"
OLDRNA_CSV = RAW_DIR / "oldrna.csv.bz2"
POOLED_XLSX = RAW_DIR / "mousefibroblasts_kinetic_estimates.xlsx"
LOOKUP_TSV = ML_DIR / "table3prox_2h_7deg0.065.trimmed.tsv"
GTF = PROJ_ROOT / "database/gencode/gencode.vM38.basic.annotation.gtf.gz"

DERIVED_H5AD = PROJECT / "results/processed/nasc_leiden8.h5ad"
TABLES = PROJECT / "results/tables"
WORK = PROJECT / "results/work"
# C4 ML refit (primary e/f comparison); produced 2026-11-17 and read-only.
WORK_ML_C4 = PROJECT / "results/work_ml_c4"
FIGURES = PROJECT / "figures"
LOGS = PROJECT / "logs"
for _p in (TABLES, WORK, FIGURES, LOGS, DERIVED_H5AD.parent):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42
LABELING_TIME_H = 2.0

# Fig. 3 canonical clustering: Leiden res=0.55 on the BurstKin 200/30
# exact-30 graph, majority-mapped to the reference C0-C7 names, then renumbered
# by descending cell count (renumber_by_size.py, 2026-11-17).
LEIDEN_RES = 0.55
EXPECTED_SIZES = {"C0": 2745, "C1": 1488, "C2": 1480, "C3": 1365,
                  "C4": 1336, "C5": 275, "C6": 59, "C7": 41}
# Reference C3 (the cycling cluster of the previous eight-cluster Fig. 1
# object, stored in obs['cluster8_canonical']) is the new canonical C4.
# Nothing maps to canonical C3: new C3 is the reference C0/secretory cluster.
EXPECTED_C4_N = 1336
EXPECTED_REFERENCE_N = 1495
EXPECTED_C4_REFERENCE_OVERLAP = 1309
EXPECTED_GRAPH_NNZ = 398966
EXPECTED_DISTANCES_NNZ = 263670
N_CELLS = 8789
N_GENES = 14642
CLUSTERS = [f"C{i}" for i in range(8)]
CLUSTERING_SOURCE = (
    "Fig3 exact30 graph; Leiden res=0.55 (igraph, n_iterations=2); "
    "majority-mapped to reference C0-C7; renumbered by descending cell count")
UMAP_SOURCE = "Fig3 build_graph UMAP (exact30 graph)"
# Raw Leiden 0.55 clusters composing each final cluster8 label.
LEIDEN055_COMPOSITION = {
    "C0": "0+3", "C1": "4", "C2": "5", "C3": "1",
    "C4": "2", "C5": "7", "C6": "8", "C7": "6",
}
# Majority mapping used by Fig. 3 before renumbering (raw Leiden -> reference).
LEIDEN055_TO_REFERENCE = {
    "0": "C2", "1": "C0", "2": "C3", "3": "C2",
    "4": "C1", "5": "C4", "6": "C7", "7": "C5", "8": "C6",
}
# The Fig. 1 e/f whole-cell comparison uses the cycling cluster.  Under the
# canonical Fig. 3 renumbering that biology is C4; canonical C3 is the
# secretory cluster.  The reference label is stored in
# obs['cluster8_canonical'].
C2_ANALOG = "3"              # provenance note only
C4_LABEL = "C4"
REFERENCE_LABEL = "C3"       # value in obs['cluster8_canonical']

# Clusters shown in the marker heatmap / marker selection.
MARKER_CLUSTERS = ["C0", "C1", "C2", "C3", "C4", "C5"]
EXCLUDED_FROM_MARKERS = ["C6", "C7"]

# Old figure marker panel (order preserved exactly).
HEAT_GENES_OLD = [
    "Six2", "Aqp5", "Angptl7", "Amhr2", "Asb5", "Clu",
    "Wfdc2", "Mboat1", "Sapcd2", "Ptpn22",
    "Myh11", "Adra2a", "Aldh1a3", "Pparg",
    "Ccl11", "Sfrp2", "Serpina3g",
    "Kif11", "Cdk1", "Mki67",
]
FEATURE_GENES = ["Mki67", "Zfp420", "Top2a"]

# Figure 1 c/d gene filters (old definition).
KON_LO, KON_HI = 0.002, 50.0
KOFF_LO, KOFF_HI = 0.25, 500.0
KSYN_LO, KSYN_HI = 1.0, 200.0
BS_MIN = 0.04


def log(msg: str) -> None:
    print(msg, flush=True)


def est_ok(kon, koff, ksyn):
    """Old grid + minimum burst-size filter, element-wise."""
    kon = np.asarray(kon, dtype=float)
    koff = np.asarray(koff, dtype=float)
    ksyn = np.asarray(ksyn, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (
            np.isfinite(kon) & np.isfinite(koff) & np.isfinite(ksyn)
            & (kon > KON_LO) & (kon < KON_HI)
            & (koff > KOFF_LO) & (koff < KOFF_HI)
            & (ksyn > KSYN_LO) & (ksyn < KSYN_HI)
            & (ksyn / koff >= BS_MIN)
        )


def write_tsv(df, path):
    df.to_csv(path, sep="\t", index=False)
    return path


def read_gencode_symbols():
    """Return {versioned Ensembl ID: symbol} and {unversioned: symbol}."""
    import gzip
    import re

    pat_id = re.compile(r'gene_id "([^"]+)"')
    pat_name = re.compile(r'gene_name "([^"]+)"')
    pat_type = re.compile(r'gene_type "([^"]+)"')
    full, base = {}, {}
    with gzip.open(GTF, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] != "gene":
                continue
            mi, mn, mt = pat_id.search(f[8]), pat_name.search(f[8]), pat_type.search(f[8])
            if not (mi and mn and mt) or mt.group(1) != "protein_coding":
                continue
            gid, sym = mi.group(1), mn.group(1)
            full[gid] = sym
            base.setdefault(gid.split(".")[0], sym)
    return full, base
