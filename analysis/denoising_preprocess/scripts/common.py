"""Shared paths, raw-data readers and small helpers.

This project starts from the raw count files described in
``data/MANIFEST.csv``.

All readers return a :class:`RawDataset` with a cells x genes sparse count
matrix and the raw gene identifiers.  Gene mapping to GENCODE
``protein_coding`` and every downstream QC step live in ``filter.py`` so the
same rule is applied to all four datasets exactly once.
"""
from __future__ import annotations

import gzip
import hashlib
import os
import re
import sys
from dataclasses import dataclass, field
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parents[1]
DATA_ROOT = Path(os.environ.get("BURSTKIN_DATA", REPO))

GTF = {
    "mouse": DATA_ROOT / "database/gencode/gencode.vM38.basic.annotation.gtf.gz",
    "human": DATA_ROOT / "database/gencode/refdata-cellranger-GRCh38_gencode44/genes/genes.gtf.gz",
}

RAW_PATHS = {
    "nasc": {
        "new": DATA_ROOT / "download/NASC-seq2/data_tables/fibroblast_kinetics/newrna.csv.bz2",
        "old": DATA_ROOT / "download/NASC-seq2/data_tables/fibroblast_kinetics/oldrna.csv.bz2",
    },
    "e14": {
        "matrix": DATA_ROOT / "rawdata/e14/GSM4017119_E14_mESCs_matrix.mtx.gz",
        "genes": DATA_ROOT / "rawdata/e14/GSM4017119_E14_mESCs_genes.tsv.gz",
    },
    "pbmc": {
        "h5": DATA_ROOT / "download/10k_PBMC_3p_Chromium_X_intron/10k_PBMC_3p_Chromium_X_intron_filtered_feature_bc_matrix.h5",
    },
    "pancreas": {
        "h5ad": DATA_ROOT / "download/scvelo/endocrinogenesis_day15.h5ad",
    },
}

RESULTS = PROJECT / "results"
PROCESSED = RESULTS / "processed"
QC_DIR = RESULTS / "qc"
UNIVERSE = RESULTS / "universe"
LOGS = PROJECT / "logs"
DATA_DIR = PROJECT / "data"

DATASETS = ["nasc", "e14", "pbmc", "pancreas"]

MT_PREFIX = {"mouse": "mt-", "human": "MT-"}


@dataclass
class RawDataset:
    """A raw count matrix plus provenance.

    Attributes
    ----------
    name : str
        Dataset key.
    species : {"mouse", "human"}
        Species used to pick the GENCODE annotation and the MT prefix.
    counts : scipy.sparse.csr_matrix
        Cells x genes raw counts.
    gene_ids : ndarray of str
        Raw gene identifiers, aligned with ``counts`` columns.  Either gene
        symbols or Ensembl gene IDs (``id_type``).
    id_type : {"symbol", "ensembl"}
        Type of ``gene_ids``.
    obs_names : ndarray of str
        Cell names, aligned with ``counts`` rows.
    notes : list of str
        Provenance / caveats recorded in the QC table.
    """

    name: str
    species: str
    counts: sp.csr_matrix
    gene_ids: np.ndarray
    id_type: str
    obs_names: np.ndarray
    notes: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# GENCODE annotation
# ---------------------------------------------------------------------------
@dataclass
class GencodeInfo:
    """Protein-coding gene lookup for one GENCODE annotation."""

    pc_id2sym: Dict[str, str]      # versioned Ensembl gene ID -> symbol
    pc_id2sym_unversioned: Dict[str, str]
    pc_symbols: set                # all protein-coding symbols
    id2sym_any: Dict[str, str]     # any biotype, versioned (for mapping QC)


_GENCODE_CACHE: Dict[Path, GencodeInfo] = {}
_ATTR_ID = re.compile(r'gene_id "([^"]+)"')
_ATTR_TYPE = re.compile(r'gene_type "([^"]+)"')
_ATTR_NAME = re.compile(r'gene_name "([^"]+)"')


def load_gencode(path: Path) -> GencodeInfo:
    """Parse GENCODE ``gene`` records (cached in-process).

    Captures protein-coding Ensembl IDs -> symbols, unversioned IDs -> symbols
    and the set of all protein-coding symbols.
    """
    path = Path(path)
    if path in _GENCODE_CACHE:
        return _GENCODE_CACHE[path]

    pc_id2sym: Dict[str, str] = {}
    pc_id2sym_unv: Dict[str, str] = {}
    pc_symbols: set = set()
    id2sym_any: Dict[str, str] = {}

    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[2] != "gene":
                continue
            attrs = fields[8]
            gene_id = _ATTR_ID.search(attrs)
            gene_name = _ATTR_NAME.search(attrs)
            if gene_id is None or gene_name is None:
                continue
            gene_id = gene_id.group(1)
            symbol = gene_name.group(1)
            id2sym_any[gene_id] = symbol
            gene_type = _ATTR_TYPE.search(attrs)
            if gene_type is None or gene_type.group(1) != "protein_coding":
                continue
            pc_id2sym[gene_id] = symbol
            pc_id2sym_unv[gene_id.split(".")[0]] = symbol
            pc_symbols.add(symbol)

    info = GencodeInfo(
        pc_id2sym=pc_id2sym,
        pc_id2sym_unversioned=pc_id2sym_unv,
        pc_symbols=pc_symbols,
        id2sym_any=id2sym_any,
    )
    _GENCODE_CACHE[path] = info
    return info


# ---------------------------------------------------------------------------
# Raw readers
# ---------------------------------------------------------------------------
def _check_unique(names: np.ndarray, what: str) -> np.ndarray:
    names = np.asarray(names, dtype=str)
    if len(np.unique(names)) != len(names):
        raise ValueError(f"duplicated {what} encountered in raw input")
    return names


def read_nasc() -> RawDataset:
    """NASC-seq2 mouse fibroblast tables: total = new RNA + old RNA.

    Rows are versioned Ensembl gene IDs, columns are cell barcodes.
    """
    paths = RAW_PATHS["nasc"]
    # ``dtype=`` cannot be used here: pandas applies it to the index column as
    # well, and the index holds Ensembl IDs.  Read as float64 and downcast.
    new = pd.read_csv(paths["new"], index_col=0).astype(np.float32)
    old = pd.read_csv(paths["old"], index_col=0).astype(np.float32)
    if not new.index.equals(old.index):
        raise ValueError("NASC new/old RNA gene indices differ")
    if not new.columns.equals(old.columns):
        raise ValueError("NASC new/old RNA cell columns differ")

    total = new.add(old).astype(np.float32)
    counts = sp.csr_matrix(np.asarray(total.values.T, dtype=np.float32))
    gene_ids = total.index.to_numpy(dtype=str)
    obs_names = _check_unique(total.columns.to_numpy(dtype=str), "cell names")

    notes = [
        "total counts = newrna + oldrna",
        "mitochondrial genes are absent from the NASC-seq2 tables",
    ]
    return RawDataset(
        name="nasc",
        species="mouse",
        counts=counts,
        gene_ids=gene_ids,
        id_type="ensembl",
        obs_names=obs_names,
        notes=notes,
    )


def read_e14() -> RawDataset:
    """E14 mESC (GSE135352 / GSM4017119) mtx + genes.tsv."""
    paths = RAW_PATHS["e14"]
    matrix = scipy.io.mmread(paths["matrix"])
    counts = sp.csr_matrix(matrix.T, dtype=np.float32)
    genes = pd.read_csv(paths["genes"], sep="\t", header=None,
                        names=["gene_id", "symbol"], dtype=str)
    if genes.shape[0] != counts.shape[1]:
        raise ValueError("E14 genes.tsv and matrix gene counts differ")
    gene_ids = genes["symbol"].to_numpy(dtype=str)
    obs_names = np.asarray([f"E14_cell_{i}" for i in range(counts.shape[0])],
                           dtype=str)
    return RawDataset(
        name="e14",
        species="mouse",
        counts=counts,
        gene_ids=gene_ids,
        id_type="symbol",
        obs_names=obs_names,
        notes=["mtx stores genes x cells; transposed to cells x genes"],
    )


def read_pbmc() -> RawDataset:
    """10k PBMC 3' Chromium X intron-inclusive filtered feature matrix."""
    from burstkin.data import read_cellranger_h5

    adata = read_cellranger_h5(str(RAW_PATHS["pbmc"]["h5"]))
    counts = sp.csr_matrix(adata.X, dtype=np.float32)
    gene_ids = np.asarray(adata.var_names, dtype=str)
    obs_names = _check_unique(np.asarray(adata.obs_names, dtype=str), "cell names")
    return RawDataset(
        name="pbmc",
        species="human",
        counts=counts,
        gene_ids=gene_ids,
        id_type="symbol",
        obs_names=obs_names,
        notes=["Cell Ranger filtered_feature_bc_matrix.h5 (intron mode)"],
    )


def read_pancreas() -> RawDataset:
    """scVelo mouse pancreas E15.5 endocrinogenesis; total = spliced + unspliced."""
    import anndata as ad

    adata = ad.read_h5ad(RAW_PATHS["pancreas"]["h5ad"])
    counts = sp.csr_matrix(
        adata.layers["spliced"] + adata.layers["unspliced"], dtype=np.float32)
    gene_ids = np.asarray(adata.var_names, dtype=str)
    obs_names = _check_unique(np.asarray(adata.obs_names, dtype=str), "cell names")
    return RawDataset(
        name="pancreas",
        species="mouse",
        counts=counts,
        gene_ids=gene_ids,
        id_type="symbol",
        obs_names=obs_names,
        notes=["total counts = layers['spliced'] + layers['unspliced']"],
    )


READERS = {
    "nasc": read_nasc,
    "e14": read_e14,
    "pbmc": read_pbmc,
    "pancreas": read_pancreas,
}


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
_MANIFEST_FILES = [
    ("nasc", "newrna", "download/NASC-seq2/data_tables/fibroblast_kinetics/newrna.csv.bz2", "raw"),
    ("nasc", "oldrna", "download/NASC-seq2/data_tables/fibroblast_kinetics/oldrna.csv.bz2", "raw"),
    ("e14", "matrix", "rawdata/e14/GSM4017119_E14_mESCs_matrix.mtx.gz", "raw"),
    ("e14", "genes", "rawdata/e14/GSM4017119_E14_mESCs_genes.tsv.gz", "raw"),
    ("pbmc", "h5", "download/10k_PBMC_3p_Chromium_X_intron/10k_PBMC_3p_Chromium_X_intron_filtered_feature_bc_matrix.h5", "raw"),
    ("pancreas", "h5ad", "download/scvelo/endocrinogenesis_day15.h5ad", "raw"),
    ("mouse", "gtf", "database/gencode/gencode.vM38.basic.annotation.gtf.gz", "annotation"),
    ("human", "gtf", "database/gencode/refdata-cellranger-GRCh38_gencode44/genes/genes.gtf.gz", "annotation"),
]


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(output: Optional[Path] = None) -> pd.DataFrame:
    """Write ``data/MANIFEST.csv`` with path, size and sha256 of every input."""
    output = output or (DATA_DIR / "MANIFEST.csv")
    rows = []
    for dataset, role, rel_path, kind in _MANIFEST_FILES:
        path = DATA_ROOT / rel_path
        if not path.exists():
            rows.append({
                "dataset": dataset,
                "role": role,
                "path": rel_path,
                "bytes": np.nan,
                "sha256": "",
                "status": "missing",
            })
            continue
        rows.append({
            "dataset": dataset,
            "role": role,
            "path": rel_path,
            "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
            "status": "ok",
        })
    frame = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame


# ---------------------------------------------------------------------------
# QC and logging helpers
# ---------------------------------------------------------------------------
def write_qc(qc: Dict[str, object], path: Optional[Path] = None) -> Path:
    """Write a one-row per-dataset QC CSV."""
    dataset = str(qc["dataset"])
    path = path or (QC_DIR / f"{dataset}_qc.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([qc]).to_csv(path, index=False)
    return path


class _Tee:
    """Duplicate text written to stdout into a log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


@contextmanager
def tee_stdout(path: Path):
    """Mirror stdout to ``path`` for the duration of the context."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        with redirect_stdout(_Tee(sys.stdout, handle)):
            yield


def ensure_dirs() -> None:
    for directory in (PROCESSED, QC_DIR, UNIVERSE, LOGS, DATA_DIR):
        directory.mkdir(parents=True, exist_ok=True)
