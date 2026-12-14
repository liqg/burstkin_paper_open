"""STEP 1: rebuild the exact NASC-seq2 input and validate it.

Reads the raw new/old RNA tables, maps versioned Ensembl IDs to mouse
GENCODE protein-coding symbols with the denoising-preprocess loader, subsets
to the canonical cells/genes and asserts that new + old equals the canonical
raw count matrix exactly.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nasc_common as C


def main():
    t0 = time.time()
    adata, stats = C.build_nasc_input(verbose=True)

    # Record the canonical HVG list for provenance only.  The modular
    # protocol selects its own 2,000 HVGs for PCA in step 2; it is not compared
    # with this list.
    hvg_csv = np.asarray(C.HVG_CSV.read_text().splitlines()[1:], dtype=str)
    stats["canonical_hvg_csv"] = str(C.HVG_CSV)
    stats["canonical_hvg_csv_n"] = int(hvg_csv.size)
    stats["elapsed_seconds"] = float(time.time() - t0)

    C.write_json(C.RESULTS / "build_stats.json", stats)
    C.log(f"Wrote {C.RESULTS / 'build_stats.json'}")
    C.log(f"Build finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
