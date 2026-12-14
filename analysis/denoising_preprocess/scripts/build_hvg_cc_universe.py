#!/usr/bin/env python3
"""Build the final denoising universe: HVG3000 union expressed cell-cycle genes.

Reads the processed NB2D objects and the Seurat cc.genes.updated.2019
reference. No model training is performed.

Outputs:
  results/universe/<dataset>_universe.csv   gene, source, cc_phase
  results/universe/universe_summary.csv     per-dataset counts
"""
from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
PROC = BASE / "results" / "processed"
OUT = BASE / "results" / "universe"
CC_REF = BASE / "data" / "reference" / "cc_genes97_seurat.tsv"
DATASETS = ["nasc", "e14", "pbmc", "pancreas"]


def main() -> None:
    cc = pd.read_csv(CC_REF, sep="\t")
    cc_phase = {str(s).upper(): str(p) for s, p in zip(cc["symbol"], cc["phase"])}

    summary = []
    for ds in DATASETS:
        path = PROC / f"{ds}.h5ad"
        if not path.is_file():
            raise FileNotFoundError(path)
        with h5py.File(path, "r", locking=False) as fh:
            names = np.asarray(fh["var/_index"][:]).astype(str)
            hv = np.asarray(fh["var/highly_variable"][:]).astype(bool)

        # Case-insensitive symbol map handles human (MCM5) vs mouse (Mcm5).
        upper_to_name: dict[str, str] = {}
        for name in names:
            upper_to_name.setdefault(name.upper(), name)

        hv_set = set(names[hv])
        cc_present = [upper_to_name[u] for u in cc_phase if u in upper_to_name]
        missing_cc = [u for u in cc_phase if u not in upper_to_name]
        cc_set = set(cc_present)
        union = [g for g in names if g in hv_set or g in cc_set]

        rows = []
        for g in union:
            in_hvg = g in hv_set
            in_cc = g in cc_set
            if in_hvg and in_cc:
                source = "both"
            elif in_hvg:
                source = "HVG"
            else:
                source = "cc"
            rows.append({
                "gene": g,
                "source": source,
                "cc_phase": cc_phase.get(g.upper(), ""),
            })
        out = pd.DataFrame(rows)
        out.to_csv(OUT / f"{ds}_universe.csv", index=False)

        summary.append({
            "dataset": ds,
            "n_hvg": len(hv_set),
            "n_cc_present": len(cc_present),
            "n_cc_missing": len(missing_cc),
            "n_overlap": len(hv_set & cc_set),
            "n_union": len(union),
            "missing_cc": ";".join(sorted(missing_cc)),
        })
        print(f"{ds}: HVG={len(hv_set)} cc_present={len(cc_present)} "
              f"overlap={len(hv_set & cc_set)} union={len(union)} "
              f"missing_cc={len(missing_cc)}")

    pd.DataFrame(summary).to_csv(OUT / "universe_summary.csv", index=False)
    print(f"wrote {OUT / 'universe_summary.csv'}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    main()
