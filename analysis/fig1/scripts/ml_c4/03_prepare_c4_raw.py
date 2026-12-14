"""Prepare raw C4 new/old RNA tables for the authors' ML pipeline.

C4 is the canonical Fig. 3 cluster ``obs['cluster8'] == 'C4'`` (1,336 cells)
that replaces the reference cycling C3 in the Fig. 1 f/g ML comparison.  Only
barcodes are read from the canonical Fig. 3 object; the raw tables come from
``download/NASC-seq2/data_tables/fibroblast_kinetics``.

Gene universe for the rerun (same rule as the cycling-cluster preparation):
  * the authors' pooled fit is estimable, and
  * the gene is detected in 1%-99% of the C4 cells (the lookup needs
    0 < detected fraction < 1).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

FIG1 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FIG1 / "scripts"))
import common as C  # noqa: E402

WORK_ML = FIG1 / "results/work_ml_c4"
CLUSTER = "C4"

LOOKUP_OK = ("Lookup_successful__if_false_then_ML_is_likely_to_produce_"
             "nonsense_output")


def c4_barcodes():
    a = ad.read_h5ad(C.SOURCE_H5AD, backed="r")
    cl = a.obs["cluster8"].astype(str)
    cells = a.obs_names[cl.values == CLUSTER].astype(str).tolist()
    a.file.close()
    if not cells:
        raise RuntimeError(f"No {CLUSTER} cells found in {C.SOURCE_H5AD}")
    return cells


def pooled_estimable(xlsx: pd.DataFrame) -> pd.DataFrame:
    d = xlsx.set_index("Gene_ID")
    ok = (
        d["ML_no_error"].astype(bool)
        & d[LOOKUP_OK].astype(bool)
        & np.isfinite(d[["Final_ML_kon", "Final_ML_koff", "Final_ML_ksyn"]]).all(1)
        & (d[["Final_ML_kon", "Final_ML_koff", "Final_ML_ksyn"]] > 0).all(1)
        & np.isfinite(d["kd_degradationrate"]) & (d["kd_degradationrate"] > 0)
        & np.isfinite(d["ML_derived_burst_frequency_per_hour"])
        & (d["ML_derived_burst_frequency_per_hour"] > 0)
        & np.isfinite(d["ML_derived_burst_size"])
        & (d["ML_derived_burst_size"] > 0)
    )
    return d.loc[ok].copy()


def main():
    t0 = time.time()
    WORK_ML.mkdir(parents=True, exist_ok=True)
    cells = c4_barcodes()
    C.log(f"{CLUSTER} barcodes: {len(cells)}")
    (WORK_ML / "c4_barcodes.txt").write_text("\n".join(cells) + "\n")

    for kind, path in [("new", C.NEWRNA_CSV), ("old", C.OLDRNA_CSV)]:
        C.log(f"Reading {path} ...")
        df = pd.read_csv(path, index_col=0)
        C.log(f"  raw {kind}: {df.shape} ({time.time()-t0:.1f}s)")
        missing = [c for c in cells if c not in df.columns]
        if missing:
            raise RuntimeError(f"{len(missing)} {CLUSTER} barcodes missing in {kind}")
        sub = df[cells].astype(np.int32)
        out = WORK_ML / f"c4_{kind}rna.csv"
        sub.to_csv(out)
        C.log(f"  wrote {out} shape={sub.shape}")
        if kind == "new":
            new = sub
        del df, sub

    pooled = pooled_estimable(pd.read_excel(C.POOLED_XLSX))
    C.log(f"Pooled estimable genes: {len(pooled)}")
    pooled.to_csv(WORK_ML / "pooled_estimable.csv")

    det = (new > 0).mean(axis=1)
    keep = det.index.isin(pooled.index) & (det > 0.01) & (det < 1.0)
    genes = det.index[keep]
    C.log(f"Selected for {CLUSTER} lookup/ML: {len(genes)}")
    WORK_ML.joinpath("c4_ml_input.csv").unlink(missing_ok=True)
    new.loc[genes].to_csv(WORK_ML / "c4_ml_input.csv")
    pd.DataFrame({"gene_id": genes,
                  "c4_detect_frac": det.loc[genes].values}
                 ).to_csv(WORK_ML / "c4_ml_gene_universe.csv", index=False)
    C.log(f"Done ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
