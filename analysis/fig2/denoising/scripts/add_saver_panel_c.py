#!/usr/bin/env python3
"""Append SAVER per-cell values to the Fig3 panel-c tables."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
UNIV = (HERE.parents[2] / "denoising_preprocess/results/universe/"
        "nasc_universe.csv")
GP = BASE / "results/tables/gene_pairs.csv"
GR = BASE / "results/tables/gene_pairs_r.csv"
MAT = BASE / "results/matrices/real/nasc_seq2"
EXTRA = ["Cisd2", "Gsr", "Rer1", "Trappc4"]
PAIRS = [("Cisd2", "Gsr"), ("Rer1", "Trappc4")]

genes = pd.read_csv(UNIV)["gene"].astype(str).tolist() + EXTRA
idx = {g: genes.index(g) for g in EXTRA}
gp = pd.read_csv(GP)
R_saver = np.load(MAT / "R_SAVER_real.npy", mmap_mode="r")
R_raw = np.load(MAT / "R_raw_real.npy", mmap_mode="r")

rows = []
r_rows = []
for g1, g2 in PAIRS:
    raw = gp[(gp.gene1 == g1) & (gp.gene2 == g2) & (gp.method == "raw")]
    assert len(raw) == R_saver.shape[0], (len(raw), R_saver.shape)
    x = np.asarray(R_saver[:, idx[g1]], dtype=float)
    y = np.asarray(R_saver[:, idx[g2]], dtype=float)
    # Order check: recompute raw r from the same matrix row order.
    xr = np.asarray(R_raw[:, idx[g1]], dtype=float)
    yr = np.asarray(R_raw[:, idx[g2]], dtype=float)
    r_raw = float(np.corrcoef(xr, yr)[0, 1])
    r_saver = float(np.corrcoef(x, y)[0, 1])
    print(f"{g1}-{g2}: raw r={r_raw:+.4f} | SAVER r={r_saver:+.4f}")
    rows.append(pd.DataFrame(dict(
        dataset="nasc_seq2", gene1=g1, gene2=g2, method="SAVER",
        cell=raw["cell"].values, x=x, y=y)))
    r_rows.append(dict(dataset="nasc_seq2", gene1=g1, gene2=g2,
                       method="SAVER", r=r_saver))

gp = gp[gp.method != "SAVER"]
gp = pd.concat([gp, *rows], ignore_index=True)
gp.to_csv(GP, index=False)
print("gene_pairs.csv rows:", len(gp))

gr = pd.read_csv(GR)
gr = gr[gr.method != "SAVER"]
gr = pd.concat([gr, pd.DataFrame(r_rows)], ignore_index=True)
gr.to_csv(GR, index=False)
print(gr.to_string(index=False))
