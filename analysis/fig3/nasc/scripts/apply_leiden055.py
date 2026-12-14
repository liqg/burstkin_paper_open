#!/usr/bin/env python3
"""Replace canonical cluster8 with a 200/30-graph Leiden res=0.55 solution.

Option 1 mapping (approved): majority mapping of the 9 new Leiden clusters
to the old C0-C7 names; new clusters 0 and 3 both map to C2 and are merged.
The old cluster8 labels are kept in obs['cluster8_canonical'] for provenance.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nasc_common as C

RES = C.RESULTS
TAB = C.TABLES
MAP = {"0": "C2", "1": "C0", "2": "C3", "3": "C2",
       "4": "C1", "5": "C4", "6": "C7", "7": "C5", "8": "C6"}


def main():
    t0 = time.time()
    a = ad.read_h5ad(RES / "nasc_velo.h5ad")
    old = np.asarray(a.obs["cluster8"].astype(str))
    a.obs["cluster8_canonical"] = pd.Categorical(
        old, categories=C.CLUSTERS, ordered=True)
    sc.tl.leiden(a, resolution=0.55, flavor="igraph", n_iterations=2,
                 key_added="leiden_res0.55")
    new = np.asarray(a.obs["leiden_res0.55"].astype(str))
    missing = sorted(set(new) - set(MAP))
    if missing:
        raise RuntimeError(f"unexpected Leiden clusters: {missing}")
    mapped = np.array([MAP[x] for x in new], dtype=object)
    a.obs["cluster8"] = pd.Categorical(
        mapped, categories=C.CLUSTERS, ordered=True)
    a.obs["cluster8_source"] = (
        "Leiden res=0.55 on BurstKin 200/30 exact30 graph; "
        "majority-mapped to old C0-C7; clusters 0+3 -> C2")

    rows = []
    for lc in sorted(set(new), key=lambda x: int(x)):
        m = new == lc
        comp = pd.Series(old[m]).value_counts()
        rows.append(dict(
            leiden_cluster=lc, mapped_to=MAP[lc], n_cells=int(m.sum()),
            old_composition=json.dumps(
                {k: int(v) for k, v in comp.head(5).items()})))
    mp = pd.DataFrame(rows)
    mp.to_csv(TAB / "leiden055_mapping.csv", index=False)
    print(mp.to_string(index=False))

    tmp = Path("/tmp/nasc_velo_leiden055.h5ad")
    tmp.unlink(missing_ok=True)
    a.write_h5ad(tmp, compression="gzip")
    shutil.move(str(tmp), str(RES / "nasc_velo.h5ad"))
    print("updated", RES / "nasc_velo.h5ad")

    z = np.load(RES / "nasc_velo_field.npz", allow_pickle=True)
    arrays = {k: z[k] for k in z.files if k != "cluster8"}
    tmpz = Path("/tmp/nasc_velo_field_leiden055.npz")
    np.savez_compressed(
        tmpz, cluster8=np.asarray(mapped, dtype=str),
        cluster8_canonical=np.asarray(old, dtype=str), **arrays)
    shutil.move(str(tmpz), str(RES / "nasc_velo_field.npz"))
    print("updated", RES / "nasc_velo_field.npz")
    print("counts", pd.Series(mapped).value_counts().sort_index().to_dict())
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
