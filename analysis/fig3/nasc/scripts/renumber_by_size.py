#!/usr/bin/env python3
"""Renumber Fig3 clusters by descending cell count (largest -> C0)."""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nasc_common as C


def save_h5ad(a, path):
    tmp = Path("/tmp") / f"{path.stem}_renumber.h5ad"
    tmp.unlink(missing_ok=True)
    a.write_h5ad(tmp, compression="gzip")
    shutil.move(str(tmp), str(path))


def rename_npz(path, mapping, label_key="cluster8"):
    z = np.load(path, allow_pickle=True)
    old = np.asarray(z[label_key], dtype=str)
    new = np.array([mapping[x] for x in old], dtype=object)
    arrays = {k: z[k] for k in z.files if k != label_key}
    tmp = Path("/tmp") / f"{path.stem}_renumber.npz"
    np.savez_compressed(tmp, **{label_key: np.asarray(new, dtype=str)},
                        **arrays)
    shutil.move(str(tmp), str(path))
    return old, new


def main():
    t0 = time.time()
    a = ad.read_h5ad(C.RESULTS / "nasc_velo.h5ad")
    old = np.asarray(a.obs["cluster8"].astype(str))
    sizes = pd.Series(old).value_counts()
    ordered = list(sizes.index)  # descending
    mapping = {o: f"C{i}" for i, o in enumerate(ordered)}
    print("mapping", mapping, "sizes", sizes.to_dict())
    new = np.array([mapping[x] for x in old], dtype=object)
    a.obs["cluster8"] = pd.Categorical(
        new, categories=C.CLUSTERS, ordered=True)
    a.obs["cluster8_source"] = (
        a.obs["cluster8_source"].astype(str)
        + "; renumbered by descending cell count")
    save_h5ad(a, C.RESULTS / "nasc_velo.h5ad")
    print("updated", C.RESULTS / "nasc_velo.h5ad")
    del a

    for name in ("nasc_velo_field.npz", "nasc_scvelo_field.npz"):
        p = C.RESULTS / name
        if p.exists():
            rename_npz(p, mapping)
            print("updated", p)

    # scVelo h5ad obs labels
    p = C.RESULTS / "nasc_scvelo.h5ad"
    if p.exists():
        b = ad.read_h5ad(p)
        b.obs["cluster8"] = pd.Categorical(
            [mapping[x] for x in np.asarray(b.obs["cluster8"].astype(str))],
            categories=C.CLUSTERS, ordered=True)
        save_h5ad(b, p)
        print("updated", p)

    # module-score npz (cluster8 metadata only)
    p = C.RESULTS / "nasc_module_scores.npz"
    if p.exists():
        rename_npz(p, mapping)
        print("updated", p)

    tab = pd.DataFrame([
        dict(old_label=o, new_label=mapping[o], n_cells=int(sizes[o]))
        for o in ordered])
    tab.to_csv(C.TABLES / "cluster_renumber_by_size.csv", index=False)
    print(tab.to_string(index=False))
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
