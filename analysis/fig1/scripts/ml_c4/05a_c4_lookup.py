"""Author lookup point estimates on C4 (bootstrap CIs omitted).

Only the lookup point estimates are needed as ML initial values.  Bootstrap
CIs (``--bootstraps`` in the author CLI) do not change those point estimates,
so this script calls the author module's ``build_KD_tree`` and reproduces
``calc_nums`` exactly with ``--lookup_mode interp nearest noborders``.

The interpolation/nearest/border logic is a direct batch translation of
``kdtree_query_and_interpolation`` in
bootstrap_nonzero_three_estimate_lookup_one_csv_v5.py.
"""
from __future__ import annotations

import importlib.util
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.spatial

FIG1 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FIG1 / "scripts"))
import common as C  # noqa: E402

WORK_ML = FIG1 / "results/work_ml_c4"
AUTHOR_LOOKUP = C.ML_DIR / "bootstrap_nonzero_three_estimate_lookup_one_csv_v5.py"
ADD_COV = 0.0
LOOKUP_MODE = ["interp", "nearest", "noborders"]


def load_author_module():
    spec = importlib.util.spec_from_file_location("author_lookup", AUTHOR_LOOKUP)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    # Names normally imported/set in the author's __main__ block.
    m.spatial = scipy.spatial
    m.warn = warnings.warn
    # Globals normally set in the author's __main__ block.
    m.freq_adj0_name = "freq_adj0"
    m.size_adj0_name = "size_adj0"
    m.size_cov_name = "size_cov"
    m.open_chance_name = "open_chance"
    m.close_chance_name = "close_chance"
    m.transcribe_chance_name = "transcribe_chance"
    m.burst_size_name = "burst_size"
    return m


def main():
    t0 = time.time()
    m = load_author_module()
    C.log("Building author lookup KD tree (interp nearest noborders) ...")
    tree, param_lookup, interp = m.build_KD_tree(str(C.LOOKUP_TSV),
                                                 list(LOOKUP_MODE))
    pl = np.asarray(param_lookup, dtype=float)
    C.log(f"  lookup points: {len(pl)} ({time.time()-t0:.1f}s)")

    # Same border tuple that one_gene() appends for 'noborders'.
    adj = 1.00001
    borders = np.array([
        pl[:, 0].min() * adj, pl[:, 0].max() / adj,   # kon
        pl[:, 1].min() * adj, pl[:, 1].max() / adj,   # ksyn
        pl[:, 2].min() * adj, pl[:, 2].max() / adj,   # koff
    ])

    df = pd.read_csv(WORK_ML / "c4_ml_input.csv", index_col=0)
    C.log(f"Input: {df.shape[0]} genes x {df.shape[1]} cells")

    vals = df.to_numpy(dtype=np.float64)
    binary = (vals > 0)
    freq = binary.mean(axis=1)
    mean_all = vals.mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        size = mean_all / freq
        # calc_size_cov: std of positive values / size_adj0
        pos_std = np.array([
            vals[i][binary[i]].std(ddof=0) if binary[i].any() else np.nan
            for i in range(vals.shape[0])
        ])
        cov = np.maximum(0.0, pos_std / size + ADD_COV)
    points = np.column_stack([freq, size, cov])

    valid = np.isfinite(points).all(axis=1) & (freq > 0) & (freq < 1)
    n_bad = int((~valid).sum())
    C.log(f"Genes with 0<detected<1 and finite moments: {int(valid.sum())} "
          f"(excluded {n_bad})")

    # Batch interp + nearest fallback, exactly as the author function.
    vi = interp(points[valid])
    _, nearest_idx = tree.query(points[valid])
    nearest = pl[nearest_idx]
    out_vals = np.empty_like(vi, dtype=float)
    for k in range(4):
        col = vi[:, k]
        bad = ~np.isfinite(col)
        col = col.copy()
        col[bad] = nearest[bad, k]
        out_vals[:, k] = col
    # noborders: kon (0), ksyn (1), koff (2)
    for k in range(3):
        col = out_vals[:, k]
        col[(col < borders[2 * k]) | (col > borders[2 * k + 1])] = np.nan
    # burstsize (index 3) is ksyn/koff in the author lookup table.
    out = pd.DataFrame({
        "gene": df.index[valid],
        "kon": out_vals[:, 0],
        "koff": out_vals[:, 2],
        "ksyn": out_vals[:, 1],
        "burstsize": out_vals[:, 3],
        "freq_adj0": freq[valid],
        "size_adj0": size[valid],
        "size_cov": cov[valid],
    }).set_index("gene")

    # Same derived burst size as the author calc_nums.
    out["burstsize"] = out["ksyn"] / out["koff"]
    out = pd.concat([
        out,
        pd.DataFrame(index=df.index[~valid],
                      columns=out.columns, dtype=float),
    ]).loc[df.index]
    out.to_csv(WORK_ML / "c4_lookup.tsv", sep="\t")
    C.log(f"Finite kon/koff/ksyn: "
          f"{int(np.isfinite(out[['kon','koff','ksyn']]).all(1).sum())}")
    C.log(f"Wrote {WORK_ML / 'c4_lookup.tsv'} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
