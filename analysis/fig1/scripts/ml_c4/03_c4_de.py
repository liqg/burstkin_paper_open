"""C4-vs-rest differential expression and specificity.

C4 is the canonical Fig. 3 cluster (``obs['cluster8'] == 'C4'``, 1,336 cells)
used in the Fig. 1 e/f ML comparison.  The definition is:

  * Wilcoxon rank-sum (scanpy ``rank_genes_groups``) after
    ``normalize_total(target_sum=1e4)`` + ``log1p``;
  * C4-enriched = ``lfc > 1`` and ``padj < 0.05``;
  * specificity on linear scaled counts (counts scaled to the median library
    size, the definition of ``scale_counts`` in the preprocessing code):
        mean(C4) / (mean(C4) + mean(rest)).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

FIG1 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FIG1 / "scripts"))
import common as C  # noqa: E402

WORK_ML = FIG1 / "results/work_ml_c4"
CLUSTER = "C4"
LFC_MIN = 1.0
PADJ_MAX = 0.05


def main():
    t0 = time.time()
    a = ad.read_h5ad(C.SOURCE_H5AD, backed="r")
    a.obs_names = a.obs_names.astype(str)
    in_c4 = a.obs["cluster8"].astype(str).values == CLUSTER
    C.log(f"{CLUSTER} cells: {int(in_c4.sum())} / {a.n_obs}")
    var_names = a.var_names.astype(str)
    counts = a.layers["counts"][:]
    a.file.close()

    # ---- specificity on linear scaled counts ----
    counts = counts.tocsr() if sp.issparse(counts) else sp.csr_matrix(counts)
    lib = np.asarray(counts.sum(axis=1)).ravel()
    scale_counts = counts.multiply((np.median(lib) / lib)[:, None]).tocsr()
    c4_mean = np.asarray(scale_counts[in_c4].mean(axis=0)).ravel()
    rest_mean = np.asarray(scale_counts[~in_c4].mean(axis=0)).ravel()
    spec = c4_mean / (c4_mean + rest_mean + 1e-10)
    C.log(f"scaled counts: target=median libsize={np.median(lib):.1f}")

    # ---- DE from counts: normalize -> log1p -> Wilcoxon ----
    b = ad.AnnData(X=counts.copy(),
                   obs=pd.DataFrame({"group": np.where(in_c4, CLUSTER, "rest")},
                                    index=a.obs_names))
    b.var_names = var_names
    sc.pp.normalize_total(b, target_sum=1e4)
    sc.pp.log1p(b)
    sc.tl.rank_genes_groups(b, "group", groups=[CLUSTER], reference="rest",
                            method="wilcoxon")
    res = sc.get.rank_genes_groups_df(b, group=CLUSTER).rename(
        columns={"names": "gene", "logfoldchanges": "lfc",
                 "pvals_adj": "padj"})
    res = res[["gene", "lfc", "padj"]]

    df = pd.DataFrame({
        "gene": var_names,
        "lfc": res.set_index("gene").reindex(var_names)["lfc"].values,
        "padj": res.set_index("gene").reindex(var_names)["padj"].values,
        "spec": spec,
        "mean_c3": c4_mean,
        "mean_rest": rest_mean,
    })
    df["de"] = (df["lfc"] > LFC_MIN) & (df["padj"] < PADJ_MAX)
    df.to_csv(WORK_ML / "c4_de.csv", index=False)
    C.log(f"{CLUSTER}-enriched (lfc>{LFC_MIN}, padj<{PADJ_MAX}): "
          f"{int(df['de'].sum())} / {len(df)}")
    C.log("Top C4-enriched genes:\n" +
          df[df["de"]].sort_values("lfc", ascending=False)
            .head(20)[["gene", "lfc", "padj", "spec"]].to_string(index=False))
    C.log(f"Done ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
