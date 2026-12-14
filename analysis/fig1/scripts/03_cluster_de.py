"""C4-vs-rest differential expression and specificity.

C4 is the cycling cluster used in the Fig. 1 e/f comparison.  The DE
definition is:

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

LFC_MIN = 1.0
PADJ_MAX = 0.05
CLUSTER = C.C4_LABEL


def main():
    t0 = time.time()
    a = ad.read_h5ad(C.DERIVED_H5AD)
    a.obs_names = a.obs_names.astype(str)
    # C4 cells are taken directly from the derived object.
    cl = a.obs["cluster8"].astype(str).values
    reference = a.obs["cluster8_canonical"].astype(str).values
    in_c4 = cl == CLUSTER
    in_reference = reference == REFERENCE_CLUSTER
    n_c4 = int(in_c4.sum())
    n_reference = int(in_reference.sum())
    n_overlap = int((in_c4 & in_reference).sum())
    C.log(f"{CLUSTER} cells: {n_c4} / {a.n_obs} "
          f"(reference {REFERENCE_CLUSTER} counterpart)")
    C.log(f"reference {REFERENCE_CLUSTER} cells: {n_reference}; overlap with {CLUSTER}: "
          f"{n_overlap} ({n_overlap / n_reference:.1%} of reference "
          f"{REFERENCE_CLUSTER}, {n_overlap / n_c4:.1%} of {CLUSTER})")
    if (n_c4 != C.EXPECTED_C4_N
            or n_reference != C.EXPECTED_REFERENCE_N
            or n_overlap != C.EXPECTED_C4_REFERENCE_OVERLAP):
        raise SystemExit(
            "C4/reference cycling cluster cell counts drifted from the decided mapping: "
            f"{CLUSTER}={n_c4} (expected {C.EXPECTED_C4_N}), "
            f"reference {REFERENCE_CLUSTER}={n_reference} "
            f"(expected {C.EXPECTED_REFERENCE_N}), overlap={n_overlap} "
            f"(expected {C.EXPECTED_C4_REFERENCE_OVERLAP})")

    # ---- specificity on linear scaled counts ----
    counts = a.layers["counts"]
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
    b.var_names = a.var_names
    sc.pp.normalize_total(b, target_sum=1e4)
    sc.pp.log1p(b)
    sc.tl.rank_genes_groups(b, "group", groups=[CLUSTER], reference="rest",
                            method="wilcoxon")
    res = sc.get.rank_genes_groups_df(b, group=CLUSTER).rename(
        columns={"names": "gene", "logfoldchanges": "lfc",
                 "pvals_adj": "padj"})
    res = res[["gene", "lfc", "padj"]]

    df = pd.DataFrame({
        "gene": a.var_names.astype(str),
        "lfc": res.set_index("gene").reindex(a.var_names)["lfc"].values,
        "padj": res.set_index("gene").reindex(a.var_names)["padj"].values,
        "spec": spec,
        "mean_c4": c4_mean,
        "mean_rest": rest_mean,
    })
    df["de"] = (df["lfc"] > LFC_MIN) & (df["padj"] < PADJ_MAX)
    df["cluster8"] = CLUSTER
    df["cluster_source"] = C.CLUSTERING_SOURCE
    df.to_csv(C.TABLES / "cluster_de.csv", index=False)
    C.log(f"{CLUSTER}-enriched (lfc>{LFC_MIN}, padj<{PADJ_MAX}): "
          f"{int(df['de'].sum())} / {len(df)}")
    C.log("Top C4-enriched genes:\n" +
          df[df["de"]].sort_values("lfc", ascending=False)
            .head(20)[["gene", "lfc", "padj", "spec"]].to_string(index=False))

    # Cross-check against the DE table used by the C4 ML refit.  The refit
    # output is read-only; this guard only catches provenance drift.
    ref = C.WORK_ML_C4 / "c4_de.csv"
    if ref.exists():
        de_ref = pd.read_csv(ref, usecols=["gene", "de"])
        same_genes = (list(de_ref["gene"].astype(str))
                      == list(df["gene"].astype(str)))
        same_de = (de_ref["de"].astype(bool).values
                   == df["de"].astype(bool).values).all()
        if not (same_genes and same_de):
            raise SystemExit(f"{ref} DE differs from the regenerated table")
        C.log(f"DE matches the C4 refit input {ref}")
    else:
        C.log(f"WARNING: {ref} missing; skipped DE cross-check")
    C.log(f"Done ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
