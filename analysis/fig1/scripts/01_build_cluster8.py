"""Adopt the canonical exact-30 graph, UMAP and cluster labels for Fig. 1.

The eight-cluster labels are the Fig. 3 solution:

    exact-30 graph
      -> Leiden res=0.55 (igraph, n_iterations=2)
      -> majority mapping to the reference C0-C7 names (clusters 0+3 merge)
      -> renumber by descending cell count

This script validates the stored labels by re-running the deterministic
procedure on the stored graph and writes a slim Fig. 1 object carrying the
graph, UMAP and labels.  Cells, genes and counts are copied unchanged.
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


OBS_KEEP = [
    "library_size", "n_genes", "mt_pct", "library_size_logz",
    "expr_gene_pcnt", "cluster8", "leiden8", "cluster8_canonical",
    "leiden_res0.55", "cluster8_source",
]
UNS_KEEP = [
    "burstkin_target_sum", "feature_n_neighbors", "feature_graph_n_neighbors",
    "graph_method", "hvg", "log1p", "neighbor_distances", "neighbor_indices",
    "nasc_convention", "pca", "umap",
]


def validate_labels(a: ad.AnnData) -> pd.DataFrame:
    """Recompute the Fig. 3 label chain and compare with the stored labels."""
    reference = np.asarray(a.obs["cluster8_canonical"].astype(str), dtype=str)
    raw = np.asarray(a.obs["leiden_res0.55"].astype(str), dtype=str)
    stored = np.asarray(a.obs["cluster8"].astype(str), dtype=str)

    # Deterministic Leiden res=0.55 on the exact-30 connectivities.
    b = ad.AnnData(obs=pd.DataFrame(index=a.obs_names.astype(str)))
    b.obsp["connectivities"] = a.obsp["connectivities"]
    b.uns["neighbors"] = {"connectivities_key": "connectivities"}
    C.log("Re-running Leiden res=0.55 (igraph, n_iterations=2, seed=0) ...")
    sc.tl.leiden(b, resolution=C.LEIDEN_RES, flavor="igraph",
                 n_iterations=2, key_added="leiden_check", random_state=0)
    rerun = np.asarray(b.obs["leiden_check"].astype(str), dtype=str)
    if not np.array_equal(rerun, raw):
        raise SystemExit("Leiden res=0.55 does not reproduce the stored labels")
    C.log(f"  Leiden rerun matches obs['leiden_res0.55'] "
          f"({len(set(raw))} clusters)")

    # Majority mapping, then renumber by descending cell count.
    mapped = np.array([C.LEIDEN055_TO_REFERENCE[x] for x in raw], dtype=object)
    sizes = pd.Series(mapped).value_counts()
    renumber = {old: f"C{i}" for i, old in enumerate(sizes.index)}
    rebuilt = np.array([renumber[x] for x in mapped], dtype=object)
    if not np.array_equal(rebuilt, stored):
        raise SystemExit(
            "majority mapping + renumbering does not reproduce cluster8")
    C.log("  majority map + renumber matches obs['cluster8']")

    # Reference composition of each raw Leiden cluster (provenance table).
    rows = []
    for lc in sorted(set(raw), key=lambda x: int(x)):
        m = raw == lc
        comp = pd.Series(reference[m]).value_counts()
        rows.append({
            "leiden_res0.55": lc,
            "mapped_to_reference": C.LEIDEN055_TO_REFERENCE[lc],
            "n": int(m.sum()),
            "reference_composition": "; ".join(
                f"{k} {int(v)}" for k, v in comp.items()),
        })
    return pd.DataFrame(rows)


def write_contingency(cluster8: np.ndarray, reference: np.ndarray,
                      categories, prefix: str, filename: str,
                      description: str, write_composition: bool = False):
    """Crosstab of new cluster8 against a reference label set.

    ``reference`` is the label vector (same cell order as ``cluster8``);
    ``prefix`` names the reference columns (e.g. ``old`` -> refC0...).
    """
    ct = pd.crosstab(pd.Categorical(cluster8, categories=C.CLUSTERS),
                     pd.Categorical(reference, categories=categories))
    ct.index = [str(x) for x in ct.index]
    ct.columns = [f"{prefix}{x[1:]}" for x in ct.columns]
    ct.index.name = ""
    ct.to_csv(C.TABLES / filename)
    C.log(f"cluster8 vs {description}:\n" + ct.to_string())

    if write_composition:
        frac = ct.div(ct.sum(axis=1), axis=0)
        comp = pd.DataFrame({
            "cluster8": ct.index,
            "n": ct.sum(axis=1).astype(int).values,
            "top_old": frac.idxmax(axis=1).values,
            "top_old_n": ct.max(axis=1).astype(int).values,
            "top_old_frac_new": frac.max(axis=1).values,
        })
        comp["composition"] = [
            "; ".join(f"{c} {int(v)} ({v / ct.loc[r].sum():.1%})"
                      for c, v in ct.loc[r][ct.loc[r] > 0].items())
            for r in ct.index
        ]
        comp["cluster_source"] = C.CLUSTERING_SOURCE
        comp.to_csv(C.TABLES / "cluster8_old_composition.csv", index=False)
        C.log("Reference-label composition:\n" + comp.to_string(index=False))
    return ct


def main():
    t0 = time.time()
    C.log(f"Reading canonical Fig. 3 object {C.SOURCE_H5AD} ...")
    a = ad.read_h5ad(C.SOURCE_H5AD)
    a.obs_names = a.obs_names.astype(str)
    C.log(f"  {a.n_obs} cells x {a.n_vars} genes | graph nnz="
          f"{a.obsp['connectivities'].nnz} | UMAP={a.obsm['X_umap'].shape}")

    # ---- cells / genes / counts against the frozen reference source ----------
    reference = ad.read_h5ad(C.REFERENCE_SOURCE_H5AD)
    reference.obs_names = reference.obs_names.astype(str)
    if not np.array_equal(a.obs_names.values, reference.obs_names.values):
        raise SystemExit("Fig. 3 cells differ from the reference Fig. 1 source")
    if not np.array_equal(a.var_names.astype(str).values,
                          reference.var_names.astype(str).values):
        raise SystemExit("Fig. 3 genes differ from the reference Fig. 1 source")
    C.log("  cells and genes match the reference Fig. 1 source")

    diff = a.layers["counts"] - reference.layers["counts"]
    max_counts = float(np.abs(diff.data).max()) if diff.nnz else 0.0
    if max_counts != 0.0:
        raise SystemExit(f"counts differ from reference source: {max_counts}")
    C.log("  counts layer is bit-identical to the reference source")
    xa, xl = a.X, reference.X
    if sp.issparse(xa) or sp.issparse(xl):
        xd = sp.csr_matrix(xa) - sp.csr_matrix(xl)
        xdiff = float(np.abs(xd.data).max()) if xd.nnz else 0.0
        del xd
    else:
        xdiff = float(np.abs(np.asarray(xa) - np.asarray(xl)).max())
    if xdiff != 0.0:
        raise SystemExit(f"X differs from reference source: {xdiff}")
    C.log("  log-normalised X is bit-identical to the reference source")
    del diff

    # ---- canonical denoising object (cells/genes/counts summary) ----------
    canon = ad.read_h5ad(C.CANONICAL_H5AD, backed="r")
    if not np.array_equal(a.obs_names.values,
                          np.asarray(canon.obs_names, dtype=str)):
        raise SystemExit("cells differ from the canonical denoising object")
    if not np.array_equal(a.var_names.astype(str).values,
                          np.asarray(canon.var_names, dtype=str)):
        raise SystemExit("genes differ from the canonical denoising object")
    cc = canon.layers["counts"]
    cc = cc.tocsr() if sp.issparse(cc) else sp.csr_matrix(cc)
    sum_c = float(cc.sum(dtype=np.float64))
    sum_a = float(a.layers["counts"].sum(dtype=np.float64))
    if (int(cc.nnz) != int(a.layers["counts"].nnz)
            or not np.isclose(sum_c, sum_a, rtol=1e-6, atol=0.0)):
        raise SystemExit(
            f"canonical counts summary differs: nnz {cc.nnz} vs "
            f"{a.layers['counts'].nnz}, sum {sum_c} vs {sum_a}")
    C.log(f"  canonical counts summary: nnz={cc.nnz}, "
          f"sum={sum_c:.0f} (rel diff {abs(sum_c - sum_a) / max(sum_c, 1):g})")
    del cc
    canon.file.close()
    C.log("  cells/genes/counts summary match the canonical denoising object")

    # ---- graph / UMAP provenance -----------------------------------------
    W = a.obsp["connectivities"]
    if int(W.nnz) != C.EXPECTED_GRAPH_NNZ:
        raise SystemExit(f"graph nnz {W.nnz} != {C.EXPECTED_GRAPH_NNZ}")
    if int(a.obsp["distances"].nnz) != C.EXPECTED_DISTANCES_NNZ:
        raise SystemExit("distances nnz does not match the exact-30 graph")
    umap_diff = float(np.abs(a.obsm["X_umap"]
                             - reference.obsm["X_umap"]).max())
    if umap_diff < 1.0:
        raise SystemExit("Fig. 3 UMAP is not the new UMAP")
    C.log(f"  exact-30 graph nnz={W.nnz}; UMAP max|diff| vs reference="
          f"{umap_diff:.2f}")

    # ---- labels ----------------------------------------------------------
    validate_labels(a)
    raw_tab = pd.crosstab(
        pd.Categorical(a.obs["leiden_res0.55"].astype(str),
                       categories=sorted(set(
                           a.obs["leiden_res0.55"].astype(str)),
                           key=lambda x: int(x))),
        pd.Categorical(a.obs["cluster8_canonical"].astype(str),
                       categories=C.CLUSTERS))
    raw_tab.index = [f"L{x}" for x in raw_tab.index]
    raw_tab.columns = [f"reference{x}" for x in raw_tab.columns]
    raw_tab.index.name = "leiden_res0.55"
    raw_tab.to_csv(C.TABLES / "leiden055_mapping.csv")

    cluster8 = np.asarray(a.obs["cluster8"].astype(str), dtype=str)
    got = pd.Series(cluster8).value_counts().reindex(C.CLUSTERS).fillna(0)
    got = {k: int(v) for k, v in got.items()}
    C.log(f"Observed cluster8 sizes: {got}")
    if got != C.EXPECTED_SIZES:
        raise SystemExit(
            "cluster8 sizes do not match the Fig. 3 canonical solution.\n"
            f"  expected: {C.EXPECTED_SIZES}\n  observed: {got}")

    src = str(a.obs["cluster8_source"].iloc[0])
    if "Leiden res=0.55" not in src or "renumbered" not in src:
        raise SystemExit(f"unexpected cluster8_source: {src!r}")
    C.log(f"  cluster8_source: {src}")

    size_df = pd.DataFrame({
        "cluster8": C.CLUSTERS,
        "leiden_res0.55": [C.LEIDEN055_COMPOSITION[c] for c in C.CLUSTERS],
        "reference_majority": [
            pd.Series(a.obs["cluster8_canonical"].astype(str)[cluster8 == c])
            .value_counts().idxmax() for c in C.CLUSTERS],
        "n": [got[c] for c in C.CLUSTERS],
        "source": C.CLUSTERING_SOURCE,
    })
    size_df.to_csv(C.TABLES / "cluster8_sizes.csv", index=False)
    C.log("Cluster sizes:\n" + size_df.to_string(index=False))

    # ---- QA contingency against the reference labels ------------------------
    # obs['cluster8_canonical'] stores the reference labels used by the
    # author ML; the reference cycling cluster maps to canonical C4.  The
    # seven-cluster source is kept as a separate provenance table because its
    # numbering differs.
    reference_canon = np.asarray(a.obs["cluster8_canonical"].astype(str),
                              dtype=str)
    ct = write_contingency(
        cluster8, reference_canon, C.CLUSTERS, "refC",
        "cluster8_vs_old_contingency.csv",
        "reference canonical labels obs['cluster8_canonical'] (refC0-refC7)",
        write_composition=True)
    old_c3_in_c4 = int(ct.loc["C4", "refC3"])
    old_c3_total = int(ct["refC3"].sum())
    c4_total = int(ct.loc["C4"].sum())
    C.log(f"reference cycling cluster -> new C4: {old_c3_in_c4} cells "
          f"({old_c3_in_c4 / old_c3_total:.1%} of reference cycling cluster, "
          f"{old_c3_in_c4 / c4_total:.1%} of C4)")
    if old_c3_in_c4 != C.EXPECTED_C4_REFERENCE_OVERLAP:
        raise SystemExit(
            f"reference cycling cluster/C4 overlap {old_c3_in_c4} != "
            f"{C.EXPECTED_C4_REFERENCE_OVERLAP}")

    reference7 = np.asarray(reference.obs["cluster7"].astype(str), dtype=str)
    write_contingency(
        cluster8, reference7, [f"C{i}" for i in range(7)], "src7C",
        "cluster8_vs_source7_contingency.csv",
        "frozen seven-cluster source labels obs['cluster7'] (src7C0-src7C6)")

    # ---- slim derived object --------------------------------------------
    obs = pd.DataFrame(index=a.obs_names.copy())
    for col in OBS_KEEP:
        if col in a.obs.columns:
            obs[col] = a.obs[col].values
        elif col in reference.obs.columns:
            # Cell-level QC columns are unchanged and only kept for
            # continuity with the reference Fig. 1 object.
            obs[col] = reference.obs[col].values
        else:
            raise SystemExit(f"missing obs column {col!r} in both objects")
    obs["cluster8"] = pd.Categorical(
        obs["cluster8"].astype(str), categories=C.CLUSTERS, ordered=True)

    var_cols = ["highly_variable", "means", "dispersions",
                "dispersions_norm", "expr_cell_pcnt"]
    out = ad.AnnData(
        X=a.X.copy(), obs=obs, var=a.var[var_cols].copy(),
        obsm={"X_umap": np.asarray(a.obsm["X_umap"]).copy(),
              "X_pca": np.asarray(a.obsm["X_pca"]).copy()},
        obsp={"connectivities": a.obsp["connectivities"].copy(),
              "distances": a.obsp["distances"].copy()},
        uns={k: a.uns[k] for k in UNS_KEEP if k in a.uns},
    )
    out.layers["counts"] = a.layers["counts"].copy()
    out.uns["fig1_provenance"] = {
        "source_h5ad": str(C.SOURCE_H5AD),
        "reference_source_h5ad": str(C.REFERENCE_SOURCE_H5AD),
        "graph": "Fig3 BurstKin 200/30 exact-30 connectivities",
        "graph_nnz": int(W.nnz),
        "umap": C.UMAP_SOURCE,
        "clustering": C.CLUSTERING_SOURCE,
        "cluster8_source": src,
        "renumbered_sizes": C.EXPECTED_SIZES,
    }
    out.uns["cluster8_source"] = src

    del a
    tmp = Path("/tmp") / "nasc_leiden8.h5ad"
    tmp.unlink(missing_ok=True)
    C.log(f"Writing derived object -> {tmp}")
    out.write_h5ad(tmp, compression="gzip")
    import shutil
    shutil.move(str(tmp), str(C.DERIVED_H5AD))
    C.log(f"Done -> {C.DERIVED_H5AD} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
