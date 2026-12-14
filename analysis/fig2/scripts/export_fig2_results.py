#!/usr/bin/env python3
"""Export the canonical Fig. 2 result table used by the manuscript note.

Reads existing frozen tables only; does not redraw the figure.
Output:
    results/tables/fig2_results.csv
Columns:
    panel, claim, metric, value, n, comparison, source_file, notes
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
TABLES = HERE / "results" / "tables"
DEN = HERE / "denoising" / "results" / "tables"
OUT = TABLES / "fig2_results.csv"


def fit_scatter(x, y, log_axes=False, through_origin=False,
                min_value=0.01):
    """Match panel_scatter() in assemble_fig2.py exactly."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = (np.isfinite(x) & np.isfinite(y) &
            (x > min_value) & (y > min_value))
    x, y = x[keep], y[keep]
    if log_axes:
        x, y = np.log10(x), np.log10(y)
    if through_origin:
        slope = float(np.sum(x * y) / np.sum(x ** 2))
    else:
        slope = float(np.polyfit(x, y, 1)[0])
    r = float(np.corrcoef(x, y)[0, 1])
    return slope, r, int(keep.sum())


def main():
    rows = []

    def add(panel, claim, metric, val, n="", comparison="",
            source="", notes=""):
        rows.append({
            "panel": panel,
            "claim": claim,
            "metric": metric,
            "value": str(val),
            "n": str(n),
            "comparison": comparison,
            "source_file": source,
            "notes": notes,
        })

    # a: schematic -----------------------------------------------------------
    add("a", "NB2D local representation and amortised fit",
        "schematic", "network schematic", n="",
        comparison="kNN neighbourhood -> NB2D fit -> denoising",
        source="scripts/assemble_fig2.py",
        notes="no data values in panel a")

    # b: UMAP purity ---------------------------------------------------------
    pur = pd.read_csv(TABLES / "fig2_umap_purity.csv")
    for r in pur.itertuples():
        add("b", "Method-specific UMAPs preserve cluster structure",
            f"{r.feature} kNN purity", f"{r.mean_knn_purity:.4f}",
            n=int(r.n_cells), comparison=f"k={int(r.k)}",
            source="results/tables/fig2_umap_purity.csv",
            notes="method-specific embedding; canonical C0-C7 colours")

    # c: retention -----------------------------------------------------------
    knn = pd.read_csv(TABLES / "fig2_knn_retention.csv")
    for r in knn[knn["kind"] == "real"].itertuples():
        add("c", "kNN@30 retention vs gene-scrambling baseline",
            f"{r.feature} retention", f"{r.retention_mean:.4f}",
            n=int(r.n_cells),
            comparison="vs Fig2 observed expression graph (HVG2000)",
            source="results/tables/fig2_knn_retention.csv",
            notes=f"effective_f={r.effective_f:.4f}; panel c is zoomed "
                  "to f>=0.6")
    for r in knn[knn["kind"] == "gene-shuffled"].itertuples():
        add("c", "kNN@30 retention vs gene-scrambling baseline",
            f"baseline retention f={r.shuffle_frac:.2f}",
            f"{r.retention_mean:.4f}", n=int(r.n_cells),
            comparison="gene-shuffled baseline; full curve in this table",
            source="results/tables/fig2_knn_retention.csv",
            notes="panel c shows f=0.75 and f=1.00")

    # d/e: fitted and resampled moments -------------------------------------
    gm = pd.read_csv(TABLES / "fig2_gene_moments.csv")
    specs = [
        ("d", "Fitted NB2D moments match observed moments",
         "mean", "fit_mean", "obs_mean", False, True),
        ("d", "Fitted NB2D moments match observed moments",
         "variance (log10)", "fit_var", "obs_var", True, False),
        ("e", "Resampled moments match observed moments",
         "mean", "res_mean", "obs_mean", False, True),
        ("e", "Resampled moments match observed moments",
         "variance (log10)", "res_var", "obs_var", True, False),
    ]
    for panel, claim, label, xcol, ycol, uselog, through in specs:
        slope, r, n = fit_scatter(
            gm[xcol], gm[ycol], log_axes=uselog, through_origin=through)
        add(panel, claim, f"{label} slope", f"{slope:.4f}", n=n,
            comparison="observed vs model",
            source="results/tables/fig2_gene_moments.csv",
            notes="through origin" if through else "log-log fit")
        add(panel, claim, f"{label} Pearson R", f"{r:.4f}", n=n,
            comparison="observed vs model",
            source="results/tables/fig2_gene_moments.csv",
            notes="through origin" if through else "log-log fit")

    # f: real vs strict null -------------------------------------------------
    sm = pd.read_csv(DEN / "fig3_summary.csv")
    bk = sm[sm["method"] == "BurstKin"].copy()
    for r in bk.itertuples():
        add("f", "BurstKin recovery exceeds strict-null background",
            f"{r.dataset} real - null gap", f"{r.gap:.4f}",
            n=int(r.n_genes),
            comparison=f"real={r.real:.4f}; null={r.null:.4f}",
            source="denoising/results/tables/fig3_summary.csv",
            notes="BurstKin highest gap in 4/4 datasets")

    # g: net recovery across methods ----------------------------------------
    order = ["BurstKin", "SAVER", "ALRA", "DCA", "raw", "MAGIC"]
    means = sm.groupby("method")["gap"].mean()
    n_ds = int(sm["dataset"].nunique())
    for method in order:
        if method in means:
            add("g", "Net recovery (real - strict null)",
                f"{method} mean gap", f"{means[method]:.4f}",
                n=n_ds, comparison=f"{n_ds} datasets",
                source="denoising/results/tables/fig3_summary.csv",
                notes="")

    # h: gene-pair correlations ---------------------------------------------
    gp_path = DEN / "gene_pairs.csv"
    gp = pd.read_csv(gp_path) if gp_path.exists() else pd.DataFrame(
        columns=["gene1", "gene2", "method", "x", "y"])
    pair_specs = [
        ("Cisd2", "Gsr", "real pair (Cisd2-Gsr)"),
        ("Rer1", "Trappc4", "null pair (Rer1-Trappc4)"),
    ]
    methods = ["raw", "BurstKin", "MAGIC", "SAVER"]
    for g1, g2, label in pair_specs:
        sub = gp[(gp["gene1"] == g1) & (gp["gene2"] == g2)]
        for method in methods:
            s = sub[sub["method"] == method]
            if len(s) == 0:
                continue
            r = float(np.corrcoef(s["x"], s["y"])[0, 1])
            add("h", "Denoising recovers real but not null co-expression",
                f"{label} Pearson r", f"{r:+.4f}",
                n=len(s), comparison=method,
                source="denoising/results/tables/gene_pairs.csv",
                notes="null pair is the negative control")

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"Wrote {OUT} ({len(out)} rows)")
    print(out[["panel", "metric", "value", "n", "comparison"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
