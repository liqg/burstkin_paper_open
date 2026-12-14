#!/usr/bin/env python3
"""Assemble Supplementary Figures S1-S8 from frozen result tables.

No analysis is run here.  The script only reads tables under ``analysis/``
and writes 300-dpi, white-background PNG/PDF files.  The default output
directory is ``analysis/si_figures/figures/``; ``--out`` overrides it.

Usage
-----
    python analysis/si_figures/make_si_figures.py
    python analysis/si_figures/make_si_figures.py --out /tmp/si_figures
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis/si_figures/figures"

plt.rcParams.update({
    "font.size": 7.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.4,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
})

METHOD_COLORS = {
    "BurstKin": "#C44E52",
    "SAVER": "#4C72B0",
    "ALRA": "#55A868",
    "DCA": "#8172B2",
    "raw": "#8C8C8C",
    "MAGIC": "#CCB974",
}
DATASET_LABELS = {
    "nasc_seq2": "NASC-seq2",
    "e14": "E14",
    "pbmc": "PBMC",
    "pancreas": "Pancreas",
}
METHOD_ORDER = ["BurstKin", "scVelo", "scVelo_deterministic",
                "scVelo_dynamical", "velocyto", "UniTVelo",
                "cell2fate", "TopicVelo"]
METHOD_DISPLAY = {
    "BurstKin": "BurstKin",
    "scVelo": "scVelo stoch.",
    "scVelo_deterministic": "scVelo det.",
    "scVelo_dynamical": "scVelo dyn.",
    "velocyto": "velocyto",
    "UniTVelo": "UniTVelo",
    "cell2fate": "cell2fate",
    "TopicVelo": "TopicVelo",
}
DATASET_ORDER = ["pancreas", "dentategyrus", "erythroid",
                 "gastrulation", "bonemarrow"]
DATASET_DISPLAY = {
    "pancreas": "Pancreas",
    "dentategyrus": "Dentate",
    "erythroid": "Erythroid",
    "gastrulation": "Gastrulation",
    "bonemarrow": "Bone marrow",
}


def _analysis_dir(name, *fallbacks):
    """Resolve an analysis directory, accepting pre-rename names."""
    for candidate in (name,) + fallbacks:
        path = ROOT / "analysis" / candidate
        if path.exists():
            return path
    return ROOT / "analysis" / name


def save(fig, stem):
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf, facecolor="white", bbox_inches="tight")
    Image.open(png).convert("RGB").save(png, dpi=(300, 300))
    plt.close(fig)
    try:
        shown_png, shown_pdf = png.relative_to(ROOT), pdf.relative_to(ROOT)
    except ValueError:
        shown_png, shown_pdf = png, pdf
    print(f"wrote {shown_png} and {shown_pdf}")


def panel_text(ax, letter, title):
    ax.set_title(title, loc="left", fontweight="bold", pad=4)
    ax.text(-0.13, 1.04, letter, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="left")


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# S1  E14 mESC heterogeneity
# ---------------------------------------------------------------------------
def fig_s1_e14_heterogeneity():
    cells = pd.read_csv(
        ROOT / "analysis/fig2/results/tables/"
        "fig2_e14_heterogeneity_umap.csv")
    heat = pd.read_csv(
        ROOT / "analysis/fig2/results/tables/"
        "fig2_e14_heterogeneity_heatmap.csv")
    cells = cells.sort_values("cell_order").reset_index(drop=True)
    cells["cluster"] = cells["cluster"].astype(str)
    heat["cluster"] = heat["cluster"].astype(str)
    genes = (heat.sort_values("gene_order")["gene"]
             .drop_duplicates().tolist())
    mat = heat.pivot(index="gene", columns="cell", values="z")
    mat = mat.reindex(index=genes, columns=cells["cell"].tolist())
    gene_cluster = (heat.drop_duplicates("gene")
                    .set_index("gene")["cluster"].reindex(genes))

    clusters = sorted(cells["cluster"].unique(), key=int)
    colors = {
        "0": "#4C78A8",
        "1": "#F58518",
        "2": "#54A24B",
        "3": "#E45756",
        "4": "#B279A2",
    }
    if set(clusters) != set(colors):
        raise ValueError(f"unexpected E14 clusters: {clusters}")

    fig = plt.figure(figsize=(7.6, 3.55))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.0, 1.48], wspace=0.07,
        left=0.06, right=0.96, top=0.88, bottom=0.17)

    ax = fig.add_subplot(gs[0, 0])
    for c in clusters:
        sub = cells[cells.cluster == c]
        ax.scatter(
            sub["umap_1"], sub["umap_2"], s=1.8, color=colors[c],
            linewidth=0, alpha=0.9,
            label=f"C{c} (n={len(sub)})", rasterized=True)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP_1")
    ax.set_ylabel("UMAP_2")
    ax.legend(
        loc="lower right", frameon=False, fontsize=5.4,
        handletextpad=0.1, borderpad=0.1, labelspacing=0.22,
        markerscale=2.8)
    panel_text(ax, "a", "E14 mESC, 1,526 cells")

    axh = fig.add_subplot(gs[0, 1])
    im = axh.imshow(
        mat.values, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2,
        interpolation="nearest", rasterized=True)
    axh.set_yticks(np.arange(len(genes)))
    axh.set_yticklabels(genes, fontsize=5.4)
    for tick, c in zip(axh.get_yticklabels(), gene_cluster):
        tick.set_color(colors[str(c)])
    axh.set_xticks([])
    axh.set_xlabel("cells, ordered by cluster", fontsize=6.4)
    for boundary in np.cumsum(
            [np.sum(cells.cluster.values == c) for c in clusters[:-1]]):
        axh.axvline(boundary - 0.5, color="white", lw=0.6)
    strip = axh.inset_axes([0, 1.006, 1, 0.034])
    codes = cells["cluster"].astype(int).values
    strip.imshow(
        codes[None, :], aspect="auto",
        cmap=ListedColormap([colors[c] for c in clusters]),
        vmin=-0.5, vmax=len(clusters) - 0.5)
    strip.set_axis_off()
    cbar = fig.colorbar(im, ax=axh, fraction=0.026, pad=0.012)
    cbar.set_label("z-score", fontsize=6.0)
    cbar.ax.tick_params(labelsize=5.6)
    panel_text(axh, "b", "Cluster markers")

    save(fig, "SuppFig_S1_e14_heterogeneity")


# ---------------------------------------------------------------------------
# S2  Denoising strict-null controls
# ---------------------------------------------------------------------------
def fig_s2_denoise_controls():
    d = pd.read_csv(ROOT / "analysis/fig2/denoising/results/tables/"
                    "fig3_summary.csv")
    datasets = ["nasc_seq2", "e14", "pbmc", "pancreas"]
    methods = ["BurstKin", "SAVER", "ALRA", "DCA", "raw", "MAGIC"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1),
                             gridspec_kw={"width_ratios": [1.05, 1.0],
                                          "wspace": 0.32})
    ax = axes[0]
    for m in methods:
        sub = d[d.method == m]
        ax.scatter(sub["null"], sub["real"], s=30, color=METHOD_COLORS[m],
                   edgecolor="white", linewidth=0.5, label=m, zorder=3)
    lim = 0.45
    ax.plot([0, lim], [0, lim], color="#718096", lw=0.7, ls="--", zorder=1)
    for _, r in d[d.method == "BurstKin"].iterrows():
        ax.annotate(DATASET_LABELS[r.dataset], (r["null"], r["real"]),
                    xytext=(3, 3), textcoords="offset points",
                    fontsize=5.6, color="#4A5568")
    ax.set_xlim(-0.01, lim)
    ax.set_ylim(-0.01, lim)
    ax.set_xlabel("strict-null median |r|")
    ax.set_ylabel("real median |r|")
    ax.legend(loc="lower right", frameon=False, handletextpad=0.2,
              borderpad=0.2, labelspacing=0.25)
    panel_text(ax, "a", "Real versus strict null")

    ax = axes[1]
    mat = d.pivot(index="dataset", columns="method", values="gap")
    mat = mat.reindex(index=datasets, columns=methods)
    im = ax.imshow(mat.values, cmap="RdBu_r", vmin=-0.08, vmax=0.32,
                   aspect="auto")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=35, ha="right")
    ax.set_yticks(range(len(datasets)))
    ax.set_yticklabels([DATASET_LABELS[x] for x in datasets])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=5.6,
                    color="white" if abs(v) > 0.22 else "#1A202C")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("real − null", fontsize=6.6)
    cb.ax.tick_params(labelsize=6)
    panel_text(ax, "b", "Net recovery")
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.16, top=0.90)
    save(fig, "SuppFig_S2_denoise_controls")


# ---------------------------------------------------------------------------
# S3  NASC transition matrix and edge details
# ---------------------------------------------------------------------------
def fig_s3_nasc_edges():
    trans = pd.read_csv(
        ROOT / "analysis/fig3/nasc/results/tables/"
        "transition_matrix_burstkin.csv", index_col=0)
    edges = pd.read_csv(
        ROOT / "analysis/fig3/nasc/tables/paga_edges_direction_t0.05.csv")
    keep = ["C0-C1", "C0-C3", "C1-C3", "C2-C5", "C0-C4"]
    edges = edges[edges["pair"].isin(keep)].copy()

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2),
                             gridspec_kw={"width_ratios": [1.0, 1.05],
                                          "wspace": 0.36})
    ax = axes[0]
    im = ax.imshow(trans.values, cmap="Blues", vmin=0, vmax=1,
                   aspect="equal")
    ax.set_xticks(range(trans.shape[1]))
    ax.set_xticklabels(trans.columns, fontsize=6.3)
    ax.set_yticks(range(trans.shape[0]))
    ax.set_yticklabels(trans.index, fontsize=6.3)
    ax.set_xlabel("target")
    ax.set_ylabel("source")
    for i in range(trans.shape[0]):
        for j in range(trans.shape[1]):
            v = trans.values[i, j]
            if v >= 0.02:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=4.7,
                        color="white" if v > 0.55 else "#1A202C")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("transition probability", fontsize=6.6)
    cb.ax.tick_params(labelsize=6)
    panel_text(ax, "a", "NASC transition matrix")

    ax = axes[1]
    rows = []
    for _, r in edges.iterrows():
        a, b = r["pair"].split("-")
        direction = str(r["direction_clusters"])
        if "->" not in direction:
            direction = str(r["preferred_direction_clusters"])
        src, dst = direction.split("->")
        if src == a:
            fwd, rev = float(r["E_ab"]), float(r["E_ba"])
        else:
            fwd, rev = float(r["E_ba"]), float(r["E_ab"])
        rows.append((f"{src}→{dst}", fwd, rev, float(r["ratio"])))
    rows.sort(key=lambda x: x[1], reverse=True)
    y = np.arange(len(rows))
    for i, (lab, fwd, rev, ratio) in enumerate(rows):
        ax.barh(i, fwd, height=0.62, color="#2F855A", zorder=2,
                label="forward" if i == 0 else None)
        ax.barh(i, rev, left=fwd, height=0.32, color="#A0AEC0", zorder=3,
                label="reverse" if i == 0 else None)
        ax.text(fwd + rev + 0.025, i, f"{ratio:.2f}", va="center",
                fontsize=6.4, color="#2D3748")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.8)
    ax.set_xlim(0, 1.45)
    ax.set_xlabel("enrichment E")
    ax.legend(loc="lower right", frameon=False)
    panel_text(ax, "b", "Retained NASC edges")
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.15, top=0.90)
    save(fig, "SuppFig_S3_nasc_edges")


# ---------------------------------------------------------------------------
# S4  Five-dataset benchmark detail
# ---------------------------------------------------------------------------
def fig_s4_benchmark_detail():
    base = _analysis_dir("benchmark", "benchmark") / "tables/final"
    auc = pd.read_csv(base / "auc_by_dataset.csv").set_index("dataset")
    cbdir = pd.read_csv(base / "cbdir_by_dataset.csv").set_index("dataset")
    pooled = pd.read_csv(base / "pooled_macro.csv").rename(
        columns={"auc": "AUC"})
    auc = auc.reindex(index=DATASET_ORDER, columns=METHOD_ORDER)
    cbdir = cbdir.reindex(index=DATASET_ORDER, columns=METHOD_ORDER)

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.4),
                             gridspec_kw={"width_ratios": [1.35, 1.0],
                                          "height_ratios": [1.0, 1.0],
                                          "wspace": 0.30, "hspace": 0.38})
    for ax, mat, title, letter, cmap in (
        (axes[0, 0], auc, "AUC by dataset", "a", "magma"),
        (axes[0, 1], cbdir, "CBDir by dataset", "b", "viridis"),
    ):
        im = ax.imshow(mat.values, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(METHOD_ORDER)))
        ax.set_xticklabels([METHOD_DISPLAY[m] for m in METHOD_ORDER],
                           rotation=35, ha="right")
        ax.set_yticks(range(len(DATASET_ORDER)))
        ax.set_yticklabels([DATASET_DISPLAY[d] for d in DATASET_ORDER])
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=5.3,
                        color="white" if v < 0.35 else "#111111")
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.ax.tick_params(labelsize=5.6)
        panel_text(ax, letter, title)

    for ax, metric, title, letter in (
        (axes[1, 0], "AUC", "Pooled and macro AUC", "c"),
        (axes[1, 1], "CBDir", "Pooled and macro CBDir", "d"),
    ):
        p = pooled[pooled["dataset"].isin(["POOLED", "MACRO"])]
        p = p.pivot(index="method", columns="dataset", values=metric)
        p = p.reindex(METHOD_ORDER)
        x = np.arange(len(METHOD_ORDER))
        ax.bar(x - 0.18, p["POOLED"], width=0.34, color="#2F855A",
               label="pooled")
        ax.bar(x + 0.18, p["MACRO"], width=0.34, color="#A0AEC0",
               label="macro")
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_DISPLAY[m] for m in METHOD_ORDER],
                           rotation=35, ha="right")
        ymax = 1.05 if metric == "AUC" else 0.36
        ax.set_ylim(0, ymax)
        ax.set_ylabel(metric)
        ax.legend(loc="upper right", frameon=False, ncol=1)
        for i, m in enumerate(METHOD_ORDER):
            ax.text(x[i] - 0.18, p.loc[m, "POOLED"] + ymax * 0.012,
                    f"{p.loc[m, 'POOLED']:.2f}", ha="center",
                    fontsize=4.8)
            ax.text(x[i] + 0.18, p.loc[m, "MACRO"] + ymax * 0.012,
                    f"{p.loc[m, 'MACRO']:.2f}", ha="center",
                    fontsize=4.8)
        panel_text(ax, letter, title)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.16, top=0.93)
    save(fig, "SuppFig_S3_benchmark_detail")


# ---------------------------------------------------------------------------
# S5  Full-atlas composition and known-edge sensitivity
# ---------------------------------------------------------------------------
def fig_s5_gastrulation_full():
    base = _analysis_dir("full_atlas", "full_atlas") / "tables"
    stage = pd.read_csv(base / "stage_composition_full_vs_sub300.csv")
    cell = pd.read_csv(base / "celltype_composition_full_vs_sub300.csv")
    known = pd.read_csv(base / "known29_full_vs_sub300.csv")
    stage_order = ["E6.5", "E6.75", "E7.0", "E7.25", "E7.5",
                   "E7.75", "E8.0", "E8.25", "E8.5"]
    stage = stage.set_index("stage").reindex(stage_order).reset_index()
    stage_colors = plt.cm.viridis(np.linspace(0.05, 0.92, len(stage_order)))

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.4),
                             gridspec_kw={"wspace": 0.36, "hspace": 0.42})
    ax = axes[0, 0]
    y = np.arange(2)
    for i, row in stage.iterrows():
        left_full = stage.loc[:i - 1, "full_frac"].sum() if i else 0.0
        left_sub = stage.loc[:i - 1, "sub300_frac"].sum() if i else 0.0
        ax.barh(y[0], row.full_frac, left=left_full, color=stage_colors[i],
                height=0.62, edgecolor="white", linewidth=0.4)
        ax.barh(y[1], row.sub300_frac, left=left_sub, color=stage_colors[i],
                height=0.62, edgecolor="white", linewidth=0.4)
        if row.full_frac > 0.07:
            ax.text(left_full + row.full_frac / 2, y[0], row.stage,
                    ha="center", va="center", fontsize=5.4, color="white")
        if row.sub300_frac > 0.07:
            ax.text(left_sub + row.sub300_frac / 2, y[1], row.stage,
                    ha="center", va="center", fontsize=5.4, color="white")
    ax.set_yticks(y)
    ax.set_yticklabels(["Full\n89,267", "Subsampled\n35,605"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("stage fraction")
    panel_text(ax, "a", "Stage composition")

    ax = axes[0, 1]
    x = cell["full_frac"].to_numpy()
    yv = cell["sub300_frac"].to_numpy()
    ax.scatter(x, yv, s=12, color="#2F855A", alpha=0.65,
               edgecolor="white", linewidth=0.3, zorder=3)
    lim = [0.0028, 0.22]
    ax.plot(lim, lim, color="#718096", lw=0.7, ls="--", zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("full-atlas cell-type fraction")
    ax.set_ylabel("subsampled cell-type fraction")
    for label in ("Epiblast", "Primitive Streak",
                  "Haematoendothelial progenitors", "Erythroid3"):
        row = cell[cell.celltype == label]
        if len(row):
            ax.annotate(label, (row.full_frac.iloc[0],
                                row.sub300_frac.iloc[0]),
                        xytext=(3, 2), textcoords="offset points",
                        fontsize=5.2, color="#2D3748")
    panel_text(ax, "b", "Cell-type composition")

    ax = axes[1, 0]
    categories = ["correct", "reverse", "undirected"]
    full_counts = [int((known.status_full == c).sum()) for c in categories]
    sub_counts = [int((known.status_sub300 == c).sum()) for c in categories]
    xpos = np.arange(len(categories))
    ax.bar(xpos - 0.18, full_counts, width=0.34, color="#4C72B0",
           label="full atlas")
    ax.bar(xpos + 0.18, sub_counts, width=0.34, color="#C44E52",
           label="subsampled")
    for i, (a, b) in enumerate(zip(full_counts, sub_counts)):
        ax.text(i - 0.18, a + 0.3, str(a), ha="center", fontsize=6.2)
        ax.text(i + 0.18, b + 0.3, str(b), ha="center", fontsize=6.2)
    ax.set_xticks(xpos)
    ax.set_xticklabels(categories)
    ax.set_ylabel("29 known edges")
    ax.set_ylim(0, 25)
    ax.legend(loc="upper right", frameon=False)
    panel_text(ax, "c", "Known-edge status")

    ax = axes[1, 1]
    order = ["correct", "reverse", "undirected"]
    mat = np.zeros((len(order), len(order)), dtype=int)
    for i, f in enumerate(order):
        for j, s in enumerate(order):
            mat[i, j] = int(((known.status_full == f)
                             & (known.status_sub300 == s)).sum())
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(mat.max(), 1),
              aspect="auto")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=25, ha="right")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center",
                    fontsize=7.5,
                    color="white" if mat[i, j] > mat.max() * 0.6
                    else "#1A202C")
    ax.set_xlabel("subsampled status")
    ax.set_ylabel("full-atlas status")
    panel_text(ax, "d", "Status concordance")
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.10, top=0.93)
    save(fig, "SuppFig_S8_gastrulation_full")


# ---------------------------------------------------------------------------
# S6  Arabidopsis root direction-score ROC and threshold sensitivity
# ---------------------------------------------------------------------------
def fig_s6_root_roc():
    C = _load_module("fig5_status_rule",
                     ROOT / "analysis/fig5/scripts/fig5_status_rule.py")
    from sklearn.metrics import roc_auc_score, roc_curve
    e = pd.read_csv(ROOT / "analysis/fig5/results/tables/"
                    "fig5_mem18_edges.csv")
    methods = ["BurstKin", "scVelo_stochastic", "scVelo_dynamical",
               "velocyto", "UniTVelo", "scVelo_deterministic",
               "TopicVelo", "cell2fate"]
    display = {
        "BurstKin": "BurstKin", "scVelo_stochastic": "scVelo (stoch.)",
        "scVelo_dynamical": "scVelo (dyn.)", "velocyto": "velocyto",
        "UniTVelo": "UniTVelo", "scVelo_deterministic": "scVelo (det.)",
        "TopicVelo": "TopicVelo", "cell2fate": "cell2fate",
    }
    colors = {
        "BurstKin": "#1A202C", "scVelo_stochastic": "#2B6CB0",
        "scVelo_dynamical": "#63B3ED", "velocyto": "#DD6B20",
        "UniTVelo": "#38A169", "scVelo_deterministic": "#90CDF4",
        "TopicVelo": "#805AD5", "cell2fate": "#D53F8C",
    }
    eps = 1e-6

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4))
    ax = axes[0]
    for m in methods:
        d = e[e.method == m]
        if len(d) != 18:
            continue
        s = np.log2((d.E_ab.values + eps) / (d.E_ba.values + eps))
        y = np.r_[np.ones(len(s)), np.zeros(len(s))]
        score = np.r_[s, -s]
        fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
        auc = roc_auc_score(y, score)
        ax.plot(fpr, tpr, color=colors[m],
                lw=1.8 if m == "BurstKin" else 1.2,
                label=f"{display[m]} ({auc:.2f})")
    ax.plot([0, 1], [0, 1], color="#A0AEC0", lw=0.8, ls="--")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("ROC of direction scores (18-edge MEM)")
    ax.legend(fontsize=6.2, frameon=False, loc="lower right")
    panel_text(ax, "a", "Direction-score ROC")

    ax = axes[1]
    ths = np.linspace(1.0, 3.0, 81)
    for m in methods:
        d = e[e.method == m]
        if len(d) != 18:
            continue
        y = np.array([sum(C.status_e(a, b, rule=t)[0] == "correct"
                          for a, b in zip(d.E_ab, d.E_ba)) for t in ths])
        ax.plot(ths, y, color=colors[m],
                lw=1.8 if m == "BurstKin" else 1.2, label=display[m])
    ax.axvline(1.3, color="#4A5568", lw=0.7, ls="--")
    ax.text(1.32, 17.2, "current 1.3", fontsize=6.5, color="#4A5568")
    ax.set_xlim(1.0, 3.0)
    ax.set_ylim(0, 18)
    ax.set_xlabel("E-ratio threshold")
    ax.set_ylabel("correct MEM edges (of 18)")
    ax.set_title("Correct edges vs threshold")
    ax.grid(axis="y", color="#E2E8F0", lw=0.5)
    panel_text(ax, "b", "Threshold sensitivity")
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.10, top=0.92)
    save(fig, "SuppFig_S4_root_roc")


# ---------------------------------------------------------------------------
# S7/S8  CellRank downstream comparisons
# ---------------------------------------------------------------------------
def _cellrank_counts(summary, readouts):
    rows = []
    for _, r in summary.iterrows():
        label = r["method"]
        if r["arm"] == "native":
            label = f"{label} (native)"
        rows.append((label, [int(r[c]) for c, _, _ in readouts]))
    return rows


def _cellrank_figure(summary, readouts, stem, title):
    rows = _cellrank_counts(summary, readouts)
    labels = [r[0] for r in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.6, max(3.2, 0.32 * len(rows) + 1.2)))
    left = np.zeros(len(rows))
    colors = ["#2F855A", "#C53030", "#A0AEC0"]
    names = ["correct", "reverse", "undirected"]
    for k, name in enumerate(names):
        vals = np.array([r[1][k] for r in rows], dtype=float)
        ax.barh(y, vals, left=left, color=colors[k], height=0.68,
                label=name)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.4)
    totals = [sum(r[1]) for r in rows]
    ax.set_xlabel("edges")
    ax.set_title(title, loc="left", fontweight="bold", pad=4)
    ax.legend(loc="lower right", frameon=False, ncol=3)
    for i, total in enumerate(totals):
        ax.text(total + 0.3, i, str(total), va="center", fontsize=5.6,
                color="#2D3748")
    ax.set_xlim(0, max(totals) * 1.10)
    fig.subplots_adjust(left=0.26, right=0.97, bottom=0.12, top=0.92)
    save(fig, stem)


def fig_s7_cellrank_gastrulation():
    s = pd.read_csv(_analysis_dir("cellrank_gastrulation",
                                  "cellrank_gastrulation")
                    / "results/tables/cellrank_summary.csv")
    readouts = [("T1_correct", "T1", "correct"),
                ("T1_reverse", "T1", "reverse"),
                ("T1_undirected", "T1", "undirected")]
    _cellrank_figure(s, readouts, "SuppFig_S5_cellrank_gastrulation",
                     "CellRank kernels on the gastrulation atlas (T1, 20 edges)")


def fig_s8_cellrank_arabidopsis():
    s = pd.read_csv(_analysis_dir("cellrank_arabidopsis",
                                  "cellrank_arabidopsis")
                    / "results/tables/cellrank_summary.csv")
    readouts = [("mem18_correct", "MEM18", "correct"),
                ("mem18_reverse", "MEM18", "reverse"),
                ("mem18_undirected", "MEM18", "undirected")]
    _cellrank_figure(s, readouts, "SuppFig_S6_cellrank_arabidopsis",
                     "CellRank kernels on the Arabidopsis root (MEM18, 18 edges)")


# ---------------------------------------------------------------------------
# S7  Simulation recovery and runtime
# ---------------------------------------------------------------------------
def fig_s9_identifiability():
    base = _analysis_dir("identifiability", "identifiability") / "tables"
    rec = pd.read_csv(base / "recovery.csv")
    scatter = pd.read_csv(base / "scatter.csv")
    runtime = pd.read_csv(base / "runtime_summary.csv")
    stages = pd.read_csv(base / "runtime_stages.csv")

    scenario_labels = {
        "smooth_nb2d": "smooth NB2D",
        "mean_only": "mean-only",
        "burst": "burst",
    }
    scenario_colors = {
        "smooth_nb2d": "#2F855A",
        "mean_only": "#A0AEC0",
        "burst": "#6B46C1",
    }
    target_labels = {
        "log_mu": "log mu",
        "log_r": "log r",
        "log_b": "log b",
    }
    targets = ["log_mu", "log_r", "log_b"]
    scenarios = ["smooth_nb2d", "mean_only", "burst"]

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.6),
                             gridspec_kw={"wspace": 0.34, "hspace": 0.40})
    ax = axes[0, 0]
    width = 0.24
    for k, scenario in enumerate(scenarios):
        vals, nulls, xs = [], [], []
        for i, target in enumerate(targets):
            lookup = target
            if scenario == "burst":
                # BP3 reports F/B; under the unified notation these are r/b.
                lookup = {"log_r": "log_F", "log_b": "log_B"}.get(
                    target, target)
            row = rec[(rec.scenario == scenario) & (rec.target == lookup)]
            if len(row):
                vals.append(float(row.pearson.iloc[0]))
                nulls.append(float(row.pearson_null_mean.iloc[0]))
                xs.append(i + (k - 1) * width)
        ax.bar(xs, vals, width=width, color=scenario_colors[scenario],
               label=scenario_labels[scenario])
        ax.scatter(xs, nulls, s=7, color="#1A202C", zorder=4,
                   linewidth=0)
    ax.axhline(0, color="#4A5568", lw=0.6)
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels([target_labels[t] for t in targets], rotation=25,
                       ha="right")
    ax.set_ylim(-0.10, 1.0)
    ax.set_ylabel("within-gene Pearson")
    ax.legend(loc="upper right", frameon=False, ncol=1)
    panel_text(ax, "a", "Simulation recovery")

    ax = axes[0, 1]
    for scenario in ("smooth_nb2d", "mean_only"):
        d = scatter[(scatter.scenario == scenario)
                    & (scatter.target == "log_r")].copy()
        if not len(d):
            continue
        for gene, sub in d.groupby("gene"):
            d.loc[sub.index, "true"] = sub["true"] - sub["true"].mean()
            d.loc[sub.index, "pred"] = sub["pred"] - sub["pred"].mean()
        ax.scatter(d["true"], d["pred"], s=5, alpha=0.28,
                   color=scenario_colors[scenario],
                   label=scenario_labels[scenario], linewidth=0)
    lim = [-1.8, 1.8]
    ax.plot(lim, lim, color="#718096", lw=0.7, ls="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("true log r (gene-centred)")
    ax.set_ylabel("predicted log r (gene-centred)")
    ax.legend(loc="upper left", frameon=False, markerscale=3)
    panel_text(ax, "b", "r-axis recovery")

    ax = axes[1, 0]
    keep = []
    for dataset, sub in runtime.groupby("dataset"):
        if dataset in ("gastrulation_full", "gastrulation_sub300"):
            row = sub[sub.stage == "pipeline_total"]
        else:
            row = sub[sub.stage == "component_sum"]
        if len(row):
            keep.append(row.iloc[0])
    rt = pd.DataFrame(keep)
    color_map = {
        "e14": "#4C72B0", "pancreas": "#4C72B0", "nasc_seq2": "#4C72B0",
        "pbmc": "#4C72B0",
        "nasc_velocity": "#2F855A", "gastrulation_sub300": "#6B46C1",
        "gastrulation_full": "#6B46C1",
    }
    for _, row in rt.iterrows():
        ax.scatter(row.n_cells, row.seconds, s=36,
                   color=color_map.get(row.dataset, "#4A5568"),
                   edgecolor="white", linewidth=0.4, zorder=3)
        label = row.dataset.replace("gastrulation_", "")
        label = {"sub300": "subsampled", "full": "full"}.get(label, label)
        ax.annotate(label, (row.n_cells, row.seconds), xytext=(3, 3),
                    textcoords="offset points", fontsize=5.4,
                    color="#2D3748")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("cells")
    ax.set_ylabel("wall time (s)")
    panel_text(ax, "c", "Runtime")

    ax = axes[1, 1]
    d = stages[(stages.dataset == "gastrulation_full")
               & (stages.stage != "pipeline_total")].copy()
    d = d.sort_values("seconds")
    ax.barh(np.arange(len(d)), d["seconds"], color="#6B46C1", height=0.62)
    ax.set_yticks(np.arange(len(d)))
    ax.set_yticklabels(d["stage"].str.replace("_", " "))
    ax.set_xlabel("seconds")
    panel_text(ax, "d", "Full-atlas stages")

    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.10, top=0.93)
    save(fig, "SuppFig_S7_identifiability")


# ---------------------------------------------------------------------------
# S2  NB2D effective parameters versus 4sU ML estimates
# ---------------------------------------------------------------------------
def fig_s10_burst_agreement():
    base = _analysis_dir("burst_agreement", "burst_agreement") / "tables"
    d = pd.read_csv(base / "burst_agreement_4su.csv")
    d["r_denoise_all"] = d["mu_denoise_all"] / d["b_denoise_all"]
    s = pd.read_csv(base / "burst_agreement_summary_raw_rb.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.9),
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.05],
                                          "wspace": 0.34})
    for ax, xcol, ycol, title, letter, color in (
        (axes[0], "F_ML", "r_denoise_all",
         "Effective burst frequency", "a", "#2F855A"),
        (axes[1], "B_ML", "b_denoise_all",
         "Effective burst size", "b", "#4C72B0"),
    ):
        x = pd.to_numeric(d[xcol], errors="coerce").to_numpy()
        y = pd.to_numeric(d[ycol], errors="coerce").to_numpy()
        keep = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        ax.scatter(x[keep], y[keep], s=2.2, alpha=0.16, color=color,
                   linewidth=0, rasterized=True)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("4sU ML estimate")
        ax.set_ylabel("NB2D effective value")
        panel_text(ax, letter, title)

    ax = axes[2]
    ids = ["P1_primary_r", "PC1_partial_r_avg_expr",
           "P2_primary_b", "PC2_partial_b_avg_expr", "P3_primary_mu"]
    labels = ["r", "r | expr", "b", "b | expr", "mu"]
    colors = ["#2F855A", "#9AE6B4", "#4C72B0", "#A0AEC0", "#6B46C1"]
    rows = []
    for analysis_id in ids:
        row = s[s.analysis_id == analysis_id]
        if len(row):
            rows.append(row.iloc[0])
    rho = np.array([float(r.spearman_rho) for r in rows])
    lo = np.array([float(r.ci_lo) for r in rows])
    hi = np.array([float(r.ci_hi) for r in rows])
    x = np.arange(len(rows))
    ax.bar(x, rho, width=0.64, color=colors, yerr=[rho - lo, hi - rho],
           capsize=2.5, error_kw={"lw": 0.8, "capthick": 0.8})
    ax.axhline(0, color="#4A5568", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(-0.12, 1.0)
    ax.set_ylabel("Spearman rho")
    panel_text(ax, "c", "Rank agreement")
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.20, top=0.90)
    save(fig, "SuppFig_S2_burst_agreement")


FIGURES = [
    fig_s1_e14_heterogeneity,
    fig_s10_burst_agreement,
    fig_s4_benchmark_detail,
    fig_s6_root_roc,
    fig_s7_cellrank_gastrulation,
    fig_s8_cellrank_arabidopsis,
    fig_s9_identifiability,
    fig_s5_gastrulation_full,
]


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None,
                    help="output directory (default: analysis/si_figures/figures)")
    args = ap.parse_args()
    if args.out:
        OUT = Path(args.out).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in FIGURES:
        fn()


if __name__ == "__main__":
    main()
