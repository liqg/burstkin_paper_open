#!/usr/bin/env python3
"""Merged Fig. 3.

a/b  NASC UMAP/velocity + transition matrix/table
c    per-dataset CBDir rank matrix (8 methods x 5 datasets)
d    pooled CBDir bar
e    per-dataset AUC rank matrix
f    pooled AUC bar

Uses the NASC panel functions from ../nasc/scripts/09_fig3_nasc.py
and the frozen official-protocol per-dataset/pooled scores (no macro values).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
NASC = HERE.parent / "nasc" / "scripts"
sys.path.insert(0, str(NASC))
import nasc_common as C  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "nasc_fig3", NASC / "09_fig3_nasc.py")
NASC_FIG3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NASC_FIG3)

PROTOCOL = HERE.parents[1] / "benchmark" / "tables" / "final"
POOLED = PROTOCOL / "pooled_macro.csv"
UNCERTAINTY = PROTOCOL / "benchmark_uncertainty.csv"
AUC_BY = PROTOCOL / "auc_by_dataset.csv"
CBDIR_BY = PROTOCOL / "cbdir_by_dataset.csv"
OUT_PNG = HERE.parent / "figures" / "Fig3.png"
(HERE.parent / "figures").mkdir(parents=True, exist_ok=True)
OUT_PDF = HERE.parent / "figures" / "Fig3.pdf"

DATASETS = ["pancreas", "dentategyrus", "erythroid", "gastrulation",
            "bonemarrow"]
DISPLAY = {
    "BurstKin": "BurstKin",
    "scVelo": "scVelo (stoch.)",
    "scVelo_deterministic": "scVelo (det.)",
    "scVelo_dynamical": "scVelo (dyn.)",
    "velocyto": "velocyto",
    "UniTVelo": "UniTVelo",
    "cell2fate": "cell2fate",
    "TopicVelo": "TopicVelo",
}
COLORS = {
    "BurstKin": "#C44E52",
    "scVelo": "#4C72B0",
    "scVelo_deterministic": "#7FA6CF",
    "scVelo_dynamical": "#8DA0CB",
    "velocyto": "#8172B3",
    "UniTVelo": "#DD8452",
    "cell2fate": "#55A868",
    "TopicVelo": "#8C8C8C",
}


def yaxis_left(fig, ax, renderer):
    xs = [lab.get_window_extent(renderer).x0
          for lab in ax.get_yticklabels()
          if lab.get_visible() and lab.get_text()]
    if not xs:
        xs = [ax.get_window_extent(renderer).x0]
    return fig.transFigure.inverted().transform((min(xs), 0))[0]


def rank_matrix(ax, data, pooled, metric, title, missing=()):
    """8 methods x 5 datasets, cell = min-rank/value; ties marked *."""
    order = pooled.sort_values(metric, ascending=False)["method"].tolist()
    wide = data.set_index("dataset").loc[DATASETS, order]
    ranks = wide.rank(axis=1, ascending=False, method="min")
    ties = wide.apply(lambda row: row.duplicated(keep=False), axis=1)
    rm = ranks.T.values
    vm = wide.T.values
    tm = ties.T.values

    ax.imshow(rm, cmap="Blues_r", vmin=1, vmax=8, aspect="auto")
    for i, method in enumerate(order):
        for j, ds in enumerate(DATASETS):
            rank = int(rm[i, j])
            mark = "*" if tm[i, j] else ""
            extra = "†" if (method, ds) in missing else ""
            ax.text(j, i, f"{rank}{mark}{extra}/{vm[i, j]:.3f}",
                    ha="center", va="center", fontsize=7.0,
                    color="white" if rank <= 3 else "#222222")
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels(DATASETS, rotation=25, ha="right", fontsize=6.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{k + 1}. {DISPLAY.get(m, m)}"
                        for k, m in enumerate(order)], fontsize=7.0)
    ax.set_xticks(np.arange(-0.5, len(DATASETS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0)
    ax.add_patch(Rectangle((-0.5, -0.5), len(DATASETS), 1, fill=False,
                           edgecolor="#C44E52", linewidth=1.5,
                           clip_on=False))
    ax.set_title(title, fontsize=9.5, pad=6)


def pooled_panel(ax, values, score_col, title, xlabel, xmax,
                 uncertainty=None, unc_metric=None):
    d = values.sort_values(score_col, ascending=True).reset_index(drop=True)
    n = len(d)
    y = np.arange(n)
    colors = [COLORS.get(m, "#8C8C8C") for m in d["method"]]
    ax.barh(y, d[score_col], height=0.68, color=colors, alpha=0.92,
            edgecolor="white", linewidth=0.4)

    ci_low = ci_high = None
    if uncertainty is not None and unc_metric is not None:
        u = (uncertainty[uncertainty["metric"] == unc_metric]
             .set_index("method"))
        low, high = [], []
        for m, v in zip(d["method"], d[score_col]):
            if m in u.index:
                low.append(float(u.loc[m, "ci_low"]))
                high.append(float(u.loc[m, "ci_high"]))
            else:
                low.append(v)
                high.append(v)
        ci_low = np.asarray(low)
        ci_high = np.asarray(high)
        xerr = np.vstack([np.maximum(0, d[score_col] - ci_low),
                          np.maximum(0, ci_high - d[score_col])])
        ax.errorbar(d[score_col], y, xerr=xerr, fmt="none",
                    ecolor="#444444", elinewidth=0.8,
                    capsize=2.0, capthick=0.8, zorder=3)

    labels = [f"{n - i}. {DISPLAY.get(m, m)}"
              for i, m in enumerate(d["method"])]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.6)
    for yi, v, hi in zip(y, d[score_col],
                         ci_high if ci_high is not None else d[score_col]):
        ax.text(hi + 0.014 * xmax, yi, f"{v:.3f}", va="center",
                fontsize=7.0, color="#222222")
    xmax_eff = xmax
    if ci_high is not None:
        xmax_eff = max(xmax_eff, float(np.nanmax(ci_high)) + 0.06 * xmax)
    ax.set_xlim(0, xmax_eff)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_title(title, fontsize=9.5, pad=6)
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    umap, vemb, clusters, M, paga = NASC_FIG3.load_data()
    pooled = pd.read_csv(POOLED)
    pooled = pooled[pooled["scope"].astype(str).str.lower() == "pooled"].copy()
    uncertainty = pd.read_csv(UNCERTAINTY)
    uncertainty = uncertainty[
        uncertainty["analysis"] == "pooled_edge_bootstrap"].copy()
    auc = pd.read_csv(AUC_BY)
    cbdir = pd.read_csv(CBDIR_BY)
    if len(pooled) != 8:
        raise RuntimeError(f"expected 8 pooled methods, got {len(pooled)}")

    fig = plt.figure(figsize=(13.2, 11.2))
    # Separate top/bottom grids: the first row starts at the figure's left
    # edge; the bottom matrices keep a wider left margin for their row labels.
    top = fig.add_gridspec(
        1, 2, left=0.035, right=0.985, top=0.945, bottom=0.565,
        width_ratios=[1.30, 2.0], wspace=0.12)
    bot = fig.add_gridspec(
        2, 2, left=0.110, right=0.985, top=0.515, bottom=0.035,
        width_ratios=[1.30, 1.0], wspace=0.38, hspace=0.35)

    ax_a = NASC_FIG3.panel_a(fig, top[0, 0], umap, vemb, clusters,
                      compact_legend=True)
    ax_b = NASC_FIG3.panel_b(fig, top[0, 1], M, paga)

    ax_c = fig.add_subplot(bot[0, 0])
    ax_d = fig.add_subplot(bot[0, 1])
    ax_e = fig.add_subplot(bot[1, 0])
    ax_f = fig.add_subplot(bot[1, 1])

    rank_matrix(ax_c, cbdir, pooled, "CBDir", "CBDir rank",
                missing={("cell2fate", "bonemarrow")})
    pooled_panel(ax_d, pooled, "CBDir", "Pooled CBDir", "CBDir", 0.35,
                 uncertainty=uncertainty, unc_metric="pooled_cbdir")
    rank_matrix(ax_e, auc, pooled, "auc", "AUC rank")
    pooled_panel(ax_f, pooled, "auc", "Pooled AUC", "AUC", 1.0,
                 uncertainty=uncertainty, unc_metric="pooled_auc")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    gap = 0.012
    y = 0.975
    # a/c/e share one vertical left edge (the matrix row-label margin).
    left_x = min(yaxis_left(fig, ax_c, renderer),
                 yaxis_left(fig, ax_e, renderer)) - gap
    fig.text(left_x, y, "a", fontsize=18, fontweight="bold",
             va="top", ha="left")
    fig.text(yaxis_left(fig, ax_b, renderer) - gap, y, "b",
             fontsize=18, fontweight="bold", va="top", ha="left")
    for ax, letter in ((ax_c, "c"), (ax_e, "e")):
        fig.text(left_x, ax.get_position().y1 + 0.006, letter,
                 fontsize=18, fontweight="bold", va="bottom", ha="left")
    for ax, letter in ((ax_d, "d"), (ax_f, "f")):
        fig.text(yaxis_left(fig, ax, renderer) - gap,
                 ax.get_position().y1 + 0.006, letter,
                 fontsize=18, fontweight="bold", va="bottom", ha="left")

    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    fig.savefig(OUT_PDF, facecolor="white")
    plt.close(fig)
    Image.open(OUT_PNG).convert("RGB").save(OUT_PNG, dpi=(300, 300))
    C.log(f"Wrote {OUT_PNG} and {OUT_PDF}")


if __name__ == "__main__":
    main()
