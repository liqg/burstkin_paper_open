#!/usr/bin/env python3
"""Render Fig. 3 from the rebuilt metric tables.

Layout, colours, labels and annotations follow the original figure
(the earlier figure module) with scZN removed:

  a  real vs strict-null background |r|, four dataset panels
  b  net recovery (real - null) across datasets
  c  NASC representative gene pairs: Cisd2-Gsr and Rer1-Trappc4, four methods

Outputs
  figures/Fig3.png   300 dpi, RGB, opaque white
  figures/Fig3.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

import fig3_core as C

SUMMARY = C.TABLES / "fig3_summary.csv"
GP = C.TABLES / "gene_pairs.csv"

DS = C.DATASETS
DSLAB = C.DATASET_LABELS
METHODS = C.METHODS
COL = C.METHOD_COLORS
METHOD_LABELS = C.METHOD_LABELS
ORDER_B = C.ORDER_B
GP_METHODS = C.GENE_PAIR_METHODS
GENE_PAIRS = C.GENE_PAIRS

A_LIMIT = 0.48


def panel_a(fig, gs, d, limit):
    axes = []
    for j, ds in enumerate(DS):
        ax = fig.add_subplot(gs[0, j])
        axes.append(ax)
        ax.plot([0, limit], [0, limit], ls=(0, (2, 2)), color="#888888", lw=0.8)
        ax.fill_between([0, limit], [0, limit], [limit, limit],
                        color="#d62728", alpha=0.035, lw=0)
        sub = d[d.dataset == ds]
        for _, r in sub.iterrows():
            m = r.method
            ax.scatter(r["null"], r["real"], s=78 if m == "BurstKin" else 38,
                       color=COL[m],
                       edgecolor="black" if m == "BurstKin" else "white",
                       linewidth=0.9 if m == "BurstKin" else 0.4,
                       zorder=4 if m == "BurstKin" else 3)
        if j == 0:
            rb = sub[sub.method == "BurstKin"].iloc[0]
            ax.plot([rb["null"], rb["null"]], [rb["null"], rb["real"]],
                    color=COL["BurstKin"], lw=1.0, ls=":", zorder=2)
            ax.text(rb["null"] - 0.011, (rb["null"] + rb["real"]) / 2, "Δ",
                    color=COL["BurstKin"], fontsize=8.2, ha="right",
                    va="center")
        for m in (["BurstKin", "MAGIC", "DCA", "SAVER"] if j == 0
                  else ["BurstKin"]):
            r = sub[sub.method == m].iloc[0]
            dx, dy = 0.014, 0.016
            if m == "SAVER":
                dx, dy = 0.010, -0.035
            if m == "DCA":
                dx, dy = 0.018, -0.030
            if m == "MAGIC":
                dx, dy = 0.014, 0.020
            ax.text(r["null"] + dx, r["real"] + dy,
                    "BurstKin" if m == "BurstKin" else m,
                    fontsize=7.2 if m == "BurstKin" else 6.5,
                    color=COL[m] if m == "BurstKin" else "#333333",
                    fontweight="bold" if m == "BurstKin" else "normal",
                    zorder=5)
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([0, 0.2, 0.4])
        ax.set_yticks([0, 0.2, 0.4])
        ax.tick_params(labelsize=7.2, length=2.5, pad=2)
        ax.set_title(DSLAB[ds], fontsize=10.5, pad=6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#999999")
            ax.spines[s].set_linewidth(0.6)
        if j == 0:
            ax.text(0.40, 0.42, "real = null", rotation=45, fontsize=6.4,
                    color="#777777", ha="center", va="center")
            ax.text(0.055, 0.445, "recovery > artifact", fontsize=6.6,
                    color="#b2182b", ha="left", va="center")
        else:
            ax.set_yticklabels([])
    axes[0].set_ylabel("real background |r|\n(recovery)", fontsize=9)
    return axes


def panel_b(fig, gs, d, wins, xlim):
    ax = fig.add_subplot(gs[1, 0])
    means = d.groupby("method")["gap"].mean().reindex(ORDER_B)
    y = np.arange(len(ORDER_B))
    colors = [COL["BurstKin"] if m == "BurstKin" else "#d9d9d9" for m in ORDER_B]
    ax.barh(y, means.values, color=colors, edgecolor="none", height=0.62,
            zorder=2)
    for i, m in enumerate(ORDER_B):
        vals = d[d.method == m]["gap"].values
        off = np.linspace(-0.18, 0.18, len(vals))
        ax.scatter(vals, i + off, s=11,
                   color="#4d4d4d" if m != "BurstKin" else "#7f0000",
                   alpha=0.8, linewidth=0, zorder=4)
    ax.axvline(0, color="#333333", lw=0.8, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(["BurstKin" if m == "BurstKin" else m
                        for m in ORDER_B])
    for tick, m in zip(ax.get_yticklabels(), ORDER_B):
        if m == "BurstKin":
            tick.set_color(COL["BurstKin"])
            tick.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.set_xlabel("net recovery (real − strict null |r|)", fontsize=9)
    ax.tick_params(axis="x", labelsize=7.6, length=2.5)
    ax.tick_params(axis="y", labelsize=8.4, length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.set_title(f"BurstKin highest in {wins}/{len(DS)}", fontsize=10.5, pad=8,
                 loc="left")
    return ax


def panel_c(fig, gs):
    gp = pd.read_csv(GP)
    axes = []
    for i, pair in enumerate(GENE_PAIRS):
        g1, g2, rowlab = pair["gene1"], pair["gene2"], pair["label"]
        for j, m in enumerate(GP_METHODS):
            ax = fig.add_subplot(gs[i, j])
            axes.append(ax)
            sub = gp[(gp.gene1 == g1) & (gp.gene2 == g2) & (gp.method == m)]
            r = np.corrcoef(sub.x, sub.y)[0, 1]
            ax.scatter(sub.x, sub.y, s=1.2, color="#777777", alpha=0.25,
                       linewidth=0, rasterized=True)
            b, a = np.polyfit(sub.x, sub.y, 1)
            xpad = 0.06 * (sub.x.max() - sub.x.min() + 1e-9)
            ypad = 0.06 * (sub.y.max() - sub.y.min() + 1e-9)
            xlim = (sub.x.min() - xpad, sub.x.max() + xpad)
            ylim = (sub.y.min() - ypad, sub.y.max() + ypad)
            xx = np.linspace(xlim[0], xlim[1], 50)
            ax.plot(xx, a + b * xx, color=COL[m], lw=1.0)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(("BurstKin" if m == "BurstKin" else m),
                         fontsize=8.2, color=COL[m],
                         fontweight="bold" if m == "BurstKin" else "normal",
                         pad=3)
            ax.text(0.05, 0.94, f"r = {r:+.2f}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=7.4,
                    color=COL[m] if m == "BurstKin" else "#333333",
                    fontweight="bold" if m == "BurstKin" else "normal")
            if m == "BurstKin":
                ax.set_facecolor("#fff4f4")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color("#bbbbbb")
                ax.spines[s].set_linewidth(0.5)
            if j == 0:
                ax.set_ylabel(rowlab + f"\n{g1}–{g2}", fontsize=7.2,
                              rotation=0, ha="right", va="center",
                              labelpad=12)
    return axes


def export_rgb(src, dst, dpi=300):
    """Convert a matplotlib PNG to opaque RGB at 300 dpi."""
    im = Image.open(src)
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, format="PNG", dpi=(dpi, dpi))
    return im.size


def main():
    C.ensure_dirs()
    d = pd.read_csv(SUMMARY)
    # rank for panel b title
    wins = 0
    for ds in DS:
        sub = d[d.dataset == ds]
        if sub.sort_values("gap", ascending=False).iloc[0]["method"] == "BurstKin":
            wins += 1

    # panel a range: keep 0-0.56 unless the new data exceed it
    maxv = float(max(d["real"].max(), d["null"].max()))
    limit = A_LIMIT
    if maxv > A_LIMIT - 0.005:
        limit = float(np.ceil(maxv * 20) / 20)
    print(f"panel a: max |r| = {maxv:.4f}; axis limit = {limit:.2f} "
          f"({'unchanged' if limit == A_LIMIT else 'adjusted'})")

    gmin, gmax = float(d["gap"].min()), float(d["gap"].max())
    xlim = (-0.23, 0.33)
    nl = min(xlim[0], np.floor(gmin * 50) / 50)
    nr = max(xlim[1], np.ceil(gmax * 50) / 50)
    if (nl, nr) != xlim:
        print(f"panel b: gaps range [{gmin:.4f}, {gmax:.4f}]; "
              f"xlim {xlim} -> {(nl, nr)}")
        xlim = (nl, nr)

    fig = plt.figure(figsize=(14.2, 8.4))
    outer = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.45],
                             width_ratios=[0.95, 1.55],
                             hspace=0.55, wspace=0.18)
    top = outer[0, :].subgridspec(1, len(DS), wspace=0.28)
    bottom_right = outer[1, 1].subgridspec(2, 4, wspace=0.16, hspace=0.30)
    axes_a = panel_a(fig, top, d, limit)
    ax_b = panel_b(fig, outer, d, wins, xlim)
    axes_c = panel_c(fig, bottom_right)

    handles = [Line2D([0], [0], marker="o", color="none",
                      markerfacecolor=COL[m],
                      markeredgecolor="black" if m == "BurstKin" else "white",
                      markersize=7 if m == "BurstKin" else 5.5,
                      label=METHOD_LABELS.get(m, m))
               for m in METHODS]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False,
               fontsize=8.2, bbox_to_anchor=(0.5, 0.985), handletextpad=0.3,
               columnspacing=1.0)
    axes_a[0].text(-0.10, 1.10, "a", transform=axes_a[0].transAxes,
                   fontsize=14, fontweight="bold", ha="left", va="bottom")
    ax_b.text(-0.10, 1.04, "b", transform=ax_b.transAxes,
              fontsize=14, fontweight="bold", ha="left", va="bottom")
    axes_c[0].text(-0.10, 1.06, "c", transform=axes_c[0].transAxes,
                   fontsize=14, fontweight="bold", ha="left", va="bottom")
    fig.text(0.5, 0.585,
             "strict-null background |r|  →  manufactured correlation",
             ha="center", va="top", fontsize=9.2)
    fig.text(0.79, 0.052, "axes scaled per panel", ha="center", va="bottom",
             fontsize=6.2, color="#777777")
    fig.subplots_adjust(top=0.93, bottom=0.08, left=0.065, right=0.985)

    tmp_png = Path("/tmp") / "Fig3_render.png"
    fig.savefig(tmp_png, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(C.FIGURES / "Fig3.pdf", facecolor="white",
                bbox_inches="tight")
    size = export_rgb(tmp_png, C.FIGURES / "Fig3.png")
    plt.close(fig)
    print(f"saved {C.FIGURES / 'Fig3.png'} ({size[0]}x{size[1]} px, 300 dpi RGB)")
    print(f"saved {C.FIGURES / 'Fig3.pdf'}")
    with open(C.TABLES / "figure_meta.json", "w") as fh:
        json.dump(dict(panel_a_max=maxv, panel_a_limit=limit,
                       panel_b_gap_min=gmin, panel_b_gap_max=gmax,
                       panel_b_xlim=list(xlim), burstkin_wins=wins),
                  fh, indent=2)


if __name__ == "__main__":
    main()
