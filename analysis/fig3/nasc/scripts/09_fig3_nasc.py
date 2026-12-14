#!/usr/bin/env python3
"""NASC-seq2 Fig. 3 layout.

Panels
------
a  UMAP + BurstKin velocity; clusters carry inferred cell-type abbreviations.
   The empty x band between the two UMAP islands is compressed for display
   (marked on the bottom spine); within-island geometry is unchanged.
b  left: transition matrix M; right top: direction-score formulas; right
   bottom: edge table (E_ab, E_ba, ΔE, ratio), including the weak C4->C0 exit

The panels intentionally contain no explanatory footnotes; definitions,
thresholds, caveats and the weak-edge call belong in the figure caption.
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
from matplotlib.colors import PowerNorm
from matplotlib.patches import Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nasc_common as C  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "nasc_figures", HERE / "05_figures.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)

TYPE = {
    "C0": "Fib-prog",
    "C1": "MyoFib",
    "C2": "Ten",
    "C3": "Sec-Fib",
    "C4": "Cyc",
    "C5": "Cyc-Ten",
    "C6": "Peri",
    "C7": "n.d.",
}
TABLE_EDGES = [
    ("C0", "C1"),
    ("C0", "C3"),
    ("C3", "C1"),
    ("C5", "C2"),
    ("C4", "C0"),  # weak exit: ΔE below 0.1
]
FORWARD = {(C.CLUSTERS.index(a), C.CLUSTERS.index(b))
           for a, b in TABLE_EDGES[:4]}
OUT_PNG = C.FIGURES / "Fig3_nasc.png"
OUT_PDF = C.FIGURES / "Fig3_nasc.pdf"


SOURCE_CSV = (HERE.parents[1] / "results/source_data/"
              "fig3a_umap_velocity.csv")


def load_data():
    field_path = C.RESULTS / "nasc_velo_field.npz"
    if field_path.exists():
        field = np.load(field_path, allow_pickle=True)
        umap = np.asarray(field["X_umap"], dtype=np.float64)
        vemb = np.asarray(field["velocity_umap"], dtype=np.float64)
        clusters = np.asarray(field["cluster8"], dtype=str)
    else:
        d = pd.read_csv(SOURCE_CSV)
        umap = d[["umap1", "umap2"]].to_numpy(dtype=np.float64)
        vemb = d[["velocity_umap1", "velocity_umap2"]].to_numpy(
            dtype=np.float64)
        clusters = d["cluster"].astype(str).to_numpy()
    M = pd.read_csv(C.TABLES / "transition_matrix_burstkin.csv", index_col=0)
    paga = pd.read_csv(HERE.parent / "tables" /
                       "paga_edges_direction_t0.05.csv")
    return umap, vemb, clusters, M, paga


def orient_edge(paga, a, b):
    """E_ab and E_ba for the requested orientation a -> b."""
    row = paga[((paga.cluster_a == a) & (paga.cluster_b == b)) |
               ((paga.cluster_a == b) & (paga.cluster_b == a))].iloc[0]
    if row.cluster_a == a:
        return float(row.E_ab), float(row.E_ba)
    return float(row.E_ba), float(row.E_ab)


def compress_x_gap(x, vx, target=2.0):
    """Collapse the largest empty x interval to `target` data units.

    A UMAP has no quantitative x/y scale, and this embedding leaves a wide
    empty band between the two islands.  Compressing only that empty band
    keeps every within-island geometry and velocity direction unchanged;
    the right island is translated.  Returns the new x, x-velocity and the
    (lo, hi, target) interval so the panel can mark the compressed axis.
    """
    xs = np.sort(x)
    k = int(np.argmax(np.diff(xs)))
    lo, hi = float(xs[k]), float(xs[k + 1])
    slope = target / (hi - lo)
    x2 = np.where(x < lo, x,
                  np.where(x > hi, x - (hi - lo) + target,
                           lo + (x - lo) * slope))
    vx2 = vx * np.where((x > lo) & (x < hi), slope, 1.0)
    return x2, vx2, (lo, hi, target)


# ---------------------------------------------------------------------------
# a  UMAP + velocity
# ---------------------------------------------------------------------------
def panel_a(fig, subspec, umap, vemb, clusters, compact_legend=False):
    # The UMAP is much wider than tall.  Compress the empty band between the
    # two islands (within-island geometry is untouched), then give the axis a
    # matching box so the plot fills the cell; the legend sits below it.
    x2, vx2, brk = compress_x_gap(umap[:, 0], vemb[:, 0], target=2.0)
    umap = np.column_stack([x2, umap[:, 1]])
    vemb = np.column_stack([vx2, vemb[:, 1]])

    # The standalone NASC figure has a narrow a slot and needs a taller
    # legend row; the merged Fig3 gives a more width, so the legend can be
    # compact and the UMAP takes the freed height.
    heights = ([0.02, 1.0, 0.22, 0.02] if compact_legend
               else [0.05, 1.0, 0.32, 0.12])
    sub = subspec.subgridspec(4, 1, height_ratios=heights, hspace=0.0)
    ax = fig.add_subplot(sub[1])
    lax = fig.add_subplot(sub[2])

    for c in C.CLUSTERS:
        m = clusters == c
        label = c if c in ("C6", "C7") else f"{c} {TYPE[c]}"
        ax.scatter(umap[m, 0], umap[m, 1],
                   s=4 if c not in ("C6", "C7") else 8,
                   alpha=0.55, color=F.CLUSTER_COLORS[c], linewidths=0,
                   rasterized=True, label=label)

    F.grid_quiver(
        ax, umap[:, 0], umap[:, 1], vemb[:, 0], vemb[:, 1],
        bins=23, sigma=1.1, width=0.0022, headwidth=4.4,
        headlength=5.6, headaxislength=5.0, alpha=0.75)

    for c in ("C4", "C5"):
        pts = umap[clusters == c]
        poly = F.robust_hull(pts)
        ax.plot(poly[:, 0], poly[:, 1], color=F.CLUSTER_COLORS[c],
                linewidth=2.4, linestyle="--", zorder=8)
        center = pts.mean(axis=0)
        ax.text(center[0], center[1], f"{c} {TYPE[c]}", fontsize=10,
                fontweight="bold", color=F.CLUSTER_COLORS[c],
                ha="center", va="center", zorder=9,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          edgecolor="none", alpha=0.80))

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title("NASC-seq2 fibroblast velocity", fontsize=9.5, pad=6)

    # Axis-break cue at the compressed (empty) x interval.  The caption and
    # notes state that this band carries no cells and is compressed for
    # display; no within-island distance is changed.
    lo, hi, target = brk
    ax.autoscale_view()
    x0, x1 = ax.get_xlim()
    xf = (lo + target / 2 - x0) / (x1 - x0)
    ax.plot((xf - 0.006, xf + 0.006), (0, 0),
            transform=ax.transAxes, color="white", lw=2.6,
            clip_on=False, zorder=19)
    for dx in (-0.005, 0.003):
        ax.plot((xf + dx, xf + dx + 0.008), (-0.010, 0.010),
                transform=ax.transAxes, color="#333333", lw=0.9,
                clip_on=False, zorder=20, solid_capstyle="butt")

    handles, labels = ax.get_legend_handles_labels()
    lax.axis("off")
    lax.legend(handles, labels, loc="upper left", ncol=2, frameon=False,
               fontsize=6.8, markerscale=2.0, handletextpad=0.35,
               columnspacing=1.2, borderaxespad=0.0)
    return ax


# ---------------------------------------------------------------------------
# b  M matrix + formulas + four-edge table
# ---------------------------------------------------------------------------
def panel_b(fig, subspec, M, paga):
    sub = subspec.subgridspec(1, 2, width_ratios=[1.12, 1.0],
                              wspace=0.22)
    ax = fig.add_subplot(sub[0])
    fax = fig.add_subplot(sub[1])

    labels = [f"C{i}" for i in range(6)]
    M6 = M.loc[labels, labels].to_numpy(dtype=float)
    im = ax.imshow(M6, cmap="Blues",
                   norm=PowerNorm(gamma=0.55, vmin=0, vmax=1.0))
    for i in range(6):
        for j in range(6):
            v = M6[i, j]
            if v >= 0.1:
                txt = f"{v:.2f}"
            elif v >= 0.005:
                txt = f"{v:.3f}"
            else:
                txt = "0"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.2,
                    color="white" if v > 0.45 else "#222222")

    for i in range(6):
        for j in range(6):
            if i == j or M6[i, j] <= 0.05:
                continue
            if (i, j) in FORWARD:
                ec, ls, lw = "#111111", "-", 2.0
            else:
                ec, ls, lw = "#666666", (0, (3, 2)), 1.5
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor=ec, linewidth=lw,
                                   linestyle=ls, zorder=6))

    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels([f"C{i}\n{TYPE[f'C{i}']}" for i in range(6)],
                       fontsize=7.2)
    ax.set_yticklabels([f"C{i}\n{TYPE[f'C{i}']}" for i in range(6)],
                       fontsize=7.2)
    ax.set_anchor("N")
    ax.set_title("Transition matrix M", fontsize=10, pad=6)
    # Place the colorbar immediately below the square matrix, not at the
    # bottom of the full (taller) subplot cell.
    pos = ax.get_position()
    h_in = fig.get_figheight()
    cax = fig.add_axes([pos.x0, pos.y0 - 0.52 / h_in,
                        pos.width, 0.09 / h_in])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal",
                        ticks=[0, 0.05, 0.1, 0.25, 0.5, 1.0])
    cbar.set_label(r"$M$", fontsize=8, labelpad=2)
    cbar.ax.tick_params(labelsize=6.3)

    # ---- formulas and table (one compact column) -----------------------
    fax.axis("off")
    fax.set_xlim(0, 1)
    fax.set_ylim(0, 1)
    fax.text(0.0, 0.96, "Direction score", fontsize=9.8, va="top")
    fax.text(0.0, 0.89, r"$M_{ab}=n_{a\to b}/n_a$", fontsize=10.2,
             va="top")
    fax.text(0.0, 0.83, r"$E_{ab}=M_{ab}/f_b,\ \ f_b=n_b/N$",
             fontsize=10.2, va="top")
    fax.text(0.0, 0.77, r"$\Delta E=E_{ab}-E_{ba}$", fontsize=10.2,
             va="top")

    xs = {"edge": 0.00, "eab": 0.22, "eba": 0.44, "diff": 0.66,
          "ratio": 0.88}
    y0 = 0.66
    dy = 0.090
    fax.text(xs["edge"], y0, "Direction", fontsize=8.2)
    fax.text(xs["eab"], y0, r"$E_{ab}$", fontsize=8.2)
    fax.text(xs["eba"], y0, r"$E_{ba}$", fontsize=8.2)
    fax.text(xs["diff"], y0, r"$\Delta E$", fontsize=8.2)
    fax.text(xs["ratio"], y0, "Ratio", fontsize=8.2)

    for k, (a, b) in enumerate(TABLE_EDGES):
        e_ab, e_ba = orient_edge(paga, a, b)
        delta = e_ab - e_ba
        ratio = max(e_ab, e_ba) / min(e_ab, e_ba)
        y = y0 - (k + 1) * dy
        fax.text(xs["edge"], y, f"{a}→{b}", fontsize=8.2, va="center")
        fax.text(xs["eab"], y, f"{e_ab:.2f}", fontsize=8.2, va="center")
        fax.text(xs["eba"], y, f"{e_ba:.2f}", fontsize=8.2, va="center")
        fax.text(xs["diff"], y, f"{delta:.3f}", fontsize=8.2,
                 va="center")
        fax.text(xs["ratio"], y, f"{ratio:.2f}", fontsize=8.2,
                 va="center")
    return ax


# ---------------------------------------------------------------------------
def main():
    umap, vemb, clusters, M, paga = load_data()

    fig = plt.figure(figsize=(13.2, 5.0))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.0, 2.0], wspace=0.12,
        left=0.035, right=0.985, top=0.925, bottom=0.090)

    ax_a = panel_a(fig, gs[0, 0], umap, vemb, clusters)
    ax_b = panel_b(fig, gs[0, 1], M, paga)

    # Panel letters sit in the left margin, outside the y-axis decorations.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    def yaxis_left(ax):
        xs = [lab.get_window_extent(renderer).x0
              for lab in ax.get_yticklabels()
              if lab.get_visible() and lab.get_text()]
        if not xs:
            xs = [ax.get_window_extent(renderer).x0]
        return fig.transFigure.inverted().transform((min(xs), 0))[0]

    gap, y = 0.012, 0.995
    fig.text(yaxis_left(ax_a) - gap, y, "a", fontsize=18,
             fontweight="bold", va="top", ha="left")
    fig.text(yaxis_left(ax_b) - gap, y, "b", fontsize=18,
             fontweight="bold", va="top", ha="left")

    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    fig.savefig(OUT_PDF, facecolor="white")
    plt.close(fig)
    Image.open(OUT_PNG).convert("RGB").save(OUT_PNG, dpi=(300, 300))
    C.log(f"Wrote {OUT_PNG} and {OUT_PDF}")


if __name__ == "__main__":
    main()
