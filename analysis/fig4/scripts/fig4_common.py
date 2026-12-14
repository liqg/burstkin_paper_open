#!/usr/bin/env python3
"""Shared data and drawing helpers for the final Fig4."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Polygon

HERE = Path(__file__).resolve().parent
FIG4 = HERE.parent
PKG = FIG4.parents[1]
FIELD = (PKG / "analysis/edge_protocol/results/"
         "sub300_burstkin_nb2d_exact30_seed0_field.npz")
SOURCE_CSV = FIG4 / "results/source_data/fig4ab_umap.csv"
CALLS = PKG / "analysis/paga_truth/tables/paga54_unified_calls.csv"
CI_TABLE = (PKG / "analysis/fig4/validation/tables/"
            "known_edge_bootstrap.csv")
METHODS = FIG4 / "results/tables/fig4_methods.csv"
CAND = FIG4 / "results/tables/fig4_candidate_edges.csv"
ROBUST = (PKG / "analysis/fig4/validation/tables/"
          "candidate_edge_robustness.json")
STAGE_COUNTS = (PKG / "analysis/sub300_native/tables/"
                "stage_celltype_counts_full.csv")

STAGES = ["E6.5", "E6.75", "E7.0", "E7.25", "E7.5", "E7.75", "E8.0",
          "E8.25", "E8.5"]
STAGE_COLORS = [mpl.colormaps["turbo"](i / 8) for i in range(9)]

SHORT = {
    "Primitive Streak": "PS", "Anterior Primitive Streak": "APS",
    "Caudal epiblast": "CE", "Rostral neurectoderm": "RN",
    "Caudal neurectoderm": "CN",
    "Forebrain/Midbrain/Hindbrain": "FB/MB/HB",
    "Haematoendothelial progenitors": "HEP",
    "Blood progenitors 1": "BP1", "Blood progenitors 2": "BP2",
    "Erythroid1": "Ery1", "Erythroid2": "Ery2", "Erythroid3": "Ery3",
    "Nascent mesoderm": "NM", "Mixed mesoderm": "MM",
    "Paraxial mesoderm": "PM", "Somitic mesoderm": "SM",
    "Caudal Mesoderm": "CM", "Intermediate mesoderm": "IM",
    "Pharyngeal mesoderm": "PhM", "Cardiomyocytes": "Cardio",
    "ExE mesoderm": "ExE", "Def. endoderm": "DE",
    "Visceral endoderm": "VE", "Surface ectoderm": "SE",
    "Neural crest": "NC", "Spinal cord": "SC",
    "Allantois": "All", "Mesenchyme": "Mes",
    "Endothelium": "Endo", "PGC": "PGC",
    "Epiblast": "Epi", "Gut": "Gut",
    "NMP": "NMP", "Notochord": "Noto",
}

METHOD_ORDER = ["BurstKin_2935", "scVelo_deterministic", "velocyto",
                "scVelo_stochastic", "scVelo_dynamical", "UniTVelo",
                "cell2fate", "TopicVelo"]
METHOD_DISPLAY = {
    "BurstKin_2935": "BurstKin",
    "scVelo_stochastic": "scVelo (stoch.)",
    "scVelo_deterministic": "scVelo (det.)",
    "scVelo_dynamical": "scVelo (dyn.)",
    "velocyto": "velocyto",
    "UniTVelo": "UniTVelo",
    "cell2fate": "cell2fate",
    "TopicVelo": "TopicVelo",
}

BLACK = "#222222"
RED = "#d11141"
GREY = "#b0b0b0"
MERGE_FRAC = 0.05
NODE_SCALE = 0.68


def _load_field():
    if FIELD.exists():
        return np.load(FIELD, allow_pickle=True)
    d = pd.read_csv(SOURCE_CSV)
    return {
        "x_umap": d[["umap1", "umap2"]].to_numpy(dtype=float),
        "velocity_umap": d[["velocity_umap1", "velocity_umap2"]].to_numpy(
            dtype=float),
        "clusters": d["cell_type"].astype(str).to_numpy(),
        "stage": d["stage"].astype(str).to_numpy(),
    }


def load_data():
    z = _load_field()
    clusters = np.asarray([str(c) for c in z["clusters"]])
    stages = np.asarray([str(s) for s in z["stage"]])
    cats = list(pd.Categorical(clusters).categories)
    codes = pd.Categorical(clusters, categories=cats).codes.astype(np.int64)
    umap = np.asarray(z["x_umap"], dtype=np.float64)
    vemb = np.asarray(z["velocity_umap"], dtype=np.float64)
    stage_code = pd.Categorical(stages, categories=STAGES).codes.astype(
        np.int64)
    pos = {c: i for i, c in enumerate(cats)}
    centroids = np.array([umap[codes == k].mean(0)
                          for k in range(len(cats))])
    methods = pd.read_csv(METHODS)
    cand = pd.read_csv(CAND)
    robust = json.loads(ROBUST.read_text())
    return dict(z=z, cats=cats, codes=codes, umap=umap, vemb=vemb,
                stage_code=stage_code, pos=pos, centroids=centroids,
                methods=methods, cand=cand, robust=robust)


def grid_stream(ax, x, y, u, v, bins=45, sigma=1.0, min_count=9):
    """Smooth a binned velocity field and draw streamlines (5x density)."""
    xmin, xmax = np.quantile(x, [0.002, 0.998])
    ymin, ymax = np.quantile(y, [0.002, 0.998])
    px, py = 0.04 * (xmax - xmin), 0.04 * (ymax - ymin)
    xmin, xmax, ymin, ymax = xmin - px, xmax + px, ymin - py, ymax + py
    ix = np.clip(((x - xmin) / (xmax - xmin) * bins).astype(int), 0, bins - 1)
    iy = np.clip(((y - ymin) / (ymax - ymin) * bins).astype(int), 0, bins - 1)
    flat = iy * bins + ix
    size = bins * bins
    cnt = np.bincount(flat, minlength=size).reshape(bins, bins).astype(float)
    us = np.bincount(flat, weights=u, minlength=size).reshape(bins, bins)
    vs = np.bincount(flat, weights=v, minlength=size).reshape(bins, bins)
    cnt_s = gaussian_filter(cnt, sigma)
    us_s = gaussian_filter(us, sigma) / np.maximum(cnt_s, 1e-6)
    vs_s = gaussian_filter(vs, sigma) / np.maximum(cnt_s, 1e-6)

    gx = np.linspace(xmin, xmax, bins)
    gy = np.linspace(ymin, ymax, bins)
    U = us_s.copy()
    V = vs_s.copy()
    mask = cnt < min_count
    U[mask] = np.nan
    V[mask] = np.nan
    mag = np.hypot(U, V)
    med = np.nanmedian(mag)
    if np.isfinite(med) and med > 0:
        U = U / med
        V = V / med

    ax.streamplot(
        gx, gy, U, V, density=3.0, color="#1f2937", linewidth=0.75,
        arrowsize=0.75, minlength=0.2, maxlength=4.0,
        integration_direction="both", zorder=5)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)


def celltype_palette(cats):
    cols = []
    for name in ("tab20", "tab20b", "tab20c"):
        cmap = plt.get_cmap(name)
        cols.extend([cmap(i / 20.0) for i in range(20)])
    return {c: cols[i % len(cols)] for i, c in enumerate(cats)}


def panel_celltype_stream(fig, spec, D):
    ax = fig.add_subplot(spec)
    z = D["z"]
    x = np.asarray(z["x_umap"])[:, 0]
    y = np.asarray(z["x_umap"])[:, 1]
    clusters = np.asarray([str(c) for c in z["clusters"]])
    cats = list(pd.Categorical(clusters).categories)
    palette = celltype_palette(cats)
    codes = pd.Categorical(clusters, categories=cats).codes
    for k, c in enumerate(cats):
        m = codes == k
        ax.scatter(x[m], y[m], s=1.4, color=palette[c], alpha=0.58,
                   linewidths=0, rasterized=True, zorder=2)
    grid_stream(ax, x, y, D["vemb"][:, 0], D["vemb"][:, 1])

    for k, c in enumerate(cats):
        m = codes == k
        if m.sum() < 25:
            continue
        cx, cy = np.median(x[m]), np.median(y[m])
        ax.text(cx, cy, SHORT.get(c, c), fontsize=3.8, color="#111111",
                ha="center", va="center", zorder=8,
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white",
                          edgecolor="none", alpha=0.52))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_anchor("W")
    ax.set_title("Cell types (34)", fontsize=9.5, pad=5)
    return ax


def panel_stage_stream(fig, spec, D):
    ax = fig.add_subplot(spec)
    x, y = D["umap"][:, 0], D["umap"][:, 1]
    for k, st in enumerate(STAGES):
        m = D["stage_code"] == k
        ax.scatter(x[m], y[m], s=2.0, color=STAGE_COLORS[k], alpha=0.55,
                   linewidths=0, rasterized=True, zorder=2)
    grid_stream(ax, x, y, D["vemb"][:, 0], D["vemb"][:, 1])
    labels = ["Epiblast", "Primitive Streak", "Caudal epiblast", "NMP",
              "Nascent mesoderm", "Intermediate mesoderm",
              "Def. endoderm", "Gut", "Rostral neurectoderm",
              "Haematoendothelial progenitors", "Erythroid3"]
    offsets = {
        "Epiblast": (0.6, 0.8), "Primitive Streak": (0.6, -0.9),
        "Caudal epiblast": (0.5, -1.7), "NMP": (1.9, 1.0),
        "Nascent mesoderm": (-1.8, 0.7),
        "Intermediate mesoderm": (-1.8, -1.1),
        "Def. endoderm": (-1.7, 0.8), "Gut": (-0.8, 1.0),
        "Rostral neurectoderm": (1.1, 0.9),
        "Haematoendothelial progenitors": (-2.0, -0.9),
        "Erythroid3": (-1.7, 0.6),
    }
    for c in labels:
        p = D["centroids"][D["pos"][c]]
        dx, dy = offsets.get(c, (0.4, 0.4))
        ax.text(p[0] + dx, p[1] + dy, SHORT.get(c, c), fontsize=5.6,
                color="#1a202c", ha="center", va="center", zorder=8,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white",
                          edgecolor="none", alpha=0.72))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title("Developmental stage", fontsize=9.5, pad=5)
    sm = mpl.cm.ScalarMappable(
        cmap=ListedColormap(STAGE_COLORS),
        norm=BoundaryNorm(np.arange(10), 9))
    cax = ax.inset_axes([0.02, -0.090, 0.96, 0.024])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal",
                      ticks=np.arange(9) + 0.5)
    cb.ax.set_xticklabels(STAGES, fontsize=5.2)
    cb.ax.tick_params(length=0, pad=1)
    cb.outline.set_linewidth(0.4)
    return ax


def load_nodes():
    z = _load_field()
    ct = np.asarray([str(c) for c in z["clusters"]])
    ux = np.asarray(z["x_umap"], dtype=np.float64)
    cats = list(pd.Categorical(ct).categories)
    codes = pd.Categorical(ct, categories=cats).codes
    pos = {c: (float(ux[codes == i, 0].mean()),
               float(ux[codes == i, 1].mean()))
           for i, c in enumerate(cats)}
    sd = pd.read_csv(STAGE_COUNTS, index_col=0)
    stages = [str(c) for c in sd.columns]
    sd = sd.reindex(index=cats, columns=stages).fillna(0.0)
    total_full = sd.sum(axis=1).to_dict()
    area = {c: 40.0 + 0.08 * total_full[c] for c in cats}
    return cats, pos, area, sd, stages


def build_known_sk():
    d = pd.read_csv(CALLS)
    d = d[(d["method"] == "BurstKin_2935") &
          (d["role"].isin(["primary", "secondary"]))].copy()
    if len(d) != 29:
        raise RuntimeError(f"expected 29 known edges, got {len(d)}")
    d = d.sort_values("edge_id").reset_index(drop=True)
    d["directed"] = d["eval_status"].isin(["correct", "reverse"])
    d["E_oriented"] = np.where(
        d["directed"],
        np.where(d["orientation_src"] == d["a"], d["E_ab"], d["E_ba"]),
        np.nan)
    return d


def _pie_at(ax, cx, cy, rx, ry, a1, a2, color):
    span = abs(a2 - a1)
    n = max(8, int(span / 360 * 120) + 2)
    th = np.deg2rad(np.linspace(a1, a2, n))
    pts = np.vstack([[cx, cy],
                     np.column_stack([cx + rx * np.cos(th),
                                      cy + ry * np.sin(th)])])
    ax.add_patch(Polygon(pts, closed=True, facecolor=color,
                         edgecolor="none", transform=ax.transAxes,
                         zorder=3))


def _ellipse_outline(ax, cx, cy, rx, ry):
    th = np.linspace(0, 2 * np.pi, 120)
    pts = np.column_stack([cx + rx * np.cos(th), cy + ry * np.sin(th)])
    ax.add_patch(Polygon(pts, closed=True, fill=False, edgecolor="black",
                         linewidth=0.6, transform=ax.transAxes, zorder=4))


def draw_known_graph(ax, cats, pos, sk, area, sd, stages, scol,
                     label_fontsize=6.0):
    r_pt = {c: NODE_SCALE * (area[c] / np.pi) ** 0.5 for c in cats}
    emax = max((r.E_oriented for r in sk.itertuples(index=False)
                if r.directed), default=1.0) or 1.0
    ax.scatter([pos[c][0] for c in cats], [pos[c][1] for c in cats],
               s=0, zorder=1)
    for r in sk.itertuples(index=False):
        if r.directed:
            x0, y0 = pos[r.orientation_src]
            x1, y1 = pos[r.orientation_dst]
            sw = (max(float(r.E_oriented), 0.0) / emax) ** 0.5
            lw = 0.9 + 1.8 * sw
            color = RED if r.eval_status == "reverse" else BLACK
            style, alpha = "-|>", 0.95
        else:
            x0, y0 = pos[r.a]
            x1, y1 = pos[r.b]
            lw = 0.9
            color = GREY
            style, alpha = "-", 0.75
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(
                        arrowstyle=style, color=color, lw=lw, alpha=alpha,
                        shrinkA=0.70 * r_pt[r.orientation_src if r.directed
                                              else r.a] + 0.8,
                        shrinkB=0.70 * r_pt[r.orientation_dst if r.directed
                                              else r.b] + 1.2),
                    zorder=4)
    ax.autoscale_view()
    ax.margins(0.06)
    ax.set_aspect("auto")
    ax.set_axis_off()
    fig = ax.figure
    fig.canvas.draw()
    bb = ax.get_window_extent()
    d2a = ax.transData + ax.transAxes.inverted()
    px_per_pt = fig.dpi / 72.0
    for c in cats:
        cx, cy = d2a.transform(pos[c])
        rpx = r_pt[c] * px_per_pt
        rx, ry = rpx / bb.width, rpx / bb.height
        total = sd.loc[c, stages].sum() or 1.0
        frac = {s: sd.loc[c, s] / total for s in stages}
        ang = 90.0
        for s in stages:
            if frac[s] >= MERGE_FRAC:
                _pie_at(ax, cx, cy, rx, ry, ang, ang - 360 * frac[s],
                        scol[s])
                ang -= 360 * frac[s]
        rest = sum(f for f in frac.values() if f < MERGE_FRAC)
        if rest > 0:
            _pie_at(ax, cx, cy, rx, ry, ang, ang - 360 * rest, GREY)
        _ellipse_outline(ax, cx, cy, rx, ry)
    for c in cats:
        ax.annotate(SHORT.get(c, c), pos[c], fontsize=label_fontsize,
                    zorder=5, ha="center", va="center",
                    xytext=(0, r_pt[c] + 3), textcoords="offset points",
                    color="#111111")
    ax.autoscale_view()
    ax.margins(0.06)


def unify_fonts(fig):
    """One title size; one size for axis labels, ticks, legends and text."""
    for ax in fig.axes:
        if ax.get_title():
            ax.set_title(ax.get_title(), fontsize=9.5)
        ax.xaxis.label.set_size(6.0)
        ax.yaxis.label.set_size(6.0)
        ax.tick_params(axis="both", which="both", labelsize=6.0)
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                t.set_fontsize(6.0)
        for t in ax.texts:
            t.set_fontsize(6.0)


def yaxis_left(fig, ax, renderer):
    xs = [lab.get_window_extent(renderer).x0
          for lab in ax.get_yticklabels()
          if lab.get_visible() and lab.get_text()]
    if not xs:
        xs = [ax.get_window_extent(renderer).x0]
    return fig.transFigure.inverted().transform((min(xs), 0))[0]
