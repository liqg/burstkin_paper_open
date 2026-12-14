"""Shared NASC-seq2 panel helpers.

The public entry points use the NASC a/b panel and the transition/edge
helpers.  The remaining functions are utility panels and are not called by
the public figure assembly.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nasc_common as C

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import (FancyArrowPatch, FancyBboxPatch, Patch,
                                Rectangle)
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull

CLUSTER_COLORS = {
    "C3": "#4C72B0",
    "C1": "#DD8452",
    "C0": "#55A868",
    "C4": "#C44E52",
    "C2": "#8172B3",
    "C5": "#B8860B",
    "C6": "#DA8BC3",
    "C7": "#8C8C8C",
}
ROLE_COLORS = {
    "key": "#C44E52",
    "cycling_self": "#DD8452",
    "self_other": "#8172B3",
    "reverse_control": "#8C8C8C",
}
MODULE_ORDER = [
    "cycling", "tendon", "secretory", "myo", "pericyte", "fibro",
    "S_score", "G2M_score",
]
KEY_EDGES = [
    ("C4", "C4", "cycling_self"),
    ("C5", "C5", "cycling_self"),
    ("C5", "C2", "key"),
    ("C0", "C3", "key"),
    ("C0", "C1", "key"),
    ("C3", "C1", "key"),
    ("C2", "C2", "self_other"),
    ("C2", "C5", "reverse_control"),
    ("C3", "C0", "reverse_control"),
    ("C1", "C0", "reverse_control"),
    ("C1", "C3", "reverse_control"),
]


def save_fig(fig, name):
    png = C.FIGURES / f"{name}.png"
    pdf = C.FIGURES / f"{name}.pdf"
    fig.savefig(png, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    img = Image.open(png).convert("RGB")
    img.save(png, dpi=(300, 300))
    C.log(f"Wrote {png} ({img.size[0]}x{img.size[1]}) and {pdf.name}")
    return png


def grid_quiver(ax, x, y, u, v, bins=55, sigma=1.1, color="#222222",
                width=0.0022, headwidth=3.2, headlength=4.0,
                headaxislength=3.6, alpha=0.8, min_count=5):
    xmin, xmax = np.quantile(x, [0.002, 0.998])
    ymin, ymax = np.quantile(y, [0.002, 0.998])
    pad_x = 0.04 * (xmax - xmin)
    pad_y = 0.04 * (ymax - ymin)
    xmin, xmax = xmin - pad_x, xmax + pad_x
    ymin, ymax = ymin - pad_y, ymax + pad_y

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
    # An arrow needs actual cells in its bin.  Masking on the smoothed
    # count alone paints the empty space next to dense arms: with the old
    # cnt_s > 0.8 rule 129/336 arrows had zero cells in their bin.
    mask = cnt >= min_count
    # Anchor each arrow on the cell centroid of its bin; the geometric bin
    # centre can sit half a bin away from the point cloud.
    cx = np.divide(np.bincount(flat, weights=x, minlength=size)
                   .reshape(bins, bins), cnt,
                   out=np.zeros((bins, bins)), where=cnt > 0)
    cy = np.divide(np.bincount(flat, weights=y, minlength=size)
                   .reshape(bins, bins), cnt,
                   out=np.zeros((bins, bins)), where=cnt > 0)
    mag = np.hypot(us_s, vs_s)
    q99 = np.quantile(mag[mask], 0.9) if mask.any() else 1.0
    factor = 0.055 * (xmax - xmin) / max(q99, 1e-9)
    ax.quiver(
        cx[mask], cy[mask], us_s[mask] * factor, vs_s[mask] * factor,
        angles="xy", scale_units="xy", scale=1, color=color, alpha=alpha,
        width=width, headwidth=headwidth, headlength=headlength,
        headaxislength=headaxislength, zorder=5,
    )
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    return mask.sum()


def robust_hull(points, keep=0.995):
    """Convex hull of the central ``keep`` fraction of a cluster.

    A single spatial outlier can make a convex hull span unrelated clusters;
    this trims the most distant 0.5% of cells before computing the hull.
    """
    pts = np.asarray(points, dtype=np.float64)
    center = np.median(pts, axis=0)
    d = np.linalg.norm(pts - center, axis=1)
    cutoff = np.quantile(d, keep)
    core = pts[d <= cutoff]
    if core.shape[0] < 3:
        core = pts
    hull = ConvexHull(core)
    return core[np.append(hull.vertices, hull.vertices[0])]


def reference_umap_velocity():
    field = np.load(C.RESULTS / "nasc_velo_field.npz", allow_pickle=True)
    umap = np.asarray(field["X_umap"], dtype=np.float64)
    vemb = np.asarray(field["velocity_umap"], dtype=np.float64)
    clusters = np.asarray(field["cluster8"], dtype=str)
    scores = np.load(C.RESULTS / "nasc_module_scores.npz", allow_pickle=True)
    cycling = np.asarray(scores["score_cycling"], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    for c in C.CLUSTERS:
        m = clusters == c
        ax.scatter(umap[m, 0], umap[m, 1], s=4, alpha=0.55,
                   color=CLUSTER_COLORS[c], linewidths=0, rasterized=True,
                   label=f"{c} (n={int(m.sum())})")
    n_arrows = grid_quiver(
        ax, umap[:, 0], umap[:, 1], vemb[:, 0], vemb[:, 1],
        bins=23, sigma=1.1, width=0.0022, headwidth=4.4,
        headlength=5.6, headaxislength=5.0, alpha=0.75)
    C.log(f"reference velocity arrows: {n_arrows}")

    # Convex-hull emphasis on the two cycling clusters.
    for c in ("C4", "C5"):
        pts = umap[clusters == c]
        poly = robust_hull(pts)
        ax.plot(poly[:, 0], poly[:, 1], color=CLUSTER_COLORS[c],
                linewidth=2.6, linestyle="--", zorder=8)
        center = pts.mean(axis=0)
        ax.text(center[0], center[1], f"{c} cycling", fontsize=11,
                fontweight="bold", color=CLUSTER_COLORS[c], ha="center",
                va="center", zorder=9,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          edgecolor="none", alpha=0.75))
    # Mark high-cycling cells on top.
    hi = cycling >= np.quantile(cycling, 0.95)
    ax.scatter(umap[hi, 0], umap[hi, 1], s=9, facecolors="none",
               edgecolors="#111111", linewidths=0.4, alpha=0.7, zorder=6,
               label="top 5% cycling score")

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title("NASC-seq2 burst velocity on the BurstKin UMAP",
                 fontsize=12)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              frameon=False, fontsize=9, markerscale=2.5,
              title=f"Clusters\n({n_arrows} smoothed arrows)")
    save_fig(fig, "reference_umap_velocity")


def reference_transition_heatmap():
    M = pd.read_csv(C.TABLES / "transition_matrix_burstkin.csv",
                    index_col=0).to_numpy()
    E = pd.read_csv(C.TABLES / "enrichment_burstkin.csv",
                    index_col=0).to_numpy()
    key = pd.read_csv(C.TABLES / "key_edges_burstkin.csv")

    fig, (ax, axt) = plt.subplots(
        1, 2, figsize=(14, 6.9), gridspec_kw={"width_ratios": [1.0, 0.88]})
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=max(0.3, M.max()),
                   aspect="equal")
    for i in range(8):
        for j in range(8):
            val = M[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=8,
                    color="white" if val > 0.55 * M.max() else "#222222")
    for _, r in key.iterrows():
        i, j = C.CLUSTERS.index(r["source"]), C.CLUSTERS.index(r["target"])
        is_rev = r["role"] == "reverse_control"
        if r["edge"] == "C5->C2":
            ec, ls = "#B8860B", "--"
        else:
            ec, ls = ("#4C72B0" if is_rev else "#C44E52"), (
                "--" if is_rev else "-")
        rect = Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                         edgecolor=ec, linewidth=2.0, linestyle=ls)
        ax.add_patch(rect)
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.set_xticklabels(C.CLUSTERS)
    ax.set_yticklabels(C.CLUSTERS)
    ax.set_xlabel("target cluster")
    ax.set_ylabel("source cluster")
    ax.set_title("BurstKin transition matrix M")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("P(target | source)")
    legend = [
        Patch(facecolor="none", edgecolor="#C44E52", linewidth=2,
              label="key edge"),
        Patch(facecolor="none", edgecolor="#B8860B", linewidth=2,
              linestyle="--", label="reversible boundary"),
        Patch(facecolor="none", edgecolor="#4C72B0", linewidth=2,
              linestyle="--", label="reverse control"),
    ]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(0, -0.12),
              frameon=False, ncol=3, fontsize=8)

    axt.axis("off")
    axt.set_title("Key edges: direction score", loc="left", fontsize=11)
    formulas = [
        r"$M_{ab}=P(\mathrm{target}=b\mid \mathrm{source}\in a)$",
        r"$E_{ab}=M_{ab}/f_b$",
        r"$D_{ab}=\log_2\left(E_{ab}/E_{ba}\right)$",
        r"$z_{ab}=\left(D_{ab}-\langle D_{ab}\rangle_"
        r"{\mathrm{null}}\right)/\mathrm{sd}_{\mathrm{null}}$",
    ]
    fy = 0.97
    for text in formulas:
        axt.text(0.00, fy, text, fontsize=9.5, va="top", color="#222222")
        fy -= 0.057
    axt.text(0.00, fy, "null: 100 velocity permutations (seed 0)",
             fontsize=8, va="top", color="#666666")

    y = 0.655
    axt.text(0.00, y, "edge", fontsize=9, fontweight="bold")
    axt.text(0.27, y, "M", fontsize=9, fontweight="bold")
    axt.text(0.41, y, "E", fontsize=9, fontweight="bold")
    axt.text(0.55, y, "D (z)", fontsize=9, fontweight="bold")
    axt.text(0.86, y, "role", fontsize=9, fontweight="bold")
    y -= 0.047
    role_short = {"key": "key", "cycling_self": "cyc self",
                  "self_other": "self", "reverse_control": "reverse"}
    for _, r in key.iterrows():
        edge = r["edge"]
        if edge in ("C0->C3", "C0->C1"):
            weight, color = "bold", "#C44E52"
        elif edge == "C3->C1":
            weight, color = "bold", "#DD8452"
        elif edge == "C5->C2":
            weight, color = "normal", "#B8860B"
        else:
            weight, color = "normal", "#222222"
        axt.text(0.00, y, edge, fontsize=9, fontweight=weight, color=color)
        axt.text(0.27, y, f"{r['M_ab']:.2f}", fontsize=9, fontweight=weight,
                 color=color)
        axt.text(0.41, y, f"{r['E_ab']:.2f}", fontsize=9, fontweight=weight,
                 color=color)
        d_val = float(r["D_log2"])
        z_val = float(r["z_direction"])
        if np.isfinite(z_val) and d_val > 0:
            dtxt = f"{d_val:+.2f} ({z_val:+.1f})"
        else:
            dtxt = f"{d_val:+.2f} (—)"
        axt.text(0.55, y, dtxt, fontsize=9, fontweight=weight, color=color)
        axt.text(0.86, y, role_short[r["role"]], fontsize=7.5,
                 fontweight=weight, color=color)
        y -= 0.047
    axt.text(0.00, y - 0.02,
             "D > 0: flow toward the named target; "
             "z > 0: D above the permutation null.\n"
             "Reverse rows are controls; self edges have D = 0.",
             fontsize=8, color="#444444", va="top")
    save_fig(fig, "reference_transition_heatmap")


def cycling_panel():
    mod = pd.read_csv(C.TABLES / "module_scores_by_cluster.csv")
    angular = json.loads((C.RESULTS / "cycling_angular.json").read_text())
    x = np.arange(8)
    width = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    ax.bar(x - width, mod["cycling_mean"], width, color="#C44E52",
           label="cycling module")
    ax.bar(x, mod["S_score_mean"], width, color="#DD8452", label="S score")
    ax.bar(x + width, mod["G2M_score_mean"], width, color="#8172B3",
           label="G2M score")
    for ci in (4, 5):
        ax.axvspan(ci - 0.5, ci + 0.5, color="#FFF3CD", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(C.CLUSTERS)
    ax.set_ylabel("mean score (z)")
    ax.set_title("Cell-cycle scores")
    ax.legend(frameon=False, fontsize=9)

    # Velocity-specific cell-cycle signal: S -> G2M angular displacement.
    ax = axes[1]
    groups = ["C4", "C5", "C4+C5"]
    colors = ["#C44E52", "#B8860B", "#8172B3"]
    vals = np.array([angular["groups"][g]["mean_delta_angle"] for g in groups])
    los = np.array([angular["groups"][g]["ci_low"] for g in groups])
    his = np.array([angular["groups"][g]["ci_high"] for g in groups])
    nulls = np.array([angular["groups"][g]["null_mean"] for g in groups])
    ax.bar(np.arange(3), vals, color=colors, alpha=0.85)
    ax.errorbar(np.arange(3), vals, yerr=[vals - los, his - vals],
                fmt="none", ecolor="#222222", capsize=4, linewidth=1.2)
    ax.axhline(0, color="#222222", linestyle="--", linewidth=1)
    ax.scatter(np.arange(3), nulls, marker="x", color="#222222", s=45,
               label="null mean", zorder=6)
    for i, g in enumerate(groups):
        gg = angular["groups"][g]
        ax.text(i, his[i] + 0.012,
                f"p={gg['p_enrich']:.4f}\n{gg['frac_positive']:.1%} +",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(groups)
    ax.set_ylim(0, max(his) * 1.45)
    ax.set_ylabel("mean Δ angle (rad), S → G2M")
    ax.set_title("Velocity-specific cell-cycle direction")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    for ax in axes:
        for label in ax.get_xticklabels():
            label.set_rotation(0)
    fig.suptitle("Cycling clusters C4 and C5", fontsize=12, y=1.02)
    save_fig(fig, "cycling_panel")


def differentiation_panel():
    key = pd.read_csv(C.TABLES / "key_edges_burstkin.csv")
    delta = pd.read_csv(C.TABLES / "edge_module_deltas.csv")
    order = [f"{a}->{b}" for a, b, _ in KEY_EDGES]
    key["edge"] = pd.Categorical(key["edge"], categories=order, ordered=True)
    key = key.sort_values("edge").reset_index(drop=True)

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.0],
                          height_ratios=[1.0, 1.0], hspace=0.35, wspace=0.28)
    ax = fig.add_subplot(gs[:, 0])
    y = np.arange(len(key))
    colors = [ROLE_COLORS[r] for r in key["role"]]
    ax.hlines(y, 0.05, key["E_ab"], color=colors, linewidth=2.2, alpha=0.85)
    ax.scatter(key["E_ab"], y, c=colors, s=70, edgecolor="#222222",
               linewidth=0.6, zorder=5)
    ax.axvline(1.0, color="#222222", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(key["edge"])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.05, 50)
    ax.set_xlabel("E_ab (observed / target-cluster fraction, log scale)")
    c54 = key[key["edge"].astype(str) == "C5->C2"].iloc[0]
    boundary = "reversible boundary" if not bool(c54["directed"]) else "directed"
    ax.set_title("Key-edge enrichment E\n"
                 f"(C5↔C2: {boundary}, E ratio {c54['E_ratio']:.2f})")
    highlight = {
        "C0->C3": "#C44E52",
        "C0->C1": "#C44E52",
        "C3->C1": "#DD8452",
        "C5->C2": "#B8860B",
    }
    for edge, color in highlight.items():
        idx = int(np.flatnonzero(key["edge"].astype(str) == edge)[0])
        ax.scatter(key["E_ab"].iloc[idx], idx, s=190, facecolors="none",
                   edgecolors=color, linewidths=2.5, zorder=6)
    for i, e in enumerate(key["E_ab"]):
        ax.text(e * 1.12, i, f"{e:.2f}", va="center", fontsize=8)
    for tick, edge in zip(ax.get_yticklabels(), key["edge"].astype(str)):
        if edge in ("C0->C3", "C0->C1"):
            tick.set_color("#C44E52")
            tick.set_fontweight("bold")
        elif edge == "C3->C1":
            tick.set_color("#DD8452")
            tick.set_fontweight("bold")
        elif edge == "C5->C2":
            tick.set_color("#B8860B")
    handles = [Patch(color=ROLE_COLORS[r], label=r.replace("_", " "))
               for r in ROLE_COLORS]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")

    # Delta heatmap, all key edges x modules.
    piv = delta.pivot(index="edge", columns="module", values="mean_delta")
    ci = delta.pivot(index="edge", columns="module", values="ci_excludes_zero")
    piv = piv.loc[order, MODULE_ORDER]
    ci = ci.loc[order, MODULE_ORDER]
    vmax = float(np.nanmax(np.abs(piv.values)))
    ax2 = fig.add_subplot(gs[0, 1])
    im = ax2.imshow(piv.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                    aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            star = "*" if bool(ci.values[i, j]) else ""
            ax2.text(j, i, f"{piv.values[i, j]:+.2f}{star}", ha="center",
                     va="center", fontsize=7)
    ax2.set_xticks(range(len(MODULE_ORDER)))
    ax2.set_xticklabels(MODULE_ORDER, rotation=35, ha="right")
    ax2.set_yticks(range(len(order)))
    ax2.set_yticklabels(order, fontsize=8)
    for tick, lab in zip(ax2.get_yticklabels(), order):
        if lab in ("C0->C3", "C0->C1"):
            tick.set_color("#C44E52")
            tick.set_fontweight("bold")
        elif lab == "C3->C1":
            tick.set_color("#DD8452")
            tick.set_fontweight("bold")
        elif lab == "C5->C2":
            tick.set_color("#B8860B")
    ax2.add_patch(Rectangle((-0.5, 1.5), len(MODULE_ORDER), 1, fill=False,
                            edgecolor="#B8860B", linewidth=2.5,
                            linestyle="--", clip_on=False))
    ax2.set_title("Module-score change from source to velocity target")
    fig.colorbar(im, ax=ax2, fraction=0.035, pad=0.02,
                 label="mean delta (z)")
    for spine in ax2.spines.values():
        spine.set_visible(False)

    # Directed differentiation: C0 -> C3/C1 and the C3 -> C1 myogenic shift.
    ax3 = fig.add_subplot(gs[1, 1])
    mods = ["secretory", "fibro", "myo", "cycling", "tendon"]
    edges_show = ["C0->C3", "C0->C1", "C3->C1"]
    colors = ["#C44E52", "#DD8452", "#8172B3"]
    xpos = np.arange(len(mods))
    bw = 0.26
    for k, edge in enumerate(edges_show):
        sub = delta[delta["edge"] == edge].set_index("module").loc[mods]
        ax3.bar(xpos + (k - 1) * bw, sub["mean_delta"], bw,
                color=colors[k], alpha=0.9, label=edge)
        ax3.errorbar(xpos + (k - 1) * bw, sub["mean_delta"],
                     yerr=[sub["mean_delta"] - sub["ci_low"],
                           sub["ci_high"] - sub["mean_delta"]],
                     fmt="none", ecolor="#333333", capsize=2, linewidth=0.8)
    ax3.axhline(0, color="#222222", linestyle="--", linewidth=1)
    ax3.set_xticks(xpos)
    ax3.set_xticklabels(mods)
    ax3.set_ylabel("mean Δ score (target - source)")

    def top_up(edge, k=2):
        sub = delta[delta["edge"] == edge].set_index("module")
        vals = sub.loc[mods, "mean_delta"].sort_values(ascending=False)
        vals = vals[vals > 0].head(k)
        return "/".join(vals.index) if len(vals) else "none"

    ax3.set_title("Directed differentiation edges\n"
                  f"C0 → C3: {top_up('C0->C3')} ↑;  "
                  f"C0 → C1: {top_up('C0->C1')} ↑")
    ax3.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    save_fig(fig, "differentiation_panel")


def control_panel():
    null = pd.read_csv(C.TABLES / "null_key_edges.csv")
    order = [f"{a}->{b}" for a, b, _ in KEY_EDGES]
    null["edge"] = pd.Categorical(null["edge"], categories=order, ordered=True)
    null = null.sort_values("edge").reset_index(drop=True)

    has_sc = (C.TABLES / "burstkin_vs_scvelo.csv").exists() and (
        C.RESULTS / "nasc_scvelo_field.npz").exists()
    ncols = 3 if has_sc else 1
    fig, axes = plt.subplots(1, ncols, figsize=(16 if has_sc else 8, 5.2),
                             squeeze=False)
    ax = axes[0, 0]
    x = np.arange(len(null))
    colors = [ROLE_COLORS[r] for r in null["role"]]
    ax.errorbar(x, null["null_E_mean"],
                yerr=[np.zeros(len(null)),
                      null["null_E_q95"] - null["null_E_mean"]],
                fmt="o", color="#888888", markersize=4, capsize=3,
                label="null mean (95th pct.)")
    ax.scatter(x, null["observed_E_ab"], c=colors, s=45, zorder=5,
               edgecolor="#222222", linewidth=0.5, label="observed")
    ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(null["edge"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("E_ab (log scale)")
    ax.set_yscale("log")
    ax.set_title("Observed vs velocity-permutation null")
    ax.legend(frameon=False, fontsize=8)
    for i, r in null.iterrows():
        if r["role"] in ("key", "cycling_self"):
            ax.text(i, max(r["observed_E_ab"], r["null_E_q95"]) * 1.08,
                    f"p={r['p_E_enrich']:.3f}", fontsize=7, ha="center")
    ax.set_ylim(0.05, max(null["observed_E_ab"].max(),
                         null["null_E_q95"].max()) * 1.6)

    if has_sc:
        cmp = pd.read_csv(C.TABLES / "burstkin_vs_scvelo.csv")
        ax = axes[0, 1]
        colors = [ROLE_COLORS[r] for r in cmp["role"]]
        ax.scatter(cmp["E_scvelo"], cmp["E_burstkin"], c=colors, s=55,
                   edgecolor="#222222", linewidth=0.5)
        ax.plot([0.05, 50], [0.05, 50], color="#222222", linestyle="--",
                linewidth=1)
        for _, r in cmp.iterrows():
            if r["edge"] in ("C5->C2", "C2->C5", "C4->C4", "C5->C5"):
                ax.annotate(r["edge"], (r["E_scvelo"], r["E_burstkin"]),
                            textcoords="offset points", xytext=(4, 3),
                            fontsize=8)
        r = np.corrcoef(cmp["E_burstkin"], cmp["E_scvelo"])[0, 1]
        ax.text(0.04, 0.96, f"Pearson r = {r:.3f}", transform=ax.transAxes,
                va="top", fontsize=9)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("scVelo deterministic E_ab (log scale)")
        ax.set_ylabel("BurstKin E_ab (log scale)")
        ax.set_title("BurstKin vs scVelo native")
        ax.set_xlim(0.05, 50)
        ax.set_ylim(0.05, 50)

        ax = axes[0, 2]
        Mb = pd.read_csv(C.TABLES / "transition_matrix_burstkin.csv",
                         index_col=0).to_numpy()
        Ms = pd.read_csv(C.TABLES / "scvelo_transition_matrix.csv",
                         index_col=0).to_numpy()
        diff = Mb - Ms
        vmax = float(np.nanmax(np.abs(diff)))
        im = ax.imshow(diff, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        for i in range(8):
            for j in range(8):
                ax.text(j, i, f"{diff[i, j]:+.2f}", ha="center", va="center",
                        fontsize=7)
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_xticklabels(C.CLUSTERS)
        ax.set_yticklabels(C.CLUSTERS)
        ax.set_title("M difference (BurstKin - scVelo)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    save_fig(fig, "control_panel")


def reference_schematic():
    """Hand-placed state-transition schematic for the key edges.

    Node positions are illustrative; arrow widths and labels come from the
    key-edge table (D = log2(E_ab/E_ba), z versus the permutation null).
    """
    key = pd.read_csv(C.TABLES / "key_edges_burstkin.csv").set_index("edge")

    nodes = {
        "C0": dict(xy=(1.55, 2.50), w=1.60, h=1.00,
                   sub="progenitor-like", color=CLUSTER_COLORS["C0"]),
        "C3": dict(xy=(4.35, 2.10), w=1.85, h=1.00,
                   sub="secretory / fibro", color=CLUSTER_COLORS["C3"]),
        "C1": dict(xy=(6.95, 3.25), w=1.45, h=1.00,
                   sub="myo", color=CLUSTER_COLORS["C1"]),
        "C2": dict(xy=(8.70, 1.45), w=1.55, h=1.00,
                   sub="tendon", color=CLUSTER_COLORS["C2"]),
        "C5": dict(xy=(8.60, 3.95), w=2.05, h=1.00,
                   sub="cycling tendon · S→G2M", color=CLUSTER_COLORS["C5"]),
        "C4": dict(xy=(3.85, 4.35), w=1.75, h=1.00,
                   sub="cycling · S→G2M", color=CLUSTER_COLORS["C4"]),
    }

    fig, ax = plt.subplots(figsize=(14, 4.2))

    def anchor(a, b):
        pa = np.array(nodes[a]["xy"], dtype=float)
        pb = np.array(nodes[b]["xy"], dtype=float)
        d = pb - pa
        sx = (nodes[a]["w"] / 2) / abs(d[0]) if d[0] else np.inf
        sy = (nodes[a]["h"] / 2) / abs(d[1]) if d[1] else np.inf
        return pa + d * min(sx, sy)

    def d_label(edge):
        d = float(key.loc[edge, "D_log2"])
        z = float(key.loc[edge, "z_direction"])
        if np.isfinite(z) and d > 0:
            return f"D = {d:.2f} (z = {z:.0f})"
        return f"D = {d:.2f} (n.s.)"

    directed = [
        ("C0", "C3", 0.08, "#C44E52", (2.90, 2.78)),
        ("C0", "C1", -0.10, "#C44E52", (4.25, 3.30)),
        ("C3", "C1", 0.06, "#DD8452", (5.90, 2.28)),
    ]
    for a, b, rad, color, lxy in directed:
        d = float(key.loc[f"{a}->{b}", "D_log2"])
        lw = 1.0 + 1.0 * d
        arr = FancyArrowPatch(
            anchor(a, b), anchor(b, a),
            connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
            mutation_scale=12 + 4 * lw, linewidth=lw, color=color,
            shrinkA=3, shrinkB=3, zorder=2)
        ax.add_patch(arr)
        ax.text(lxy[0], lxy[1], d_label(f"{a}->{b}"), fontsize=8.5,
                color=color, ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor="none", alpha=0.85))

    # Reversible boundary: no direction beyond the permutation null.
    p1 = np.array([nodes["C5"]["xy"][0],
                   nodes["C5"]["xy"][1] - nodes["C5"]["h"] / 2])
    p2 = np.array([nodes["C2"]["xy"][0],
                   nodes["C2"]["xy"][1] + nodes["C2"]["h"] / 2])
    arr = FancyArrowPatch(p1, p2, arrowstyle="<|-|>", mutation_scale=12,
                          linewidth=1.4, color="#B8860B", linestyle="--",
                          shrinkA=3, shrinkB=3, zorder=2)
    ax.add_patch(arr)
    ax.text(7.55, 2.52, d_label("C5->C2"), fontsize=8.5, color="#B8860B",
            ha="center", va="center", zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                      edgecolor="none", alpha=0.85))

    # Self-transitions on the cycling and tendon clusters.
    for cid in ("C4", "C5", "C2"):
        x, y0 = nodes[cid]["xy"]
        w, h = nodes[cid]["w"], nodes[cid]["h"]
        if cid == "C2":
            pa = (x - w / 2, y0 + 0.18)
            pb = (x - w / 2, y0 - 0.18)
            rad = 1.8
        else:
            pa = (x - 0.18, y0 + h / 2)
            pb = (x + 0.18, y0 + h / 2)
            rad = -1.6
        loop = FancyArrowPatch(pa, pb, connectionstyle=f"arc3,rad={rad}",
                               arrowstyle="-|>", mutation_scale=10,
                               linewidth=1.1, color=CLUSTER_COLORS[cid],
                               shrinkA=0, shrinkB=0, zorder=4)
        ax.add_patch(loop)

    for cid, nd in nodes.items():
        x, y0 = nd["xy"]
        w, h = nd["w"], nd["h"]
        box = FancyBboxPatch(
            (x - w / 2, y0 - h / 2), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor=nd["color"], edgecolor="#222222", linewidth=1.0,
            alpha=0.92, zorder=3)
        ax.add_patch(box)
        ax.text(x, y0 + 0.17, cid, ha="center", va="center", fontsize=13,
                fontweight="bold", color="white", zorder=5)
        ax.text(x, y0 - 0.20, nd["sub"], ha="center", va="center",
                fontsize=8, color="white", zorder=5)

    ax.set_xlim(0.2, 10.1)
    ax.set_ylim(0.35, 5.48)
    ax.axis("off")
    ax.text(0.20, 0.45, "Arrow width ∝ D; dashed: not beyond the "
            "permutation null. Loops: self-transitions.", fontsize=8,
            color="#555555")
    ax.set_title("Inferred state transitions", loc="left", fontsize=11)
    save_fig(fig, "reference_schematic")


def reference_composite():
    panels = [
        ("a", C.FIGURES / "reference_umap_velocity.png"),
        ("b", C.FIGURES / "reference_transition_heatmap.png"),
        ("c", C.FIGURES / "cycling_panel.png"),
        ("d", C.FIGURES / "differentiation_panel.png"),
        ("e", C.FIGURES / "control_panel.png"),
        ("f", C.FIGURES / "reference_schematic.png"),
    ]
    images = {k: Image.open(p).convert("RGB") for k, p in panels}

    width = 3800
    margin = 90
    gutter = 70
    half = (width - 2 * margin - gutter) // 2
    rows = [
        [("a", width - 2 * margin)],
        [("b", half), ("c", half)],
        [("d", half), ("e", half)],
        [("f", width - 2 * margin)],
    ]

    def resize_to_width(img, w):
        h = int(round(img.size[1] * w / img.size[0]))
        return img.resize((w, h), Image.LANCZOS)

    row_heights = []
    resized = {}
    for row in rows:
        heights = []
        for key, w in row:
            img = resize_to_width(images[key], w)
            resized[key] = img
            heights.append(img.size[1])
        row_heights.append(max(heights))

    total_h = 2 * margin + sum(row_heights) + gutter * (len(rows) - 1)
    canvas = Image.new("RGB", (width, total_h), "white")
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 72)
    except OSError:
        font = ImageFont.load_default()

    y = margin
    for row, rh in zip(rows, row_heights):
        x = margin
        for key, w in row:
            img = resized[key]
            canvas.paste(img, (x, y))
            draw.text((x + 8, y + 4), key, fill="black", font=font)
            x += w + gutter
        y += rh + gutter

    png = C.FIGURES / "Fig3_nasc.png"
    pdf = C.FIGURES / "Fig3_nasc.pdf"
    canvas.save(png, dpi=(300, 300))
    canvas.save(pdf, "PDF", resolution=300.0)
    C.log(f"Wrote {png} ({canvas.size[0]}x{canvas.size[1]}) and {pdf.name}")


def main():
    # Supplementary panels kept from the old figure.
    cycling_panel()
    differentiation_panel()
    control_panel()

    # NASC Fig3 (a/b layout).  Run the dedicated script so the
    # old 6-panel composite is never regenerated.
    script = Path(__file__).resolve().parent / "09_fig3_nasc.py"
    C.log(f"Running official Fig3 script: {script}")
    subprocess.run([sys.executable, str(script)], check=True)


if __name__ == "__main__":
    main()
