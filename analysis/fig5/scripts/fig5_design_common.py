#!/usr/bin/env python3
"""Shared panels for the Fig5 integrated-background design drafts.

The goal is background-as-annotation: the root axis, four initial groups,
cell-type labels and sister relationships are encoded in the result panels
rather than shown as separate textbook figures.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIG5 = HERE.parent
PAPER = FIG5.parents[1]
ROOT = FIG5 / "root_velo"
FIELD = FIG5 / "results/latest_nb2d_exact30_seed0_field.npz"
SOURCE_CSV = FIG5 / "results/source_data/fig5a_umap_velocity.csv"
LABELS = ROOT / "inputs/state_labels.csv"
DIRECTION_EDGES = FIG5 / "results/tables/direction_edges.csv"
VELOCITY_SIM = FIG5 / "results/tables/velocity_direction_similarity.csv"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

INITIAL_ORDER = [
    "Root cap / columella",
    "LRC / epidermis",
    "Cortex / endodermis (CEI)",
    "Vascular / stele",
]
INITIAL_COLORS = {
    "Root cap / columella": "#E6A23C",
    "LRC / epidermis": "#66C2A5",
    "Cortex / endodermis (CEI)": "#FC8D62",
    "Vascular / stele": "#8DA0CB",
}
GROUP_INITIAL = {
    "RootCap_early": "Root cap / columella",
    "RootCap_PD": "Root cap / columella",
    "LRC": "LRC / epidermis",
    "LRC_initial": "LRC / epidermis",
    "Epidermis": "LRC / epidermis",
    "Cortex": "Cortex / endodermis (CEI)",
    "Endodermis": "Cortex / endodermis (CEI)",
    "Xylem": "Vascular / stele",
    "XPP": "Vascular / stele",
    "MCC": "Vascular / stele",
}
MATRIX_ROWS = [
    ("Root cap / columella", ["RootCap_early", "RootCap_PD"]),
    ("LRC / epidermis", ["LRC", "LRC_initial", "Epidermis"]),
    ("Cortex / endodermis (CEI)", ["Cortex", "Endodermis"]),
    ("Vascular / stele", ["Xylem", "XPP", "MCC"]),
]
GROUP_ABBR = {
    "Cortex": "Cor",
    "Endodermis": "End",
    "Epidermis": "Epi",
    "LRC": "LRC",
    "RootCap_early": "RC",
    "Xylem": "Xyl",
    "XPP": "XPP",
    "MCC": "MCC",
    "LRC_initial": "LRCi",
    "RootCap_PD": "RCpd",
}
CELL_ABBR = {
    "Cortex": "Cor",
    "Endodermis": "End",
    "Trichoblast": "Tri",
    "Atrichoblast": "Atr",
    "Lateral Root Cap": "LRC",
    "Columella": "Col",
    "Quiescent Center": "QC",
    "Xylem Pole Pericycle": "XPP",
    "Metaxylem": "MXY",
    "Metaphloem & Companion Cell": "MCC",
    "Procambium": "Pro",
}
# one shared cell-type palette, so panels a and b use identical colors
CELL_ORDER = [
    "Cortex", "Endodermis", "Columella", "Lateral Root Cap",
    "Trichoblast", "Atrichoblast", "Xylem Pole Pericycle",
    "Metaxylem", "Metaphloem & Companion Cell", "Procambium",
    "Quiescent Center",
]
_CELL_CMAP = mpl.colormaps["tab20"]
CELL_COLORS = {ct: _CELL_CMAP(i % _CELL_CMAP.N)
               for i, ct in enumerate(CELL_ORDER)}
LABEL_OFFSET = {
    "Cortex": (0.4, -0.4),
    "Endodermis": (-0.8, -0.2),
    "Trichoblast": (0.4, 0.3),
    "Atrichoblast": (-0.6, 0.4),
    "Lateral Root Cap": (0.2, -0.5),
    "Columella": (-0.3, 0.5),
    "Quiescent Center": (0.3, -0.5),
    "Xylem Pole Pericycle": (0.5, -0.4),
    "Metaxylem": (0.4, 0.3),
    "Metaphloem & Companion Cell": (0.3, 0.2),
    "Procambium": (-0.2, 0.4),
}
STATUS_COLORS = {
    "correct": "#4C72B0",
    "reverse": "#C53030",
    "undirected": "#CBD5E0",
}
STATUS_SYMBOL = {"correct": "●", "reverse": "×", "undirected": "–"}


def _group_labels(ct, lin):
    out = np.full(len(ct), "excluded", dtype=object)
    for i, (c, L) in enumerate(zip(ct, lin)):
        c, L = str(c), str(L)
        if L == "QC/niche":
            out[i] = "QC"
        elif L == "Cortex":
            out[i] = "Cortex"
        elif L == "Endodermis":
            out[i] = "Endodermis"
        elif L == "Epidermis":
            out[i] = "Epidermis"
        elif L == "LRC/epidermis":
            if "initial" in c:
                out[i] = "LRC_initial"
            elif "Lateral root cap" in c:
                out[i] = "LRC"
            elif "Trichoblast" in c or "Atrichoblast" in c:
                out[i] = "Epidermis"
        elif L == "Vascular/stele":
            if "Xylem pole pericycle" in c:
                out[i] = "XPP"
            elif "Phloem companion" in c:
                out[i] = "MCC"
            elif "Xylem" in c:
                out[i] = "Xylem"
        elif L == "Root cap/columella":
            if "MRN1+" in c:
                out[i] = "RootCap_early"
            elif "MRN1-high" in c:
                out[i] = "RootCap_PD"
        elif L == "Cortex / root cap (ambiguous)":
            out[i] = "CortexAmb"
    return out


def load_data():
    if FIELD.exists():
        z = np.load(FIELD, allow_pickle=True)
        cells = np.asarray([str(c) for c in z["cells"]])
        umap = np.asarray(z["x_umap"], dtype=float)
        lab = pd.read_csv(LABELS).set_index("barcode").loc[cells]
        D = dict(
            field=z, cells=cells, umap=umap,
            lineage=lab["lineage"].astype(str).values,
            role=lab["cell_type"].astype(str).values,
        )
        ann = pd.read_csv(ROOT / "inputs/cell_annotation.csv",
                          index_col=0).loc[D["cells"]]
        D["cell_type"] = ann["cell_type"].astype(str).values
        D["dpt"] = ann["dpt_pseudotime"].astype(float).values
        D["zone"] = ann["zone"].astype(str).values
        D["group"] = _group_labels(lab["cell_type"].astype(str).values,
                                   lab["lineage"].astype(str).values)
    else:
        d = pd.read_csv(SOURCE_CSV)
        cells = d["barcode"].astype(str).to_numpy()
        umap = d[["umap1", "umap2"]].to_numpy(dtype=float)
        vemb = d[["velocity_umap1", "velocity_umap2"]].to_numpy(dtype=float)
        field = {"cells": cells, "x_umap": umap, "velocity_umap": vemb}
        D = dict(field=field, cells=cells, umap=umap,
                 lineage=d["lineage"].astype(str).to_numpy(),
                 role=d["cell_type"].astype(str).to_numpy())
        D["cell_type"] = d["cell_type"].astype(str).to_numpy()
        D["dpt"] = d["dpt"].astype(float).to_numpy()
        D["zone"] = d["zone"].astype(str).to_numpy()
        D["group"] = _group_labels(d["cell_type"].astype(str).to_numpy(),
                                   d["lineage"].astype(str).to_numpy())
    D["direction"] = pd.read_csv(DIRECTION_EDGES)
    D["cross_sim"] = pd.read_csv(VELOCITY_SIM)
    return D


def _fancy_box(ax, x, y, w, h, text, edge, face, fs=6.0):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.02",
        linewidth=0.8, edgecolor=edge, facecolor=face, zorder=2)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color="#1A202C", zorder=3, linespacing=1.05)


def draw_axis_glyph(ax, compact=False):
    """Vertical M/E/Ma + root-cap P/D + QC glyph."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    x0, x1 = 0.38, 0.66
    seg = [
        ("Maturation", 0.64, 0.96, "#F4D6DF"),
        ("Elongation", 0.38, 0.64, "#FBE3C4"),
        ("Meristem", 0.12, 0.38, "#D6E6F5"),
        ("Root cap", 0.02, 0.12, "#DCF0D8"),
    ]
    for name, ya, yb, color in seg:
        ax.add_patch(Rectangle((x0, ya), x1 - x0, yb - ya,
                               facecolor=color, edgecolor="#4A5568",
                               linewidth=0.6, zorder=1))
        if not compact or name != "Root cap":
            ax.text((x0 + x1) / 2, (ya + yb) / 2, name,
                    ha="center", va="center", fontsize=5.0,
                    color="#1A202C", zorder=2)
    # QC niche
    ax.add_patch(Rectangle((0.46, 0.105), 0.12, 0.055,
                           facecolor="#C53030", edgecolor="#742A2A",
                           linewidth=0.6, zorder=4))
    ax.text(0.52, 0.132, "QC", ha="center", va="center", fontsize=4.8,
            color="white", zorder=5)
    # developmental arrow
    ax.annotate("", xy=(0.22, 0.96), xytext=(0.22, 0.02),
                arrowprops=dict(arrowstyle="-|>", lw=0.9,
                                color="#4A5568"))
    ax.text(0.16, 0.5, "Mer → Elo → Mat", rotation=90,
            ha="center", va="center", fontsize=4.8, color="#2D3748")
    # root cap P->D
    ax.annotate("", xy=(0.82, 0.02), xytext=(0.82, 0.13),
                arrowprops=dict(arrowstyle="-|>", lw=0.8,
                                color="#4A5568"))
    ax.text(0.88, 0.075, "P→D", ha="left", va="center",
            fontsize=4.8, color="#2D3748")
    ax.text(0.50, 0.995, "within-type axis", ha="center", va="top",
            fontsize=5.2, color="#2D3748")


def draw_initial_tree(ax):
    """Compact four-initial tree, used in the study-system strip."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 0.98, "Four initials around the QC niche",
            ha="left", va="top", fontsize=6.2, color="#1A202C")
    ax.text(0.0, 0.905, "QC maintains initials; it is not a common progenitor",
            ha="left", va="top", fontsize=5.0, color="#742A2A")
    cols = [
        ("Columella\ninitial", ["Columella"], "Root cap / columella"),
        ("LRC / epidermis\ninitial", ["LRC", "Epidermis\n(Tri / Atr)"],
         "LRC / epidermis"),
        ("Cortex / endodermis\ninitial (CEI)", ["Cortex", "Endodermis"],
         "Cortex / endodermis (CEI)"),
        ("Vascular / stele\ninitial", ["Pericycle\n(XPP)", "Procambium\n→ Xylem / MCC"],
         "Vascular / stele"),
    ]
    xs = [0.02, 0.27, 0.52, 0.77]
    w = 0.20
    for x, (init, derivs, group) in zip(xs, cols):
        color = INITIAL_COLORS[group]
        _fancy_box(ax, x, 0.63, w, 0.17, init, color, "#FFFFFF", fs=5.2)
        # derivatives as a single compact box
        txt = "\n".join(derivs)
        _fancy_box(ax, x, 0.24, w, 0.27, txt, color, "#F7FAFC", fs=4.8)
        ax.annotate("", xy=(x + w / 2, 0.53), xytext=(x + w / 2, 0.62),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7,
                                    color=color))
    ax.text(0.0, 0.03,
            "solid = initial → derivative; dashed/sister/positional relations "
            "are not temporal arrows",
            fontsize=4.4, color="#4A5568", ha="left", va="bottom")


def _direction_matrix(D):
    d = D["direction"].set_index(["group", "edge"])
    rows = []
    for group_name, groups in MATRIX_ROWS:
        for g in groups:
            vals = []
            for edge in ("Meristem->Elongation", "Elongation->Maturation",
                         "Proximal->Distal"):
                key = (g, edge)
                if key in d.index:
                    r = d.loc[key]
                    vals.append((str(r["status"]), float(r["E_ratio"])))
                else:
                    vals.append(("na", np.nan))
            rows.append(dict(group=g, initial=group_name, cells=vals))
    return rows


def draw_direction_matrix(ax, D):
    rows = _direction_matrix(D)
    nrow, ncol = len(rows), 3
    im = np.full((nrow, ncol, 3), 1.0)
    for i, row in enumerate(rows):
        for j, (status, ratio) in enumerate(row["cells"]):
            if status == "na":
                color = "#FFFFFF"
            else:
                color = STATUS_COLORS[status]
            im[i, j] = mpl.colors.to_rgb(color)
    ax.imshow(im, aspect="auto")
    for i, row in enumerate(rows):
        for j, (status, ratio) in enumerate(row["cells"]):
            if status == "na":
                continue
            sym = STATUS_SYMBOL[status]
            txt = f"{sym}\n{ratio:.1f}" if np.isfinite(ratio) else sym
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=4.9, linespacing=0.95,
                    color="white" if status in ("correct", "reverse")
                    else "#1A202C")
    ax.set_xticks(range(ncol))
    ax.set_xticklabels(["Mer→Elo", "Elo→Mat", "Prox→Dist"],
                       fontsize=5.4)
    ax.set_yticks(range(nrow))
    ax.set_yticklabels([r["group"] for r in rows], fontsize=5.4)
    for label, row in zip(ax.get_yticklabels(), rows):
        label.set_color(INITIAL_COLORS[row["initial"]])
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-0.5, ncol, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nrow, 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.8)
    ax.tick_params(which="minor", length=0)
    # group separators
    y = -0.5
    for group_name, groups in MATRIX_ROWS:
        y += len(groups)
        if y < nrow - 0.5:
            ax.axhline(y, color="#4A5568", lw=0.7)
    ax.set_title(
        "BurstKin direction by lineage\n"
        "● correct  × reverse  – undirected; cell number = E ratio",
        fontsize=7.6, pad=4)


def _status_arrow(ax, status, ratio, x0, x1, y, color=None):
    color = STATUS_COLORS.get(status, "#4A5568") if color is None else color
    lw = 1.0 + 0.75 * np.clip(np.log2(max(ratio, 1.0)), 0, 4)
    if status == "undirected":
        ax.scatter((x0 + x1) / 2, y, s=22, color=color,
                   edgecolor="white", linewidth=0.4, zorder=3)
    else:
        start, end = (x0, x1) if status == "correct" else (x1, x0)
        ax.annotate("", xy=(end, y), xytext=(start, y),
                    arrowprops=dict(arrowstyle="-|>", lw=lw,
                                    color=color, mutation_scale=7))
    txt = f"{ratio:.1f}" if np.isfinite(ratio) else ""
    ax.text(x1 + 0.025, y, txt, fontsize=4.5, va="center",
            color=color)


def draw_lineage_arrow_map(ax, D):
    """One row per lineage, arrows instead of a matrix."""
    rows = _direction_matrix(D)
    n = len(rows)
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.05, n + 0.45)
    ax.axis("off")
    ax.set_title("Within-lineage direction by cell type",
                 fontsize=8.5, pad=4)
    ax.text(0.50, n + 0.30, "rows grouped by initial; arrow width = E ratio",
            ha="center", va="bottom", fontsize=4.8, color="#4A5568")
    # group bands and names
    start = 0
    for group_name, groups in MATRIX_ROWS:
        end = start + len(groups)
        y_low = (n - 1) - (end - 1) - 0.5
        y_high = (n - 1) - start + 0.5
        ax.add_patch(Rectangle((0.30, y_low), 0.55, y_high - y_low,
                               facecolor=INITIAL_COLORS[group_name],
                               alpha=0.10, edgecolor="none", zorder=0))
        start = end
    for x, label, group in zip(
            [0.30, 0.44, 0.59, 0.73],
            ["Root cap", "LRC/epi", "CEI", "Vascular"],
            INITIAL_ORDER):
        ax.text(x, -0.62, label, fontsize=4.4, ha="left",
                color=INITIAL_COLORS[group], fontweight="bold")
    ax.text(0.40, n + 0.10, "Mer→Elo", fontsize=4.8, ha="center")
    ax.text(0.63, n + 0.10, "Elo→Mat", fontsize=4.8, ha="center")
    for i, row in enumerate(rows):
        y = n - 1 - i
        ax.text(0.305, y, row["group"], ha="right", va="center",
                fontsize=5.2, color=INITIAL_COLORS[row["initial"]])
        status1, ratio1 = row["cells"][0]
        status2, ratio2 = row["cells"][1]
        statusp, ratiop = row["cells"][2]
        if statusp != "na":
            _status_arrow(ax, statusp, ratiop, 0.39, 0.55, y)
            ax.text(0.47, y, "P→D", ha="center", va="center",
                    fontsize=4.2, color="#4A5568")
            continue
        _status_arrow(ax, status1, ratio1, 0.36, 0.50, y)
        _status_arrow(ax, status2, ratio2, 0.57, 0.71, y)
    ax.text(0.305, -0.85, "QC: niche, no within-type axis",
            fontsize=4.6, color="#742A2A", ha="left")
    ax.text(0.39, -0.85, "→ correct   • undirected   ← reverse",
            fontsize=4.3, color="#4A5568", ha="left")


def draw_lineage_small_multiples(ax, D):
    """Small vertical root-axis cartoons, one per lineage."""
    rows = _direction_matrix(D)
    by_group = {g: [] for g in INITIAL_ORDER}
    for row in rows:
        by_group[row["initial"]].append(row)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Lineage tracks: direction on the root axis",
                 fontsize=8.5, pad=4)
    ax.text(0.50, 0.965, "each cartoon: Meristem / Elongation / Maturation "
            "(root cap: Proximal / Distal)",
            ha="center", va="top", fontsize=4.6, color="#4A5568")
    xs = [0.02, 0.265, 0.51, 0.755]
    for x0, group in zip(xs, INITIAL_ORDER):
        color = INITIAL_COLORS[group]
        ax.text(x0 + 0.10, 0.90, group, ha="center", va="bottom",
                fontsize=5.0, color=color, fontweight="bold")
        ax.add_patch(Rectangle((x0 - 0.005, 0.04), 0.225, 0.84,
                               facecolor=color, alpha=0.055,
                               edgecolor="none", zorder=0))
        for k, row in enumerate(by_group[group]):
            y0 = 0.62 - 0.22 * k
            gx = x0 + 0.025
            # mini root-axis bar
            ax.add_patch(Rectangle((gx, y0), 0.055, 0.055,
                                   facecolor="#D6E6F5", edgecolor="none"))
            ax.add_patch(Rectangle((gx, y0 + 0.055), 0.055, 0.045,
                                   facecolor="#FBE3C4", edgecolor="none"))
            ax.add_patch(Rectangle((gx, y0 + 0.100), 0.055, 0.045,
                                   facecolor="#F4D6DF", edgecolor="none"))
            status1, ratio1 = row["cells"][0]
            status2, ratio2 = row["cells"][1]
            statusp, ratiop = row["cells"][2]
            if statusp != "na":
                _status_arrow(ax, statusp, ratiop, x0 + 0.105,
                              x0 + 0.180, y0 + 0.055)
                ax.text(x0 + 0.105, y0 + 0.080, "P→D",
                        fontsize=4.0, color="#4A5568")
            else:
                _status_arrow(ax, status1, ratio1, x0 + 0.105,
                              x0 + 0.180, y0 + 0.025)
                _status_arrow(ax, status2, ratio2, x0 + 0.105,
                              x0 + 0.180, y0 + 0.095)
            ax.text(x0 + 0.025, y0 - 0.022, row["group"],
                    fontsize=4.5, color="#1A202C", ha="left", va="top")
    ax.text(0.02, 0.02, "→ correct   • undirected   ← reverse; "
            "arrow width = E ratio", fontsize=4.5, color="#4A5568")


def _grid_quiver(ax, x, y, u, v, bins=28, sigma=1.6):
    xmin, xmax = np.quantile(x, [0.002, 0.998])
    ymin, ymax = np.quantile(y, [0.002, 0.998])
    pad_x = 0.04 * (xmax - xmin)
    pad_y = 0.04 * (ymax - ymin)
    xmin, xmax = xmin - pad_x, xmax + pad_x
    ymin, ymax = ymin - pad_y, ymax + pad_y
    ix = np.clip(((x - xmin) / (xmax - xmin) * bins).astype(int),
                 0, bins - 1)
    iy = np.clip(((y - ymin) / (ymax - ymin) * bins).astype(int),
                 0, bins - 1)
    flat = iy * bins + ix
    size = bins * bins
    cnt = np.bincount(flat, minlength=size).reshape(bins, bins).astype(float)
    us = np.bincount(flat, weights=u, minlength=size).reshape(bins, bins)
    vs = np.bincount(flat, weights=v, minlength=size).reshape(bins, bins)
    from scipy.ndimage import gaussian_filter
    cs = gaussian_filter(cnt, sigma)
    ux = gaussian_filter(us, sigma) / np.maximum(cs, 1e-6)
    uy = gaussian_filter(vs, sigma) / np.maximum(cs, 1e-6)
    mask = cs > 1.2
    mag = np.hypot(ux, uy)
    q90 = np.quantile(mag[mask], 0.9) if mask.any() else 1.0
    factor = 0.032 * (xmax - xmin) / max(q90, 1e-9)
    xc = xmin + (np.arange(bins) + 0.5) * (xmax - xmin) / bins
    yc = ymin + (np.arange(bins) + 0.5) * (ymax - ymin) / bins
    X, Y = np.meshgrid(xc, yc)
    ax.quiver(X[mask], Y[mask], ux[mask] * factor, uy[mask] * factor,
              angles="xy", scale_units="xy", scale=1, color="#111111",
              alpha=0.72, width=0.0017, headwidth=3.2, headlength=3.8,
              headaxislength=3.6, zorder=6)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)


PRIMARY_GROUPS = ["Cortex", "Endodermis", "Epidermis", "LRC",
                  "Xylem", "XPP", "MCC", "LRC_initial"]
ZONE_ABBR = {"Meristem": "M", "Elongation": "E", "Maturation": "Ma",
             "Proximal": "P", "Distal": "D"}
ZONES = list(ZONE_ABBR)
GROUP_LABEL_OFFSET = {
    "Cortex": (0.25, 0.35), "Endodermis": (-0.25, 0.35),
    "Epidermis": (0.25, 0.35), "LRC": (0.25, -0.35),
    "Xylem": (0.25, 0.35), "XPP": (0.25, -0.35),
    "MCC": (-0.25, 0.30), "LRC_initial": (0.25, 0.35),
}


def draw_mem_state_graph(ax, D, black_labels=False, show_title=True,
                         show_subtitle=True, show_qc_note=True,
                         undirected_marker=True, show_legend=True,
                         correct_black=False, label_x=0.02,
                         label_ha="left", xmax=1.0):
    """State-transition graph: one arrow per evaluated MEM/P->D edge."""
    correct_color = "#1A202C" if correct_black else STATUS_COLORS["correct"]
    d = D["direction"].set_index(["group", "edge"])
    order = []
    for group_name, groups in MATRIX_ROWS:
        for g in groups:
            order.append((g, group_name))
    n = len(order)
    ax.set_xlim(0, xmax)
    top = n + 0.25 if show_subtitle else n - 0.25
    bottom = -0.7 if show_qc_note else -0.35
    ax.set_ylim(bottom, top)
    ax.axis("off")
    if show_title:
        ax.set_title("Within-lineage MEM state transitions",
                     fontsize=8.5, pad=4)
    if show_subtitle:
        ax.text(0.50, n + 0.10,
                "rows grouped by initial; arrow = velocity direction; "
                "width = E ratio", ha="center", va="bottom",
                fontsize=4.7, color="#4A5568")
    start = 0
    for group_name, groups in MATRIX_ROWS:
        end = start + len(groups)
        y_low = (n - 1) - (end - 1) - 0.5
        y_high = (n - 1) - start + 0.5
        ax.add_patch(Rectangle((0.28, y_low), 0.59, y_high - y_low,
                               facecolor=INITIAL_COLORS[group_name],
                               alpha=0.08, edgecolor="none", zorder=0))
        start = end
    for i, (g, group_name) in enumerate(order):
        y = n - 1 - i
        color = INITIAL_COLORS[group_name]
        label_color = "#1A202C" if black_labels else color
        ax.text(label_x, y, g, fontsize=5.2, color=label_color,
                va="center", ha=label_ha)
        # choose stage columns
        if (g, "Proximal->Distal") in d.index:
            edges = [("Proximal->Distal", ["P", "D"], [0.48, 0.68])]
        else:
            edges = [("Meristem->Elongation", ["M", "E"], [0.40, 0.60]),
                     ("Elongation->Maturation", ["E", "Ma"], [0.60, 0.80])]
        pts = {}
        for _, labels, xs in edges:
            for lab, x in zip(labels, xs):
                pts[lab] = (x, y)
        # nodes
        for lab, (x, yy) in pts.items():
            ax.scatter(x, yy, s=58, color=color, edgecolor="white",
                       linewidth=0.8, zorder=4)
            ax.text(x, yy, lab, fontsize=4.2, ha="center", va="center",
                    color="#1A202C", zorder=5)
        # arrows
        for e, labels, xs in edges:
            if (g, e) not in d.index:
                continue
            r = d.loc[(g, e)]
            if str(r["status"]) == "not_testable":
                continue
            p, q = pts[labels[0]], pts[labels[1]]
            lw = 0.8 + 0.55 * np.clip(
                np.log2(max(float(r["E_ratio"]), 1.0)), 0, 4)
            if str(r["status"]) == "undirected":
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#A0AEC0",
                        lw=lw, alpha=0.9, zorder=2)
                if undirected_marker:
                    mx = (p[0] + q[0]) / 2
                    my = (p[1] + q[1]) / 2
                    ax.scatter(mx, my, s=20, facecolor="white",
                               edgecolor="#718096", linewidth=0.6,
                               zorder=3)
            else:
                src, tgt = (p, q) if str(r["status"]) == "correct" else (q, p)
                ax.add_patch(FancyArrowPatch(
                    src, tgt, arrowstyle="-|>", mutation_scale=8,
                    shrinkA=5, shrinkB=5,
                    color=(correct_color
                           if str(r["status"]) == "correct"
                           else STATUS_COLORS[str(r["status"])]),
                    lw=lw, alpha=0.9, zorder=3))
    if show_qc_note:
        ax.text(0.02, -0.55, "QC: niche, no within-type axis",
                fontsize=4.7, color="#742A2A")
    if show_legend:
        handles = [
            mpl.lines.Line2D([0], [0], color=correct_color,
                             lw=1.6, label="correct"),
            mpl.lines.Line2D([0], [0], color=STATUS_COLORS["reverse"],
                             lw=1.6, label="reverse"),
            mpl.lines.Line2D([0], [0], color="#A0AEC0", lw=1.6,
                             label="undirected"),
        ]
        ax.legend(handles=handles, loc="upper left", frameon=False,
                  fontsize=4.7, handlelength=1.2, borderaxespad=0.2)


def draw_qc_outflow(ax, D, colors=None):
    """Descriptive QC -> cell-type outflow from the latest velocity graph."""
    import scipy.sparse as sp
    z = D["field"]
    G = sp.csr_matrix((z["graph_data"], z["graph_indices"],
                       z["graph_indptr"]),
                      shape=tuple(int(x) for x in z["graph_shape"]))
    qc = np.where(D["cell_type"] == "Quiescent Center")[0]
    if len(qc) == 0:
        ax.axis("off")
        return
    targets = [t for t in pd.unique(D["cell_type"])
               if t != "Quiescent Center"]
    rows = []
    total = float(G[qc].sum())
    for t in targets:
        idx = np.where(D["cell_type"] == t)[0]
        mass = float(G[qc][:, idx].sum())
        rows.append((t, mass / total if total > 0 else np.nan))
    rows = sorted(rows, key=lambda x: x[1], reverse=True)[:6]
    # light cell-type background
    cmap = mpl.colormaps["tab10"]
    cats = list(pd.unique(D["cell_type"]))
    for i, t in enumerate(cats):
        m = D["cell_type"] == t
        col = (colors.get(str(t), "#999999") if colors is not None
               else cmap(i % cmap.N))
        ax.scatter(D["umap"][m, 0], D["umap"][m, 1], s=2.0,
                   color=col, alpha=0.22, linewidths=0,
                   rasterized=True, zorder=0)
    qx, qy = np.median(D["umap"][qc, 0]), np.median(D["umap"][qc, 1])
    label_offset = {
        "Cortex": (-0.6, 0.5), "Metaxylem": (0.4, -0.45),
        "Procambium": (-0.4, 0.5), "Lateral Root Cap": (0.45, -0.35),
        "Xylem Pole Pericycle": (-0.6, -0.35),
        "Endodermis": (-0.7, 0.2), "Columella": (0.3, 0.4),
    }
    for t, share in rows:
        idx = np.where(D["cell_type"] == t)[0]
        tx, ty = np.median(D["umap"][idx, 0]), np.median(
            D["umap"][idx, 1])
        end = (qx + 0.92 * (tx - qx), qy + 0.92 * (ty - qy))
        ax.add_patch(FancyArrowPatch(
            (qx, qy), end, arrowstyle="-|>", mutation_scale=7,
            shrinkA=4, shrinkB=2, color="#8C2D2D", lw=1.2,
            alpha=0.9, zorder=3))
        dx, dy = label_offset.get(str(t), (0.35, 0.35))
        ax.text(tx + dx, ty + dy,
                f"{CELL_ABBR.get(str(t), str(t))} {share:.3f}",
                fontsize=4.5, color="#8C2D2D", ha="center", va="center",
                zorder=4, bbox=dict(boxstyle="round,pad=0.10", fc="white",
                                    ec="none", alpha=0.75))
    ax.scatter(qx, qy, s=55, color="#1A202C", edgecolor="white",
               linewidth=0.6, zorder=5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title("QC niche outflow (descriptive)", fontsize=8.5, pad=4)
    ax.text(0.01, 0.01,
            "QC -> cell-type transition share; adjacency, not a lineage tree",
            transform=ax.transAxes, fontsize=4.3, color="#4A5568",
            ha="left", va="bottom")


def draw_mem_edge_graph(ax, D):
    """Fixed primary MEM edges drawn on group|zone UMAP centroids."""
    d = D["direction"][D["direction"].group.isin(PRIMARY_GROUPS)].copy()
    d = d[d.status != "not_testable"]
    zones = set(d.edge.str.split("->").str[0]) | set(
        d.edge.str.split("->").str[1])
    nodes = {}
    for g in PRIMARY_GROUPS:
        for z in zones:
            idx = np.where((D["group"] == g) & (D["zone"] == z))[0]
            if len(idx) < 10:
                continue
            x, y = np.median(D["umap"][idx, 0]), np.median(
                D["umap"][idx, 1])
            nodes[(g, z)] = (float(x), float(y), int(len(idx)))
    ax.scatter(D["umap"][:, 0], D["umap"][:, 1], s=1.8, c="#E6E6E6",
               linewidths=0, rasterized=True, zorder=0)
    # edges first
    for r in d.itertuples():
        a, b = tuple(r.edge.split("->"))
        p = nodes.get((r.group, a))
        q = nodes.get((r.group, b))
        if p is None or q is None:
            continue
        lw = 0.7 + 0.55 * np.clip(np.log2(max(float(r.E_ratio), 1.0)),
                                  0, 4)
        if r.status == "undirected":
            mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
            ax.plot([p[0], q[0]], [p[1], q[1]], color="#A0AEC0",
                    lw=lw, alpha=0.8, zorder=2)
            ax.scatter(mx, my, s=22, facecolor="white",
                       edgecolor="#718096", linewidth=0.7, zorder=3)
        else:
            src, tgt = (p, q) if r.status == "correct" else (q, p)
            ax.add_patch(FancyArrowPatch(
                (src[0], src[1]), (tgt[0], tgt[1]),
                arrowstyle="-|>", mutation_scale=7,
                shrinkA=7, shrinkB=7,
                color=STATUS_COLORS[r.status], lw=lw, alpha=0.9,
                zorder=2))
    # nodes + zone letters
    for (g, z), (x, y, n) in nodes.items():
        color = INITIAL_COLORS[GROUP_INITIAL[g]]
        ax.scatter(x, y, s=45 + 0.08 * n, color=color,
                   edgecolor="white", linewidth=0.8, zorder=4)
        ax.text(x, y, ZONE_ABBR.get(z, z), fontsize=4.2,
                ha="center", va="center", color="#1A202C", zorder=5)
    # one group label per chain
    for g in PRIMARY_GROUPS:
        present = [(z, nodes[(g, z)]) for z in zones if (g, z) in nodes]
        if not present:
            continue
        anchor = next((n for z, n in present
                       if z in ("Meristem", "Proximal")), present[0][1])
        dx, dy = GROUP_LABEL_OFFSET.get(g, (0.2, 0.2))
        ax.text(anchor[0] + dx, anchor[1] + dy, GROUP_ABBR[g],
                fontsize=5.8, fontweight="bold", ha="center", va="center",
                color=INITIAL_COLORS[GROUP_INITIAL[g]], zorder=6,
                bbox=dict(boxstyle="round,pad=0.12", fc="white",
                          ec="none", alpha=0.7))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title("Primary MEM edges + velocity direction",
                 fontsize=8.5, pad=4)
    ax.text(0.01, 0.01,
            "node = group|zone centroid; arrow width = E ratio; "
            "gray line = undirected; sensitivity edges in SI",
            transform=ax.transAxes, fontsize=4.3, color="#4A5568",
            ha="left", va="bottom")
    ax.text(0.99, 0.01, "QC niche not a node",
            transform=ax.transAxes, fontsize=4.3, color="#742A2A",
            ha="right", va="bottom")
    handles = [
        mpl.lines.Line2D([0], [0], color=STATUS_COLORS["correct"],
                         lw=1.6, label="correct"),
        mpl.lines.Line2D([0], [0], color=STATUS_COLORS["reverse"],
                         lw=1.6, label="reverse"),
        mpl.lines.Line2D([0], [0], color="#A0AEC0", lw=1.6,
                         label="undirected"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False,
              fontsize=4.8, handlelength=1.2, borderaxespad=0.2)


GLYPH_OFFSET = {
    "Cortex": (1.6, 0.2), "Endodermis": (-1.6, 0.2),
    "Epidermis": (1.6, 0.0), "LRC": (-1.6, 0.0),
    "Xylem": (1.6, 0.0), "XPP": (-1.6, 0.0),
    "MCC": (-1.8, 0.2), "LRC_initial": (1.6, 0.0),
}


def draw_mem_edge_glyph_umap(ax, D):
    """Group|zone MEM edge glyphs placed at lineage centroids on the UMAP."""
    d = D["direction"][D["direction"].group.isin(PRIMARY_GROUPS)].copy()
    d = d[d.status != "not_testable"]
    ax.scatter(D["umap"][:, 0], D["umap"][:, 1], s=1.6, c="#E6E6E6",
               linewidths=0, rasterized=True, zorder=0)
    for g in PRIMARY_GROUPS:
        idx = np.where(D["group"] == g)[0]
        if len(idx) < 10:
            continue
        gx, gy = np.median(D["umap"][idx, 0]), np.median(
            D["umap"][idx, 1])
        color = INITIAL_COLORS[GROUP_INITIAL[g]]
        ax.scatter(gx, gy, s=70, color=color, edgecolor="white",
                   linewidth=0.8, zorder=5)
        ax.text(gx, gy + 0.60, GROUP_ABBR[g], fontsize=6.0,
                fontweight="bold", ha="center", va="bottom",
                color=color, zorder=6,
                bbox=dict(boxstyle="round,pad=0.10", fc="white",
                          ec="none", alpha=0.75))
        rows = d[d.group == g]
        edges = list(rows.edge)
        is_pd = any("Proximal->Distal" in e for e in edges)
        zones = ["P", "D"] if is_pd else ["M", "E", "Ma"]
        dx, dy = GLYPH_OFFSET.get(g, (1.4, 0.0))
        cx, cy = gx + dx, gy + dy
        width = 1.20 if not is_pd else 0.70
        xs = np.linspace(cx - width / 2, cx + width / 2, len(zones))
        pts = {z: (float(x), float(cy)) for z, x in zip(zones, xs)}
        for e in edges:
            z1, z2 = e.split("->")
            z1 = ZONE_ABBR.get(z1, z1)
            z2 = ZONE_ABBR.get(z2, z2)
            if z1 not in pts or z2 not in pts:
                continue
            r = rows[rows.edge == e].iloc[0]
            p, q = pts[z1], pts[z2]
            lw = 0.7 + 0.55 * np.clip(np.log2(max(float(r.E_ratio), 1.0)),
                                      0, 4)
            if r.status == "undirected":
                mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#A0AEC0",
                        lw=lw, alpha=0.85, zorder=2)
                ax.scatter(mx, my, s=10, facecolor="white",
                           edgecolor="#718096", linewidth=0.5, zorder=3)
            else:
                src, tgt = (p, q) if r.status == "correct" else (q, p)
                ax.add_patch(FancyArrowPatch(
                    src, tgt, arrowstyle="-|>", mutation_scale=5,
                    shrinkA=2, shrinkB=2,
                    color=STATUS_COLORS[r.status], lw=lw,
                    alpha=0.9, zorder=2))
        for z, (x, y) in pts.items():
            ax.scatter(x, y, s=28, color=color, edgecolor="white",
                       linewidth=0.5, zorder=4)
            ax.text(x, y, z, fontsize=3.8, ha="center", va="center",
                    color="#1A202C", zorder=5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title("Primary MEM edges on the lineage UMAP",
                 fontsize=8.5, pad=4)
    ax.text(0.01, 0.01,
            "Dots: group centroid + M/E/Ma (or P/D) edge glyph; "
            "arrow colour = direction; width = E ratio",
            transform=ax.transAxes, fontsize=4.2, color="#4A5568",
            ha="left", va="bottom")
    ax.text(0.99, 0.01, "sensitivity edges in SI",
            transform=ax.transAxes, fontsize=4.2, color="#4A5568",
            ha="right", va="bottom")
    handles = [
        mpl.lines.Line2D([0], [0], color=STATUS_COLORS["correct"],
                         lw=1.6, label="correct"),
        mpl.lines.Line2D([0], [0], color=STATUS_COLORS["reverse"],
                         lw=1.6, label="reverse"),
        mpl.lines.Line2D([0], [0], color="#A0AEC0", lw=1.6,
                         label="undirected"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False,
              fontsize=4.6, handlelength=1.2, borderaxespad=0.2)


def draw_dpt_state_transition_umap(ax, D, black_labels=False,
                                   correct_black=False,
                                   undirected_marker=True,
                                   show_title=True, show_note=True):
    """UMAP colored by within-cell-type DPT, with one arrow per MEM edge."""
    correct_color = "#1A202C" if correct_black else STATUS_COLORS["correct"]
    umap = D["umap"]
    dpt = D["dpt"]
    ct = D["cell_type"]
    rank = np.full(len(dpt), np.nan)
    for t in pd.unique(ct):
        idx = np.where(ct == t)[0]
        if str(t) == "Quiescent Center":
            continue
        rank[idx] = pd.Series(dpt[idx]).rank(pct=True).values
    cmap = mpl.colormaps["viridis"]
    ok = np.isfinite(rank)
    ax.scatter(umap[ok, 0], umap[ok, 1], c=rank[ok], cmap=cmap,
               vmin=0, vmax=1, s=3.0, alpha=0.55, linewidths=0,
               rasterized=True, zorder=0)
    ax.scatter(umap[~ok, 0], umap[~ok, 1], c="#D9D9D9", s=3.0,
               alpha=0.35, linewidths=0, rasterized=True, zorder=0)
    d = D["direction"][D["direction"].group.isin(PRIMARY_GROUPS)].copy()
    d = d[d.status != "not_testable"]
    nodes = {}
    for g in PRIMARY_GROUPS:
        for z in pd.unique(d[d.group == g].edge.str.split("->").explode()):
            idx = np.where((D["group"] == g) & (D["zone"] == z))[0]
            if len(idx) >= 10:
                nodes[(g, z)] = (
                    float(np.median(umap[idx, 0])),
                    float(np.median(umap[idx, 1])),
                    int(len(idx)))
    for r in d.itertuples():
        a, b = r.edge.split("->")
        p, q = nodes.get((r.group, a)), nodes.get((r.group, b))
        if p is None or q is None:
            continue
        lw = 0.8 + 0.55 * np.clip(np.log2(max(float(r.E_ratio), 1.0)),
                                  0, 4)
        if r.status == "undirected":
            ax.plot([p[0], q[0]], [p[1], q[1]], color="#A0AEC0",
                    lw=lw, alpha=0.85, zorder=2)
            if undirected_marker:
                mx = (p[0] + q[0]) / 2
                my = (p[1] + q[1]) / 2
                ax.scatter(mx, my, s=18, facecolor="white",
                           edgecolor="#718096", linewidth=0.6, zorder=3)
        else:
            src, tgt = (p, q) if r.status == "correct" else (q, p)
            ax.add_patch(FancyArrowPatch(
                (src[0], src[1]), (tgt[0], tgt[1]),
                arrowstyle="-|>", mutation_scale=7,
                shrinkA=5, shrinkB=5,
                color=correct_color if r.status == "correct"
                else STATUS_COLORS[r.status], lw=lw, alpha=0.95,
                zorder=3))
    for (g, z), (x, y, n) in nodes.items():
        color = INITIAL_COLORS[GROUP_INITIAL[g]]
        ax.scatter(x, y, s=40 + 0.05 * n, color=color,
                   edgecolor="white", linewidth=0.7, zorder=4)
        ax.text(x, y, ZONE_ABBR.get(z, z), fontsize=3.8,
                ha="center", va="center", color="#1A202C", zorder=5)
    for g in PRIMARY_GROUPS:
        present = [(z, nodes[(g, z)]) for z in ZONES
                   if (g, z) in nodes]
        if not present:
            continue
        anchor = next((v for z, v in present
                       if z in ("Meristem", "Proximal")), present[0][1])
        dx, dy = GROUP_LABEL_OFFSET.get(g, (0.2, 0.2))
        ax.text(anchor[0] + dx, anchor[1] + dy, GROUP_ABBR[g],
                fontsize=5.4, fontweight="bold", ha="center", va="center",
                color=("#1A202C" if black_labels
                       else INITIAL_COLORS[GROUP_INITIAL[g]]), zorder=6,
                bbox=dict(boxstyle="round,pad=0.10", fc="white",
                          ec="none", alpha=0.7))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    if show_title:
        ax.set_title("MEM DPT progress + state-transition arrows",
                     fontsize=8.0, pad=4)
    if show_note:
        ax.text(0.01, 0.01,
                "color = within-cell-type DPT; one arrow per evaluated "
                "M→E/E→Ma or P→D edge; width = E ratio",
                transform=ax.transAxes, fontsize=4.1, color="#2D3748",
                ha="left", va="bottom")
    sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap=cmap)
    cb = ax.figure.colorbar(sm, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("within-lineage DPT progress", fontsize=5.0)
    cb.ax.tick_params(labelsize=4.5)
    handles = [
        mpl.lines.Line2D([0], [0], color=correct_color,
                         lw=1.5, label="correct"),
        mpl.lines.Line2D([0], [0], color=STATUS_COLORS["reverse"],
                         lw=1.5, label="reverse"),
        mpl.lines.Line2D([0], [0], color="#A0AEC0", lw=1.5,
                         label="undirected"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False,
              fontsize=4.5, handlelength=1.1, borderaxespad=0.2)
    return cb.ax


def draw_dpt_velocity_umap(ax, D):
    """UMAP colored by within-cell-type DPT progress + velocity arrows."""
    umap = D["umap"]
    dpt = D["dpt"]
    ct = D["cell_type"]
    rank = np.full(len(dpt), np.nan)
    for t in pd.unique(ct):
        idx = np.where(ct == t)[0]
        if str(t) == "Quiescent Center":
            continue
        rank[idx] = pd.Series(dpt[idx]).rank(pct=True).values
    cmap = mpl.colormaps["viridis"]
    ok = np.isfinite(rank)
    ax.scatter(umap[ok, 0], umap[ok, 1], c=rank[ok], cmap=cmap,
               vmin=0, vmax=1, s=3.2, alpha=0.85, linewidths=0,
               rasterized=True)
    ax.scatter(umap[~ok, 0], umap[~ok, 1], c="#D9D9D9", s=3.2,
               alpha=0.45, linewidths=0, rasterized=True)
    _grid_quiver(ax, umap[:, 0], umap[:, 1],
                 np.asarray(D["field"]["velocity_umap"], dtype=float)[:, 0],
                 np.asarray(D["field"]["velocity_umap"], dtype=float)[:, 1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title("MEM progress + velocity arrows", fontsize=8.0, pad=4)
    ax.text(0.01, 0.01,
            "color: within-cell-type DPT percentile (0 → 1); "
            "arrows: velocity_umap; gray: QC/no axis",
            transform=ax.transAxes, fontsize=4.2, color="#2D3748",
            ha="left", va="bottom")
    sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap=cmap)
    cb = ax.figure.colorbar(sm, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("within-lineage DPT progress", fontsize=5.0)
    cb.ax.tick_params(labelsize=4.5)


def draw_umap(ax, D, annotate=True):
    vals = D["lineage"]
    cats = list(pd.unique(vals))
    palette = mpl.colormaps["tab10"]
    for i, c in enumerate(cats):
        m = vals == c
        ax.scatter(D["umap"][m, 0], D["umap"][m, 1], s=3.0,
                   color=palette(i % palette.N), alpha=0.65,
                   linewidths=0, rasterized=True, label=str(c))
    if annotate:
        for ct in pd.unique(D["cell_type"]):
            m = D["cell_type"] == ct
            if not m.any():
                continue
            x, y = np.median(D["umap"][m, 0]), np.median(D["umap"][m, 1])
            dx, dy = LABEL_OFFSET.get(str(ct), (0.2, 0.2))
            ax.text(x + dx, y + dy, CELL_ABBR.get(str(ct), str(ct)),
                    fontsize=5.0, fontweight="bold", ha="center",
                    va="center", color="#1A202C", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white",
                              ec="none", alpha=0.78))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title("cell types on the lineage UMAP", fontsize=8.0, pad=4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02),
              ncol=2, fontsize=4.6, frameon=False, markerscale=1.8,
              handletextpad=0.2, columnspacing=0.8, borderaxespad=0.0)


def draw_axis_inset(parent_ax):
    """Small axis glyph in an inset, for the compact scheme 2."""
    ins = parent_ax.inset_axes([0.01, 0.02, 0.19, 0.34])
    draw_axis_glyph(ins, compact=True)
    ins.patch.set_facecolor("white")
    ins.patch.set_alpha(0.90)


def fig_colorbar(ax, im):
    fig = ax.figure
    return fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)


def color_edge_ticks(ax):
    for label in ax.get_yticklabels():
        txt = label.get_text()
        g = txt.split(" ")[0]
        if g in GROUP_INITIAL:
            label.set_color(INITIAL_COLORS[GROUP_INITIAL[g]])
