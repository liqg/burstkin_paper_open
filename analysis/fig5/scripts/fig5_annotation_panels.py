#!/usr/bin/env python3
"""cell_labels annotation panels used by the final Fig5 (panels a and b)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch

HERE = Path(__file__).resolve().parent
FIG5 = HERE.parent
CELL_LABELS_CSV = FIG5 / "annotation/cell_labels.csv"
TAB = FIG5 / "results/tables"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load_module("fig5_common", HERE / "fig5_design_common.py")

CELL_ORDER = [
    "Root cap/columella", "Cortex ERS+",
    "Cortex (early/meristematic)", "Cortex mature",
    "Xylem pole pericycle", "Quiescent center", "Xylem",
    "Lateral root cap", "LRC/epidermis initial", "Endodermis ERS+",
    "Epidermis (trichoblast)", "Endodermis ERS-", "Cortex ERS-",
    "Vascular initial", "Phloem companion cell",
    "Epidermis (atrichoblast)",
]
CELL_ABBR = {
    "Root cap/columella": "RC",
    "Cortex ERS+": "Cor+",
    "Cortex (early/meristematic)": "Cor-E",
    "Cortex mature": "Cor-Ma",
    "Xylem pole pericycle": "XPP",
    "Quiescent center": "QC",
    "Xylem": "Xyl",
    "Lateral root cap": "LRC",
    "LRC/epidermis initial": "LRCi",
    "Endodermis ERS+": "End+",
    "Epidermis (trichoblast)": "Tri",
    "Endodermis ERS-": "End-",
    "Cortex ERS-": "Cor-",
    "Vascular initial": "Vas",
    "Phloem companion cell": "MCC",
    "Epidermis (atrichoblast)": "Atr",
}
_CELL_CMAP = mpl.colormaps["tab20"]
_CELL_BASE = {
    "Root cap/columella": 0, "Cortex ERS+": 1, "Cortex mature": 2,
    "Xylem pole pericycle": 3, "Quiescent center": 4, "Xylem": 5,
    "Lateral root cap": 6, "LRC/epidermis initial": 7,
    "Endodermis ERS+": 8, "Epidermis (trichoblast)": 9,
    "Endodermis ERS-": 10, "Cortex ERS-": 11, "Vascular initial": 12,
    "Phloem companion cell": 13, "Epidermis (atrichoblast)": 14,
}
CELL_COLORS = {ct: _CELL_CMAP(i % _CELL_CMAP.N)
             for ct, i in _CELL_BASE.items()}
CELL_COLORS["Cortex (early/meristematic)"] = "#3182BD"
QC_CLUSTERS = [11, 12]
CELL_LABEL_OFFSET = {
    "Root cap/columella": (0.0, 0.9),
    "Cortex ERS+": (-0.9, 0.6),
    "Cortex (early/meristematic)": (-0.9, 0.0),
    "Cortex mature": (0.0, -0.9),
    "Xylem pole pericycle": (0.0, -0.9),
    "Quiescent center": (0.0, 0.9),
    "Xylem": (0.9, 0.0),
    "Lateral root cap": (0.0, 0.9),
    "LRC/epidermis initial": (0.9, 0.0),
    "Endodermis ERS+": (-0.9, 0.0),
    "Epidermis (trichoblast)": (0.8, 0.5),
    "Endodermis ERS-": (0.0, 0.9),
    "Cortex ERS-": (0.0, 0.9),
    "Vascular initial": (0.9, -0.4),
    "Phloem companion cell": (0.8, 0.0),
    "Epidermis (atrichoblast)": (-0.9, 0.4),
}


def load_cell_labels(D):
    v = pd.read_csv(CELL_LABELS_CSV).set_index("barcode").loc[D["cells"]]
    v["leiden"] = v["leiden"].astype(int)
    return v


def celltype_umap(fig, spec, D, cell_labels):
    ax = fig.add_subplot(spec)
    ct = cell_labels["cell_type"].astype(str).values
    for c in CELL_ORDER:
        m = ct == c
        ax.scatter(D["umap"][m, 0], D["umap"][m, 1], s=3.0,
                   color=CELL_COLORS[c], alpha=0.65, linewidths=0,
                   rasterized=True, label=f"{c} ({CELL_ABBR[c]})")
    for c in CELL_ORDER:
        m = ct == c
        x = float(np.median(D["umap"][m, 0]))
        y = float(np.median(D["umap"][m, 1]))
        dx, dy = CELL_LABEL_OFFSET.get(c, (0.0, 0.8))
        ax.text(x + dx, y + dy, CELL_ABBR[c], fontsize=4.8,
                fontweight="bold", ha="center", va="center",
                color="#1A202C", zorder=5,
                bbox=dict(boxstyle="round,pad=0.10", fc="white",
                          ec="none", alpha=0.78))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title("cell types on the UMAP", fontsize=8.5, pad=4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10),
              ncol=3, fontsize=4.6, frameon=False, markerscale=2.0,
              handletextpad=0.2, columnspacing=0.8,
              borderaxespad=0.0)
    return ax


QC_KEYS = [
    ("Cortex_early", "Cortex (early/meristematic)"),
    ("Xylem", "Xylem"),
    ("Endodermis_ERS", "Endodermis ERS+"),
    ("LRC_initial", "LRC/epidermis initial"),
    ("Vascular_initial", "Vascular initial"),
]


def qc_class_umap(fig, spec, D, cell_labels):
    """QC outflow to the adjacent cell types only."""
    import scipy.sparse as sp
    ax = fig.add_subplot(spec)
    ct = cell_labels["cell_type"].astype(str).values
    for c in CELL_ORDER:
        m = ct == c
        ax.scatter(D["umap"][m, 0], D["umap"][m, 1], s=2.0,
                   color=CELL_COLORS[c], alpha=0.28, linewidths=0,
                   rasterized=True, zorder=0)
    z = D["field"]
    qc = np.where(np.isin(cell_labels["leiden"].values, QC_CLUSTERS))[0]
    qx = float(np.median(D["umap"][qc, 0]))
    qy = float(np.median(D["umap"][qc, 1]))
    if "graph_data" in z:
        G = sp.csr_matrix((z["graph_data"], z["graph_indices"],
                           z["graph_indptr"]),
                          shape=tuple(int(x) for x in z["graph_shape"]))
        n = len(ct)
        f_qc = len(qc) / n
        rows = []
        for t in CELL_ORDER:
            if t == "Quiescent center":
                continue
            idx = np.where(ct == t)[0]
            if len(idx) < 30:
                continue
            f_t = len(idx) / n
            m_qt = float(G[qc][:, idx].sum())
            m_tq = float(G[idx][:, qc].sum())
            e_qt = m_qt / f_t
            e_tq = m_tq / f_qc
            if not np.isfinite(e_qt) or not np.isfinite(e_tq):
                continue
            if e_qt <= e_tq:
                continue
            rows.append(dict(cell_type=t, e_qt=e_qt,
                             x=float(np.median(D["umap"][idx, 0])),
                             y=float(np.median(D["umap"][idx, 1]))))
        rows = sorted(rows, key=lambda r: r["e_qt"], reverse=True)[:5]
        for r in rows:
            tx, ty = r["x"], r["y"]
            end = (qx + 0.93 * (tx - qx), qy + 0.93 * (ty - qy))
            ax.add_patch(FancyArrowPatch(
                (qx, qy), end, arrowstyle="-|>", mutation_scale=8,
                shrinkA=6, shrinkB=6, color="#8C2D2D", lw=1.3,
                alpha=0.95, zorder=3))
            ax.scatter(tx, ty, s=44, color=CELL_COLORS[r["cell_type"]],
                       edgecolor="white", linewidth=0.7, zorder=4)
    else:
        # Redraw the five arrows from the frozen per-method table when the
        # field graph (not distributed) is absent.
        qcp = pd.read_csv(TAB / "fig5_qc_percell_methods.csv").set_index(
            "method")
        row = qcp.loc["BurstKin"]
        for key, t in QC_KEYS:
            idx = np.where(ct == t)[0]
            if len(idx) < 30:
                continue
            status = str(row.get(f"status_{key}", "not_testable"))
            if status == "not_testable":
                continue
            tx = float(np.median(D["umap"][idx, 0]))
            ty = float(np.median(D["umap"][idx, 1]))
            if status == "undirected":
                ax.plot([qx, tx], [qy, ty], color="#A0AEC0", lw=1.1,
                        alpha=0.9, zorder=2)
                ax.scatter((qx + tx) / 2, (qy + ty) / 2, s=18,
                           facecolor="white", edgecolor="#718096",
                           linewidth=0.6, zorder=3)
            else:
                src, dst = ((qx, qy), (tx, ty)) if status == "correct"                     else ((tx, ty), (qx, qy))
                ax.add_patch(FancyArrowPatch(
                    src, dst, arrowstyle="-|>", mutation_scale=8,
                    shrinkA=6, shrinkB=6, color="#8C2D2D", lw=1.3,
                    alpha=0.95, zorder=3))
            ax.scatter(tx, ty, s=44, color=CELL_COLORS[t],
                       edgecolor="white", linewidth=0.7, zorder=4)
    ax.scatter(qx, qy, s=60, color="#1A202C", edgecolor="white",
               linewidth=0.6, zorder=5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title("QC -> adjacent cell types (net outward)", fontsize=8.5,
                 pad=4)
    return ax
