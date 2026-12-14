#!/usr/bin/env python3
"""Final Fig5: reference directions, method completeness, controls/fairness.

a  cell_labels annotation UMAP + within-type axis
b  QC -> adjacent cell types
c  MEM DPT progress + within-lineage state graph
d  QC direction completeness (5 arrows from b)
e  MEM direction completeness (18 edges from c)
f  negative controls on the MEM18 edge set
g  DPT axis-source sensitivity on the MEM18 edge set
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import Bbox
from PIL import Image

HERE = Path(__file__).resolve().parent
FIG5 = HERE.parent
FIG = FIG5 / "figures"
TAB = FIG5 / "results/tables"
OUT_PNG = FIG / "Fig5.png"
FIG.mkdir(parents=True, exist_ok=True)
OUT_PDF = FIG / "Fig5.pdf"

METHODS = [
    "BurstKin", "scVelo_stochastic", "scVelo_dynamical", "velocyto",
    "UniTVelo", "scVelo_deterministic", "TopicVelo", "cell2fate",
]
DISPLAY = {
    "BurstKin": "BurstKin",
    "scVelo_stochastic": "scVelo (stoch.)",
    "scVelo_dynamical": "scVelo (dyn.)",
    "velocyto": "velocyto",
    "UniTVelo": "UniTVelo",
    "scVelo_deterministic": "scVelo (det.)",
    "TopicVelo": "TopicVelo",
    "cell2fate": "cell2fate",
}
STATUS_COLORS = {"correct": "#1A202C", "reverse": "#C53030",
                 "undirected": "#A0AEC0"}
METHOD_COLORS = {
    "BurstKin": "#1A202C",
    "scVelo_stochastic": "#2B6CB0",
    "scVelo_dynamical": "#63B3ED",
    "velocyto": "#DD6B20",
    "UniTVelo": "#38A169",
    "scVelo_deterministic": "#90CDF4",
    "TopicVelo": "#805AD5",
    "cell2fate": "#D53F8C",
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def yaxis_left(fig, ax, renderer):
    xs = [lab.get_window_extent(renderer).x0
          for lab in ax.get_yticklabels()
          if lab.get_visible() and lab.get_text()]
    if not xs:
        xs = [ax.get_window_extent(renderer).x0]
    return fig.transFigure.inverted().transform((min(xs), 0))[0]


VP = load_module("fig5_annotation_panels", HERE / "fig5_annotation_panels.py")
C = VP.C


def counts(df, method, n):
    d = df[df.method == method] if "method" in df.columns else df.loc[method]
    if "method" in df.columns:
        s = d.status.value_counts()
        return {k: int(s.get(k, 0)) for k in
                ("correct", "reverse", "undirected")}
    return {k: int(d.get(k, 0)) for k in
            ("correct", "reverse", "undirected")}


def bars(ax, summary, qc):
    ax.set_title("QC direction (5 arrows, per-cell)" if qc
                 else "MEM direction (18 edges)", fontsize=8.5, pad=4)
    n = 5 if qc else 18
    y = np.arange(len(METHODS))
    for i, m in enumerate(METHODS):
        c = counts(summary, m, n)
        left = 0
        for st in ("correct", "reverse", "undirected"):
            ax.barh(i, c[st], left=left, height=0.62,
                    color=STATUS_COLORS[st], edgecolor="white",
                    linewidth=0.4)
            left += c[st]
        ax.text(left + 0.25, i, f"{c['correct']}/{c['reverse']}/"
                f"{c['undirected']}", va="center", fontsize=5.2)
    ax.set_yticks(y)
    ax.set_yticklabels([DISPLAY[m] for m in METHODS], fontsize=5.6)
    ax.invert_yaxis()
    ax.set_xlim(0, n + 2.2)
    ax.set_xticks(range(0, n + 1, 1 if n <= 5 else 2))
    ax.tick_params(axis="x", labelsize=5.2)
    ax.tick_params(axis="y", pad=1)
    ax.set_xlabel("edges", fontsize=5.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def controls_panel(ax):
    s = pd.read_csv(TAB / "fig5_controls_summary_all.csv")
    s = s[s.metric.isin(["c18_correct", "c18_reverse",
                         "c18_undirected"])].copy()
    s["metric"] = s["metric"].str.replace("c18_", "", regex=False)
    order = ["real", "label_shuffle_within_group", "label_shuffle_global",
             "random_field", "unspliced_shuffle", "velocity_shuffle"]
    labels = ["real", "label within", "label global", "random field",
              "unspliced shuffle", "velocity shuffle"]
    p = (s.pivot(index="control", columns="metric", values="mean")
         .loc[order])
    y = np.arange(len(order))
    left = np.zeros(len(order))
    for st in ("correct", "reverse", "undirected"):
        vals = p[st].to_numpy()
        ax.barh(y, vals, left=left, height=0.58,
                color=STATUS_COLORS[st], edgecolor="white",
                linewidth=0.4)
        left += vals
    for i in range(len(order)):
        c = p.iloc[i]
        ax.text(left[i] + 0.25, i,
                f"{c['correct']:.0f}/{c['reverse']:.0f}/"
                f"{c['undirected']:.0f}", va="center", fontsize=4.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=5.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 21.5)
    ax.set_xticks(np.arange(0, 19, 2))
    ax.set_xlabel("MEM edges (of 18)", fontsize=5.8)
    ax.tick_params(axis="x", labelsize=5.2)
    ax.set_title("Negative controls (18 MEM edges)", fontsize=8.5, pad=4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def fairness(ax, fair):
    order = ["BurstKin", "scVelo (own 30-NN)",
             "UniTVelo (own 30-NN)", "TopicVelo (own 30-NN)",
             "cell2fate (latent-module 30-NN)"]
    labels = ["BurstKin", "scVelo (stoch.)", "UniTVelo", "TopicVelo",
              "cell2fate"]
    x = np.arange(len(order))
    for m in METHODS:
        d = fair[fair.method == m].set_index("zone_source").reindex(order)
        if d.correct.isna().any():
            continue
        color = METHOD_COLORS.get(m, "#718096")
        lw = 2.0 if m == "BurstKin" else (
            1.7 if m == "scVelo_stochastic" else 1.2)
        z = 4 if m == "BurstKin" else (3 if m == "scVelo_stochastic" else 2)
        ax.plot(x, d.correct.values, marker="o", ms=2.8, color=color,
                lw=lw, ls="-", zorder=z, label=DISPLAY[m])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=4.8)
    ax.set_xlabel("DPT axis source", fontsize=5.8)
    ax.set_ylabel("correct MEM edges (of 18)", fontsize=5.8)
    ax.set_ylim(0, 18)
    ax.tick_params(axis="y", labelsize=5.2)
    ax.set_title("DPT axis-source sensitivity", fontsize=8.5, pad=4)
    ax.legend(fontsize=4.2, frameon=False, loc="upper right", ncol=2,
              handlelength=1.1, columnspacing=0.8, handletextpad=0.4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#E2E8F0", lw=0.5)
    ax.text(0.02, 0.02, "BurstKin axis is the main axis; "
            "scVelo axis is the independent check",
            transform=ax.transAxes, fontsize=4.4, color="#4A5568",
            ha="left", va="bottom")


def main():
    D = C.load_data()
    cell_labels = VP.load_cell_labels(D)
    qc = pd.read_csv(
        TAB / "fig5_qc_percell_methods.csv").set_index("method")
    mem = pd.read_csv(TAB / "fig5_mem18_edges.csv")
    mem_sum = pd.read_csv(TAB / "fig5_mem18_methods.csv", index_col=0)
    fair = pd.read_csv(TAB / "fig5_mem18_fairness.csv")

    fig = plt.figure(figsize=(19.0, 15.8))
    sx = 15.4 / 19.0
    row1 = fig.add_gridspec(
        1, 3, left=0.035 * sx, right=0.985 * sx, top=0.955, bottom=0.705,
        width_ratios=[1.00, 1.00, 1.35], wspace=0.20)
    sub_a = row1[0, 0].subgridspec(1, 2, width_ratios=[1.0, 0.30],
                                   wspace=0.10)
    ax_umap = VP.celltype_umap(fig, sub_a[0, 0], D, cell_labels)
    sub_axis = sub_a[0, 1].subgridspec(
        3, 1, height_ratios=[0.25, 0.50, 0.25], hspace=0.0)
    ax_axis = fig.add_subplot(sub_axis[1, 0])
    C.draw_axis_glyph(ax_axis)
    ax_qc = VP.qc_class_umap(fig, row1[0, 1], D, cell_labels)
    ax_dpt = fig.add_subplot(row1[0, 2])
    cb_ax = C.draw_dpt_state_transition_umap(
        ax_dpt, D, black_labels=True, correct_black=True,
        undirected_marker=False, show_title=False, show_note=False)
    ax_mem = fig.add_axes((0.815, 0.705, 0.170, 0.250))
    C.draw_mem_state_graph(
        ax_mem, D, black_labels=True, show_title=False,
        show_subtitle=False, show_qc_note=False, undirected_marker=False,
        show_legend=False, correct_black=True, label_x=0.26,
        label_ha="right", xmax=0.88)
    gap_ab = ax_qc.get_position().x0 - ax_axis.get_position().x1
    half = gap_ab / 2
    p = ax_qc.get_position()
    ax_qc.set_position([p.x0 - half, p.y0, p.width, p.height])
    shift_c = ((ax_qc.get_position().x1 + half)
               - ax_dpt.get_position().x0)
    for a in (ax_dpt, cb_ax, ax_mem):
        p = a.get_position()
        a.set_position([p.x0 + shift_c, p.y0, p.width, p.height])
    dy = ax_qc.get_position().y1 - ax_umap.get_position().y1
    for a in (ax_umap, ax_axis):
        p = a.get_position()
        a.set_position([p.x0, p.y0 + dy, p.width, p.height])
    p1 = ax_dpt.get_position()
    p2 = ax_mem.get_position()
    fig.text((p1.x0 + p2.x1) / 2, 0.962,
             "MEM DPT progress + state-transition arrows",
             ha="center", va="bottom", fontsize=8.0)

    right = ax_mem.get_position().x1
    row2 = fig.add_gridspec(
        1, 4, left=0.0486, right=right, top=0.635, bottom=0.420,
        width_ratios=[0.95, 1.25, 1.00, 1.00], wspace=0.28)
    ax_d = fig.add_subplot(row2[0, 0])
    bars(ax_d, qc, qc=True)
    ax_e = fig.add_subplot(row2[0, 1])
    bars(ax_e, mem_sum, qc=False)
    ax_e.set_xlabel("")
    ax_f = fig.add_subplot(row2[0, 2])
    controls_panel(ax_f)
    ax_g = fig.add_subplot(row2[0, 3])
    fairness(ax_g, fair)
    handles = [mpl.patches.Patch(color=STATUS_COLORS[s], label=s)
               for s in ("correct", "reverse", "undirected")]
    xe = (ax_e.get_position().x0 + ax_e.get_position().x1) / 2

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    gbb = ax_g.xaxis.label.get_window_extent(renderer)
    y_align = fig.transFigure.inverted().transform(
        (0, (gbb.y0 + gbb.y1) / 2))[1]
    leg = fig.legend(handles=handles, loc="center", ncol=3,
                     bbox_to_anchor=(xe, y_align), fontsize=5.0,
                     frameon=False, handlelength=1.0)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    lbb = leg.get_window_extent(renderer)
    legend_bottom = fig.transFigure.inverted().transform((0, lbb.y0))[1]
    label_bottom = fig.transFigure.inverted().transform((0, gbb.y0))[1]
    gap = 0.010
    fig.text(0.018 * sx, 0.972, "a", fontsize=18, fontweight="bold",
             va="top", ha="left")
    for ax, letter in ((ax_qc, "b"), (ax_dpt, "c"), (ax_d, "d"),
                       (ax_e, "e"), (ax_f, "f"), (ax_g, "g")):
        x = yaxis_left(fig, ax, renderer) - gap
        if letter == "d":
            x = 0.018 * sx
        y = 0.972 if letter in ("b", "c") else (
            ax.get_position().y1 + 0.008)
        va = "top" if letter in ("b", "c") else "bottom"
        fig.text(x, y, letter, fontsize=18, fontweight="bold",
                 va=va, ha="left")

    crop_right = ax_mem.get_position().x1 + 0.007
    crop_bottom = min(0.356, legend_bottom, label_bottom) - 0.003
    bbox = Bbox.from_extents(
        0, crop_bottom * fig.get_figheight(),
        crop_right * fig.get_figwidth(), fig.get_figheight())
    fig.savefig(OUT_PNG, dpi=300, facecolor="white", bbox_inches=bbox)
    fig.savefig(OUT_PDF, facecolor="white", bbox_inches=bbox)
    plt.close(fig)
    Image.open(OUT_PNG).convert("RGB").save(OUT_PNG, dpi=(300, 300))
    print(f"Wrote {OUT_PNG} and {OUT_PDF}")


if __name__ == "__main__":
    main()
