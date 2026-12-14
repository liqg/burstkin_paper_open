#!/usr/bin/env python3
"""Official Fig4: 29 putative known edges plus three exploratory candidates.

Panels
------
a  sub300 cell-type stream
b  sub300 developmental-stage stream
c  PAGA topology with pies, restricted to the 29 putative known edges
d  per-edge direction readout for the 29 putative known edges
e  eight-method comparison on the same 29 edges
f  three exploratory off-PAGA candidate edges

T1/T2 labels are intentionally absent from the figure.  The 29 edges are
one known set; tier provenance is kept only in the supplementary table.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig4_common as C  # noqa: E402

CALLS = C.CALLS
CI_TABLE = C.CI_TABLE
OUT_PNG = C.FIG4 / "figures/Fig4.png"
(C.FIG4 / "figures").mkdir(parents=True, exist_ok=True)
OUT_PDF = C.FIG4 / "figures/Fig4.pdf"

STATUS_COLOR = {
    "correct": "#2f855a",
    "reverse": "#c53030",
    "undirected": "#a0aec0",
}
GROUP_ORDER = ["Early", "Mesoderm", "Endoderm", "Neural", "Blood",
               "Extraembryonic"]
KNOWN_GROUP = {
    3: "Neural", 5: "Mesoderm", 7: "Endoderm", 9: "Blood", 10: "Blood",
    11: "Blood", 13: "Endoderm", 14: "Neural", 16: "Neural",
    17: "Mesoderm", 19: "Mesoderm", 20: "Early", 21: "Blood",
    22: "Blood", 23: "Blood", 24: "Early", 25: "Extraembryonic",
    26: "Neural", 28: "Early", 30: "Mesoderm", 34: "Extraembryonic",
    35: "Neural", 37: "Blood", 38: "Mesoderm", 40: "Early",
    42: "Early", 45: "Mesoderm", 50: "Early", 51: "Mesoderm",
}


def add_truth_ratio(df):
    df = df.copy()
    df["E_oriented"] = np.where(df["truth_src"] == df["a"],
                                df["E_ab"], df["E_ba"])
    df["E_opposite"] = np.where(df["truth_src"] == df["a"],
                                df["E_ba"], df["E_ab"])
    df["log2_ratio"] = np.log2(df["E_oriented"] / df["E_opposite"])
    return df


def panel_known_paga(fig, spec, calls):
    ax = fig.add_subplot(spec)
    cats, pos, area, sd, stages = C.load_nodes()
    sk = C.build_known_sk()
    old_scale = C.NODE_SCALE
    C.NODE_SCALE = 0.44
    C.draw_known_graph(ax, cats, pos, sk, area, sd, stages,
                 {s: plt.get_cmap("turbo")(i / (len(stages) - 1))
                  for i, s in enumerate(stages)},
                 label_fontsize=3.8)
    C.NODE_SCALE = old_scale
    ax.set_title("Putative known lineage edges (29)", fontsize=9.5, pad=5)
    n_correct = int((sk["eval_status"] == "correct").sum())
    n_reverse = int((sk["eval_status"] == "reverse").sum())
    n_undir = int((sk["eval_status"] == "undirected").sum())
    handles = [
        Line2D([0], [0], color=C.BLACK, lw=1.6,
               label=f"correct {n_correct}"),
        Line2D([0], [0], color=C.RED, lw=1.6,
               label=f"reverse {n_reverse}"),
        Line2D([0], [0], color=C.GREY, lw=1.0,
               label=f"undirected {n_undir}"),
    ]
    ax.legend(handles=handles, loc="lower center",
              bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=5.4,
              frameon=False, handlelength=1.2, handletextpad=0.3,
              columnspacing=0.7)
    ax.text(0.01, 0.01, "pie = full-atlas stage composition",
            transform=ax.transAxes, fontsize=5.0, color="#4a5568",
            va="bottom")
    return ax


def panel_known_edges(fig, spec, calls):
    ax = fig.add_subplot(spec)
    b = calls[(calls["method"] == "BurstKin_2935") &
              (calls["role"].isin(["primary", "secondary"]))].copy()
    b = add_truth_ratio(b)
    ci = pd.read_csv(CI_TABLE)[["edge_id", "log2_ci_lo", "log2_ci_hi"]]
    b = b.merge(ci, on="edge_id", how="left", validate="one_to_one")
    b["group"] = b["edge_id"].map(KNOWN_GROUP)
    gord = {g: i for i, g in enumerate(GROUP_ORDER)}
    b["gord"] = b["group"].map(gord)
    b = b.sort_values(["gord", "edge_id"]).reset_index(drop=True)

    y = np.arange(len(b))[::-1]
    for yi, r in zip(y, b.itertuples(index=False)):
        c = STATUS_COLOR.get(r.eval_status, "#718096")
        if np.isfinite(r.log2_ci_lo) and np.isfinite(r.log2_ci_hi):
            ax.plot([r.log2_ci_lo, r.log2_ci_hi], [yi, yi], color=c,
                    lw=1.0, alpha=0.45, zorder=1,
                    solid_capstyle="butt")
            for x in (r.log2_ci_lo, r.log2_ci_hi):
                ax.plot([x, x], [yi - 0.14, yi + 0.14], color=c, lw=0.8,
                        alpha=0.6, zorder=1)
        ax.plot([0, r.log2_ratio], [yi, yi], color=c, lw=2.0, alpha=0.85,
                zorder=2)
        ax.scatter(r.log2_ratio, yi, s=30, color=c, zorder=3,
                   edgecolors="white", linewidths=0.5)
    ax.axvline(0, color="#4a5568", lw=0.8, zorder=1)
    for v in (np.log2(1.3), -np.log2(1.3)):
        ax.axvline(v, color="#cbd5e0", lw=0.7, ls="--", zorder=0)
    labels = [f"{C.SHORT.get(r.truth_src, r.truth_src)}→"
              f"{C.SHORT.get(r.truth_dst, r.truth_dst)}"
              for r in b.itertuples(index=False)]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=4.9)
    ax.set_xlabel("log2(E$_{oriented}$ / E$_{opposite}$)", fontsize=7)
    ax.set_title("Putative known lineage edges (22 / 2 / 5)",
                 fontsize=9.5, pad=5)
    lo = np.nanmin([b["log2_ratio"].min(), b["log2_ci_lo"].min()])
    hi = np.nanmax([b["log2_ratio"].max(), b["log2_ci_hi"].max()])
    xmin = min(-2.2, np.floor(lo) - 0.3)
    xmax = max(2.2, np.ceil(hi) + 0.3)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.8, len(b) - 0.2)
    handles = [Line2D([0], [0], marker="o", color="none",
                      markerfacecolor=STATUS_COLOR[k], markersize=5,
                      label=k) for k in ("correct", "reverse", "undirected")]
    ax.legend(handles=handles, loc="lower right", fontsize=5.5,
              frameon=False, ncol=3, handletextpad=0.2, columnspacing=0.8)
    return ax


def panel_methods_known(fig, spec, D):
    ax = fig.add_subplot(spec)
    m = D["methods"].set_index("method").loc[C.METHOD_ORDER]
    n_method = len(C.METHOD_ORDER)
    yticks, ylabels = [], []
    for i, method in enumerate(C.METHOD_ORDER):
        r = m.loc[method]
        y = n_method - 1 - i
        correct = int(r["known_correct"])
        reverse = int(r["known_reverse"])
        undir = int(r["known_undirected"])
        ax.barh(y, correct, color=STATUS_COLOR["correct"], height=0.72,
                zorder=2)
        ax.barh(y, reverse, left=correct, color=STATUS_COLOR["reverse"],
                height=0.72, zorder=2)
        ax.barh(y, undir, left=correct + reverse,
                color=STATUS_COLOR["undirected"], height=0.72, zorder=2)
        ax.text(29 + 0.6, y, f"{correct}/{reverse}/{undir}",
                va="center", fontsize=5.0, color="#2d3748")
        precision = correct / max(correct + reverse, 1)
        ax.text(34.2, y, f"{precision:.2f}", va="center", fontsize=5.0,
                color="#4a5568")
        yticks.append(y)
        ylabels.append(C.METHOD_DISPLAY.get(method, method))
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=6.2)
    ax.set_xlim(0, 38)
    ax.set_ylim(-0.7, n_method - 0.3)
    ax.set_xlabel("edge calls", fontsize=7)
    ax.axvline(29, color="#718096", ls=":", lw=0.8)
    ax.text(29.3, n_method - 0.45, "29", fontsize=5.0, color="#718096")
    ax.text(34.2, n_method - 0.45, "precision", fontsize=5.0,
            color="#4a5568", va="bottom")
    ax.add_patch(Rectangle((-0.5, n_method - 1 - 0.5), 38.0, 1.0,
                           fill=False, edgecolor="#C44E52", linewidth=1.3,
                           zorder=4))
    handles = [Line2D([0], [0], color=STATUS_COLOR[k], lw=6, label=k)
               for k in ("correct", "reverse", "undirected")]
    ax.legend(handles=handles, loc="upper center",
              bbox_to_anchor=(0.5, -0.105), fontsize=5.5, frameon=False,
              ncol=3)
    ax.set_title("Direction calls across methods", fontsize=9.5, pad=5)
    return ax


def panel_candidates(fig, spec, D):
    ax = fig.add_subplot(spec)
    order = [("Nascent mesoderm", "Intermediate mesoderm"),
             ("Primitive Streak", "Def. endoderm"),
             ("Caudal epiblast", "Intermediate mesoderm")]
    display = ["NM→IM", "PS→DE", "CE→IM*"]
    colors = ["#dd6b20", "#6b46c1", "#dd6b20"]
    for y, ((a, b), lab, col) in enumerate(zip(order, display, colors)):
        r = D["cand"][(D["cand"].source == a)
                      & (D["cand"].target == b)].iloc[0]
        ratio = float(r.E_ratio_2935)
        x = float(np.log2(ratio))
        indirect = "indirect" in str(r.placement)
        ax.hlines(y, 0.0, x, color=col, lw=2.2,
                  alpha=0.55 if indirect else 0.85,
                  linestyles="--" if indirect else "-")
        boot = D.get("robust", {}).get("bootstrap", {}).get(
            f"{a}->{b}", {})
        if boot.get("lo") is not None:
            ax.hlines(y, float(np.log2(boot["lo"])),
                      float(np.log2(boot["hi"])), color=col,
                      lw=3.0, alpha=0.25, zorder=3)
        ax.plot(x, y, marker="o", ms=6.2,
                markerfacecolor="white" if indirect else col,
                markeredgecolor=col, markeredgewidth=1.4, zorder=4)
        ax.text(x + 0.06, y, f"{ratio:.2f}", va="center", fontsize=6.4,
                color=col)
        und = int(r.external_undir_2935)
        ev = {
            ("Nascent mesoderm", "Intermediate mesoderm"): "Taguchi 2014",
            ("Primitive Streak", "Def. endoderm"): "Probst 2021",
            ("Caudal epiblast", "Intermediate mesoderm"): "Hayashi 2021",
        }[(a, b)]
        ax.text(4.45, y, f"{und}/7 undirected\n{ev}", va="center",
                ha="right", fontsize=4.8, color="#4A5568")
    ax.axvline(float(np.log2(1.3)), color="#888888", lw=0.7, ls=":")
    ax.set_xlim(-0.1, 4.6)
    ax.set_ylim(-0.6, 2.6)
    ax.set_yticks(range(3))
    ax.set_yticklabels(display, fontsize=6.8)
    ax.set_xlabel("log2(E$_{oriented}$ / E$_{opposite}$)", fontsize=7)
    ax.tick_params(axis="x", labelsize=6)
    ax.grid(axis="x", color="#E2E8F0", lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Exploratory candidate edges (3)", fontsize=9.5, pad=6)
    ax.text(0.02, 0.03, "bars: bootstrap 95% CI",
            transform=ax.transAxes, fontsize=4.9, color="#718096")
    return ax


def main():
    C.FIG4.joinpath("figures").mkdir(parents=True, exist_ok=True)
    D = C.load_data()
    calls = pd.read_csv(CALLS)
    fig = plt.figure(figsize=(16.0, 10.8))
    row1 = fig.add_gridspec(
        1, 4, left=0.025, right=0.99, top=0.94, bottom=0.60,
        width_ratios=[0.76, 0.76, 0.14, 1.40], wspace=0.02)
    row2 = fig.add_gridspec(
        1, 3, left=0.050, right=0.99, top=0.50, bottom=0.10,
        width_ratios=[1.45, 1.12, 0.82], wspace=0.30)
    ax_a = C.panel_celltype_stream(fig, row1[0, 0], D)
    ax_b = C.panel_stage_stream(fig, row1[0, 1], D)
    ax_b.set_title("Developmental stage", fontsize=9.5, pad=5)
    ax_a.set_anchor("C")
    ax_b.set_anchor("C")
    ax_c = panel_known_paga(fig, row1[0, 3], calls)
    ax_d = panel_known_edges(fig, row2[0, 0], calls)
    ax_e = panel_methods_known(fig, row2[0, 1], D)
    ax_f = panel_candidates(fig, row2[0, 2], D)

    C.unify_fonts(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    gap = 0.010
    a_x = 0.018

    # Bottom-left letter must align with a.  Shift d right until the left
    # edge of its y tick labels sits one gap right of a's x.
    p = ax_d.get_position()
    tick_offset = p.x0 - C.yaxis_left(fig, ax_d, renderer)
    dx = (a_x + gap + tick_offset) - p.x0
    if abs(dx) > 1e-6:
        ax_d.set_position([p.x0 + dx, p.y0, p.width, p.height])
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

    fig.text(a_x, 0.972, "a", fontsize=18, fontweight="bold",
             va="top", ha="left")
    for ax, letter in ((ax_b, "b"), (ax_c, "c")):
        x = C.yaxis_left(fig, ax, renderer) - gap
        fig.text(x, 0.972, letter, fontsize=18, fontweight="bold",
                 va="top", ha="left")
    for ax, letter in ((ax_d, "d"), (ax_e, "e"), (ax_f, "f")):
        x = C.yaxis_left(fig, ax, renderer) - gap
        p = ax.get_position()
        fig.text(x, p.y1 + 0.008, letter, fontsize=18,
                 fontweight="bold", va="bottom", ha="left")

    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    fig.savefig(OUT_PDF, facecolor="white")
    plt.close(fig)
    Image.open(OUT_PNG).convert("RGB").save(OUT_PNG, dpi=(300, 300))
    print("Wrote", OUT_PNG, "and", OUT_PDF)


if __name__ == "__main__":
    main()
