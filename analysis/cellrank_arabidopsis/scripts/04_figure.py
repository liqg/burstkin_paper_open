#!/usr/bin/env python3
"""Step 04: supplementary figure for the Arabidopsis CellRank analysis.

Panels:
  a  QC status (correct / reverse / undirected), 15 kernels x 5 edges.
  b  MEM18 status (correct / reverse / undirected), 15 kernels x 18 edges.
  c  CellRank vs direct on MEM18 (same / lost / new / both undirected /
     opposite).
  d  Native minus common correct counts (MEM18 and QC) for 7 methods.

Outputs:
  figures/FigS_cellrank_arabidopsis.png
  figures/FigS_cellrank_arabidopsis.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

COL = dict(correct="#2c7fb8", reverse="#d95f0e", undirected="#bdbdbd",
           same="#2c7fb8", lost="#bdbdbd", new="#41b6c4",
           both_undirected="#e5e5e5", opposite="#d95f0e")

SHORT = {
    "BurstKin": "BurstKin",
    "scVelo_stochastic": "scVelo sto",
    "scVelo_deterministic": "scVelo det",
    "scVelo_dynamical": "scVelo dyn",
    "velocyto": "velocyto",
    "UniTVelo": "UniTVelo",
    "cell2fate": "cell2fate",
    "TopicVelo": "TopicVelo",
}


def kernel_labels(plan: pd.DataFrame) -> list[str]:
    out = []
    for r in plan.itertuples(index=False):
        arm = "C" if r.arm == "common" else "N"
        lab = f"{SHORT[r.method]} {arm}"
        if r.method == "cell2fate" and r.arm == "native":
            lab += "*"
        if r.method == "TopicVelo":
            lab += "†"
        out.append(lab)
    return out


def stacked_bars(ax, labels, parts, colors, xmax, title, pad=20):
    n = len(labels)
    y = np.arange(n)
    left = np.zeros(n)
    for key, vals in parts.items():
        vals = np.asarray(vals, dtype=float)
        ax.barh(y, vals, left=left, color=colors[key], height=0.72,
                edgecolor="white", linewidth=0.3)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_xlabel("edges", fontsize=6.5)
    ax.set_title(title, loc="left", fontsize=7.5, fontweight="bold", pad=pad)
    ax.tick_params(axis="x", labelsize=6)
    ax.grid(axis="x", color="#e0e0e0", lw=0.4)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def main():
    tee = C.Tee(C.LOG / "04_figure.log")
    tee("command: python3 scripts/04_figure.py")
    plan = pd.read_csv(C.TAB / "cellrank_plan.csv")
    summ = pd.read_csv(C.TAB / "cellrank_summary.csv")
    vd = pd.read_csv(C.TAB / "cellrank_vs_direct.csv")
    cn = pd.read_csv(C.TAB / "cellrank_common_vs_native.csv")
    key = ["method", "arm"]
    summ = summ.set_index(key)
    labels = kernel_labels(plan)
    order = [(r.method, r.arm) for r in plan.itertuples(index=False)]
    s = summ.loc[order]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.8),
                             gridspec_kw=dict(width_ratios=[1, 1],
                                              height_ratios=[1, 1],
                                              wspace=0.55, hspace=0.62))

    # a: QC
    ax = axes[0, 0]
    stacked_bars(
        ax, labels,
        dict(correct=s.qc_correct.values,
             reverse=s.qc_reverse.values,
             undirected=s.qc_undirected.values),
        COL, 5, "a  QC (5 edges)")
    ax.legend(handles=[Patch(color=COL["correct"], label="correct"),
                       Patch(color=COL["reverse"], label="reverse"),
                       Patch(color=COL["undirected"], label="undirected")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0),
              ncol=3, fontsize=5.8, frameon=False, handlelength=1.0,
              columnspacing=0.8, borderaxespad=0.0)

    # b: MEM18
    ax = axes[0, 1]
    stacked_bars(
        ax, labels,
        dict(correct=s.mem18_correct.values,
             reverse=s.mem18_reverse.values,
             undirected=s.mem18_undirected.values),
        COL, 18, "b  MEM (18 edges)")

    # c: CellRank vs direct on MEM18
    ax = axes[1, 0]
    v = vd[vd.edge_set == "MEM18"].set_index(key).loc[order]
    stacked_bars(
        ax, labels,
        dict(same=v.rel_same.values, opposite=v.rel_opposite.values,
             lost=v.rel_lost.values, new=v.rel_new.values,
             both_undirected=v.rel_both_undirected.values),
        COL, 18, "c  CellRank vs direct, MEM")
    ax.legend(handles=[
        Patch(color=COL["same"], label="same"),
        Patch(color=COL["lost"], label="lost (softened)"),
        Patch(color=COL["new"], label="new"),
        Patch(color=COL["both_undirected"], label="both undirected"),
        Patch(color=COL["opposite"], label="opposite")],
        loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3,
        fontsize=5.6, frameon=False, handlelength=1.0,
        columnspacing=0.8, borderaxespad=0.0)
    ax.set_title("c  CellRank vs direct, MEM", loc="left",
                 fontsize=7.5, fontweight="bold", pad=20)

    # d: native - common delta
    ax = axes[1, 1]
    methods = list(C.V_METHODS)
    m18d, qcd = [], []
    for m in methods:
        m18 = cn[(cn.method == m) & (cn.edge_set == "MEM18")].iloc[0]
        qc = cn[(cn.method == m) & (cn.edge_set == "QC")].iloc[0]
        m18d.append(m18.delta_native_minus_common)
        qcd.append(qc.delta_native_minus_common)
    x = np.arange(len(methods))
    w = 0.38
    b1 = ax.bar(x - w / 2, m18d, w, color=COL["correct"],
                label="MEM correct")
    b2 = ax.bar(x + w / 2, qcd, w, color="#f0a030", label="QC correct")
    ci = methods.index("cell2fate")
    for b in [b1[ci], b2[ci]]:
        b.set_hatch("///")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[m] for m in methods], rotation=35,
                       ha="right", fontsize=6.2)
    ax.set_ylabel("Δ correct (native − common)", fontsize=6.5)
    ax.set_title("d  native vs common", loc="left", fontsize=7.5,
                 fontweight="bold", pad=20)
    ax.tick_params(axis="y", labelsize=6)
    ax.grid(axis="y", color="#e0e0e0", lw=0.4)
    ax.set_axisbelow(True)
    for s_ in ["top", "right"]:
        ax.spines[s_].set_visible(False)
    ax.legend(fontsize=5.8, frameon=False, loc="lower left",
              bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=1.2,
              columnspacing=0.8, borderaxespad=0.0)

    fig.text(0.01, 0.005,
             "C, common exact-30 graph; N, native graph. "
             "*cell2fate native graph is a proxy (cell2fate defines no "
             "cell-cell graph). †TopicVelo native PrecomputedKernel "
             "(auxiliary; no common arm).",
             fontsize=5.4, ha="left", va="bottom")
    fig.savefig(C.FIG / "FigS_cellrank_arabidopsis.png", dpi=300,
                facecolor="white", transparent=False,
                bbox_inches="tight")
    from PIL import Image
    png = C.FIG / "FigS_cellrank_arabidopsis.png"
    im = Image.open(png)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[-1] if im.mode == "RGBA" else None)
        bg.save(png, dpi=(300, 300))
    fig.savefig(C.FIG / "FigS_cellrank_arabidopsis.pdf",
                facecolor="white", bbox_inches="tight")
    plt.close(fig)
    tee(f"wrote {C.FIG / 'FigS_cellrank_arabidopsis.png'} and .pdf")
    tee("DONE")
    tee.close()


if __name__ == "__main__":
    main()
