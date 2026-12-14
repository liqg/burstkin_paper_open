#!/usr/bin/env python3
"""Supplementary ROC / threshold sensitivity for Fig5 panel g.

For each method and the 18 MEM edges shown in panel c:
- direction score s = log2((E_ab + eps) / (E_ba + eps))
- ROC positives = expected forward edge score s
  ROC negatives = the same edge with reversed direction, score -s
- threshold sweep: correct if s >= log2(threshold)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

from fig5_status_rule import status_e

HERE = Path(__file__).resolve().parent
FIG5 = HERE.parent
TAB = FIG5 / "results/tables"
FIG = FIG5 / "figures"
OUT_PNG = FIG / "SuppFig5_ROC_threshold.png"
OUT_PDF = FIG / "SuppFig5_ROC_threshold.pdf"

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
COLORS = {
    "BurstKin": "#1A202C",
    "scVelo_stochastic": "#2B6CB0",
    "scVelo_dynamical": "#63B3ED",
    "velocyto": "#DD6B20",
    "UniTVelo": "#38A169",
    "scVelo_deterministic": "#90CDF4",
    "TopicVelo": "#805AD5",
    "cell2fate": "#D53F8C",
}
EPS = 1e-6


def main():
    e = pd.read_csv(TAB / "fig5_mem18_edges.csv")
    rows = []
    curves = {}
    for m in METHODS:
        d = e[e.method == m]
        if len(d) != 18:
            raise ValueError(f"{m}: {len(d)} edges, expected 18")
        s = np.log2((d.E_ab.values + EPS) / (d.E_ba.values + EPS))
        y = np.r_[np.ones(len(s)), np.zeros(len(s))]
        score = np.r_[s, -s]
        fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
        auc = roc_auc_score(y, score)
        curves[m] = (fpr, tpr)
        rows.append(dict(
            method=m, n_edges=len(d), auc=auc,
            correct=int((d.status == "correct").sum()),
            reverse=int((d.status == "reverse").sum()),
            undirected=int((d.status == "undirected").sum()),
            correct_at_1p3=int(sum(
                status_e(a, b, rule=1.3)[0] == "correct"
                for a, b in zip(d.E_ab, d.E_ba))),
            correct_at_1p0=int(sum(
                status_e(a, b, rule=1.0)[0] == "correct"
                for a, b in zip(d.E_ab, d.E_ba))),
        ))
    pd.DataFrame(rows).to_csv(TAB / "fig5_roc_auc.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4))
    ax = axes[0]
    for m in METHODS:
        fpr, tpr = curves[m]
        auc = next(r["auc"] for r in rows if r["method"] == m)
        ax.plot(fpr, tpr, color=COLORS[m], lw=1.8 if m == "BurstKin"
                else 1.2, label=f"{DISPLAY[m]} ({auc:.2f})")
    ax.plot([0, 1], [0, 1], color="#A0AEC0", lw=0.8, ls="--")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("false positive rate", fontsize=8)
    ax.set_ylabel("true positive rate", fontsize=8)
    ax.set_title("ROC of direction scores (18-edge MEM)", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.2, frameon=False, loc="lower right")

    ax = axes[1]
    ths = np.linspace(1.0, 3.0, 81)
    for m in METHODS:
        d = e[e.method == m]
        s = np.log2((d.E_ab.values + EPS) / (d.E_ba.values + EPS))
        y = np.array([sum(status_e(a, b, rule=t)[0] == "correct"
                          for a, b in zip(d.E_ab, d.E_ba))
                      for t in ths])
        ax.plot(ths, y, color=COLORS[m], lw=1.8 if m == "BurstKin"
                else 1.2, label=DISPLAY[m])
    ax.axvline(1.3, color="#4A5568", lw=0.7, ls="--")
    ax.text(1.32, 17.2, "current 1.3", fontsize=6.5, color="#4A5568")
    ax.set_xlim(1.0, 3.0)
    ax.set_ylim(0, 18)
    ax.set_xlabel("E-ratio threshold", fontsize=8)
    ax.set_ylabel("correct MEM edges (of 18)", fontsize=8)
    ax.set_title("Correct edges vs threshold", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", color="#E2E8F0", lw=0.5)
    ax.legend(fontsize=6.0, frameon=False, ncol=2, loc="upper right")

    for a in axes:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    fig.savefig(OUT_PDF, facecolor="white")
    plt.close(fig)
    Image.open(OUT_PNG).convert("RGB").save(OUT_PNG, dpi=(300, 300))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("wrote", OUT_PNG, TAB / "fig5_roc_auc.csv")


if __name__ == "__main__":
    main()
