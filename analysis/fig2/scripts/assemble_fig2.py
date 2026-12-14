#!/usr/bin/env python3
"""Assemble Figure 2 (representation panels a-e + denoising panels f-h).

This script only re-plots existing tables.  No UB2D / scVelo / ML / denoising
analysis is re-run and nothing in the source analysis directories is written.

Panels
  a  fit + amortised network schematic (left, spanning rows 1-2)
  b  r / b / resampled UMAPs coloured by the canonical Fig. 3 ``cluster8``
     (the three embeddings are method-specific PCA/UMAP spaces; the
     canonical Fig. 3 expression UMAP is used by Fig. 1, not redrawn here)
  c  kNN@30 retention against the gene-scrambling baseline
  d  fitted vs observed mean / variance (two scatter panels)
  e  resampled vs observed mean / variance (two scatter panels)
  f  real vs strict-null background |r|, four dataset panels
  g  net recovery (real - strict null) across methods
  h  held-out variance-calibration error for NB2D / BP3R / Poisson / Gaussian;
     the representative gene pairs are kept for the SI export, not Fig. 2

Canonical labels (2026-11-17): Fig. 3 exact30 graph -> Leiden 0.55 ->
majority map -> renumber by size.  See
``results/tables/fig2_representation_provenance.json``.

Outputs (300 dpi, opaque white, RGB PNG + PDF)
  figures/Fig2_merged.png
  figures/Fig2_merged.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import (Circle, FancyArrowPatch, FancyBboxPatch,
                                Rectangle)
from PIL import Image
from scipy import stats

# ---------------------------------------------------------------------------
# Paths (source tables are read-only)
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUT = HERE.parent
T2 = OUT / "results" / "tables"                 # representation tables (panels a-e)
T3 = OUT / "denoising" / "results" / "tables"   # denoising tables (panels f-h)
MODEL_TABLE = (OUT.parent / "model_family" / "tables"
               / "metrics_summary_wide.csv")
FIGDIR = OUT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Shared constants (values copied from the two source analyses)
# ---------------------------------------------------------------------------
CLUSTERS = [f"C{i}" for i in range(8)]
PAL8 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
CLUSTER_COLORS = dict(zip(CLUSTERS, PAL8))
QCOL = {"r": "#1f77b4", "b": "#9467bd", "resampled": "#2ca02c"}

METHOD_COLORS = {
    "BurstKin": "#d62728",
    "raw": "#7f7f7f",
    "MAGIC": "#ff7f0e",
    "DCA": "#2ca02c",
    "ALRA": "#1f77b4",
    "SAVER": "#9467bd",
}
METHOD_DISPLAY = {
    "raw": "Raw", "BurstKin": "BurstKin", "MAGIC": "MAGIC",
    "DCA": "DCA", "ALRA": "ALRA", "SAVER": "SAVER",
}
ORDER_B = ["BurstKin", "SAVER", "ALRA", "DCA", "raw", "MAGIC"]
GP_METHODS = ["raw", "BurstKin", "MAGIC", "SAVER"]
GENE_PAIRS = [
    {"gene1": "Cisd2", "gene2": "Gsr",
     "label": "real co-expression"},
    {"gene1": "Rer1", "gene2": "Trappc4",
     "label": "no real co-expression"},
]
DATASETS = ["nasc_seq2", "e14", "pbmc", "pancreas"]
DSLAB = {
    "nasc_seq2": "NASC-seq2", "e14": "E14 mESC", "pbmc": "PBMC",
    "pancreas": "Pancreas",
}
A_LIMIT = 0.48

BOX_BLUE = "#E8F1FA"
BOX_GREEN = "#E6F4EA"
BOX_GREY = "#F2F2F2"
SPINE_GREY = "#888888"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def load():
    percell = pd.read_csv(T2 / "fig2_percell_umaps.csv")
    knn = pd.read_csv(T2 / "fig2_knn_retention.csv")
    moments = pd.read_csv(T2 / "fig2_gene_moments.csv")
    sizes = pd.read_csv(T2 / "cluster_sizes.csv")
    purity = pd.read_csv(T2 / "fig2_umap_purity.csv")
    summary = pd.read_csv(T3 / "fig3_summary.csv")
    pairs_path = T3 / "gene_pairs.csv"
    pairs = pd.read_csv(pairs_path) if pairs_path.exists() else pd.DataFrame()
    return percell, knn, moments, sizes, purity, summary, pairs


def panel_letter(ax, letter, dx=-12.0, dy=8.0, fontsize=14, ha="left"):
    """Place a bold panel letter at a fixed margin outside the top-left
    corner of *ax*.

    The offset is in points (not axes fractions), so the margin stays the
    same size no matter how narrow the axes is.  In particular the letter
    can never drift into the neighbouring panel or off the figure edge.
    The vertical offset clears the topmost y tick label.
    """
    art = ax.annotate(
        letter, xy=(0.0, 1.0), xycoords="axes fraction",
        xytext=(dx, dy), textcoords="offset points",
        fontsize=fontsize, fontweight="bold", ha=ha, va="bottom",
        annotation_clip=False,
    )
    art._burstkin_panel_letter = True
    return art


def fig_panel_letter(ax, letter, x, y, fontsize=14):
    """Place a panel letter at a fixed figure coordinate.

    Used for a / d / f so the left edge of every row is vertically aligned
    regardless of the axes widths or y-axis labels.
    """
    art = ax.annotate(
        letter, xy=(x, y), xycoords="figure fraction",
        xytext=(0, 0), textcoords="offset points",
        fontsize=fontsize, fontweight="bold", ha="left", va="top",
        annotation_clip=False,
    )
    art._burstkin_panel_letter = True
    return art


def style_axes(ax, grid=False, color=SPINE_GREY, lw=0.55):
    if grid:
        ax.grid(True, color="#ededed", lw=0.45)
        ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_linewidth(lw)
        sp.set_color(color)


def export_rgb(src, dst, dpi=300):
    """Convert a matplotlib PNG to an opaque RGB PNG."""
    im = Image.open(src)
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    im.save(dst, format="PNG", dpi=(dpi, dpi))
    return im.size


# ---------------------------------------------------------------------------
# Programmatic layout QA
# ---------------------------------------------------------------------------
QA_BEGIN = "<!-- QA-LAYOUT:BEGIN -->"
QA_END = "<!-- QA-LAYOUT:END -->"
TOL = 0.5  # px slack for antialiased bounding boxes


def _area(b1, b2):
    dx = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
    dy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
    return max(0.0, dx) * max(0.0, dy)


def _inside(bb, outer, tol=TOL):
    return (bb.x0 >= outer.x0 - tol and bb.x1 <= outer.x1 + tol
            and bb.y0 >= outer.y0 - tol and bb.y1 <= outer.y1 + tol)


def _label(ax, text):
    name = text.get_text().replace("\n", " ")
    if len(name) > 48:
        name = name[:45] + "..."
    title = ax.get_title().replace("\n", " ")
    if len(title) > 28:
        title = title[:25] + "..."
    return (f"{name!r} in axes[{ax.get_position().x0:.3f}, "
            f"{ax.get_position().y0:.3f}] title={title!r}")


def _text_bbox(text, renderer):
    """Text-only bounding box.

    Annotation.get_window_extent() unions the arrow patch, which makes two
    nearby annotations look as if their boxes overlap.  The QA cares about
    the glyphs, so call the base Text implementation.
    """
    return Text.get_window_extent(text, renderer)


def layout_qa(fig, ax_c=None, ax_a=None):
    """Check text placement after the figure is fully drawn.

    Returns (summary dict, list of problem strings).
    Rules:
      * every non-letter ax.text must stay inside its own axes bbox;
      * no two visible text objects may intersect;
      * axis labels / titles may live outside their axes, but must not enter
        a different axes;
      * panel letters must stay inside the figure and outside every axes;
      * panel letters must not touch any other text;
      * if *ax_c* and *ax_a* are given, c's y axis label is additionally
        required to stay outside a's axes bbox and to clear every text,
        patch and collection drawn in a.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.bbox
    axes_bbs = {ax: ax.get_window_extent(renderer) for ax in fig.axes}

    letters, in_axes_text, margin_text, extra = [], [], [], []
    for ax in fig.axes:
        for t in ax.texts:
            if not t.get_text().strip() or not t.get_visible():
                continue
            rec = (ax, t, _text_bbox(t, renderer))
            if getattr(t, "_burstkin_panel_letter", False):
                letters.append(rec)
            elif getattr(t, "_burstkin_margin_text", False):
                margin_text.append(rec)
            else:
                in_axes_text.append(rec)
        # Titles, axis labels and tick labels legitimately live outside
        # their axes bbox; they are checked for collisions only.
        for t in (ax.title, ax.xaxis.label, ax.yaxis.label):
            if t.get_text().strip() and t.get_visible():
                extra.append((ax, t, _text_bbox(t, renderer)))
        # Only ticks that are actually inside the current view: locators can
        # keep a Text for an off-range tick (and axis-off panels keep their
        # default tick labels). Those are never drawn, so don't flag them.
        if ax.axison:
            x0, x1 = sorted(ax.get_xlim())
            y0, y1 = sorted(ax.get_ylim())
            for loc, t in zip(ax.get_xticks(), ax.get_xticklabels()):
                if (x0 - 1e-9 <= loc <= x1 + 1e-9 and t.get_text().strip()
                        and t.get_visible()):
                    extra.append((ax, t, _text_bbox(t, renderer)))
            for loc, t in zip(ax.get_yticks(), ax.get_yticklabels()):
                if (y0 - 1e-9 <= loc <= y1 + 1e-9 and t.get_text().strip()
                        and t.get_visible()):
                    extra.append((ax, t, _text_bbox(t, renderer)))

    all_text = in_axes_text + margin_text + extra
    problems = []

    # 1. data text outside its own axes (panel letters / row headers are
    #    deliberately in the margin and handled below)
    n_out_axes = 0
    for ax, t, bb in in_axes_text:
        if not _inside(bb, axes_bbs[ax]):
            n_out_axes += 1
            problems.append(
                f"OUTSIDE-AXES: {_label(ax, t)} "
                f"bbox=({bb.x0:.0f},{bb.y0:.0f},{bb.x1:.0f},{bb.y1:.0f}) "
                f"axes=({axes_bbs[ax].x0:.0f},{axes_bbs[ax].y0:.0f},"
                f"{axes_bbs[ax].x1:.0f},{axes_bbs[ax].y1:.0f})")

    # 2. any text outside the figure canvas
    n_out_fig = 0
    for ax, t, bb in all_text + letters:
        if not _inside(bb, fig_bb, tol=0.0):
            n_out_fig += 1
            problems.append(
                f"OUTSIDE-FIGURE: {_label(ax, t)} "
                f"bbox=({bb.x0:.0f},{bb.y0:.0f},{bb.x1:.0f},{bb.y1:.0f})")

    # 3. pairwise text overlap (all visible text except panel letters)
    n_overlap = 0
    for i in range(len(all_text)):
        ax_i, t_i, bb_i = all_text[i]
        for j in range(i + 1, len(all_text)):
            ax_j, t_j, bb_j = all_text[j]
            ov = _area(bb_i, bb_j)
            if ov > 1.0:
                n_overlap += 1
                problems.append(
                    f"TEXT-OVERLAP: {_label(ax_i, t_i)} vs "
                    f"{_label(ax_j, t_j)} area={ov:.0f} px^2 "
                    f"[({bb_i.x0:.0f},{bb_i.y0:.0f},{bb_i.x1:.0f},"
                    f"{bb_i.y1:.0f}) / ({bb_j.x0:.0f},{bb_j.y0:.0f},"
                    f"{bb_j.x1:.0f},{bb_j.y1:.0f})]")

    # 4. panel letters: inside figure, outside every axes
    n_letter_out_fig = 0
    n_letter_in_axes = 0
    for ax, t, bb in letters:
        if not _inside(bb, fig_bb, tol=0.0):
            n_letter_out_fig += 1
            problems.append(
                f"LETTER-OUTSIDE-FIGURE: {t.get_text()!r} "
                f"bbox=({bb.x0:.0f},{bb.y0:.0f},{bb.x1:.0f},{bb.y1:.0f}) "
                f"figure=({fig_bb.x0:.0f},{fig_bb.y0:.0f},"
                f"{fig_bb.x1:.0f},{fig_bb.y1:.0f})")
        for other_ax, ob in axes_bbs.items():
            if _area(bb, ob) > 1.0:
                n_letter_in_axes += 1
                problems.append(
                    f"LETTER-IN-AXES: {t.get_text()!r} overlaps "
                    f"axes[{other_ax.get_position().x0:.3f}, "
                    f"{other_ax.get_position().y0:.3f}] "
                    f"title={other_ax.get_title()!r}")

    # 5. panel letter vs any other text
    n_letter_text = 0
    for _, lt, lb in letters:
        for ax, t, bb in all_text:
            if _area(lb, bb) > 1.0:
                n_letter_text += 1
                problems.append(
                    f"LETTER-TEXT-OVERLAP: {lt.get_text()!r} vs "
                    f"{_label(ax, t)} "
                    f"[({lb.x0:.0f},{lb.y0:.0f},{lb.x1:.0f},{lb.y1:.0f}) "
                    f"/ ({bb.x0:.0f},{bb.y0:.0f},{bb.x1:.0f},"
                    f"{bb.y1:.0f})]")

    # 6. panel letter pairwise
    n_letter_pair = 0
    for i in range(len(letters)):
        for j in range(i + 1, len(letters)):
            if _area(letters[i][2], letters[j][2]) > 1.0:
                n_letter_pair += 1
                problems.append(
                    f"LETTER-PAIR-OVERLAP: {letters[i][1].get_text()!r} vs "
                    f"{letters[j][1].get_text()!r}")

    # 7. axis labels / titles entering a different axes
    n_label_in_axes = 0
    for ax, t, bb in extra:
        for other_ax, ob in axes_bbs.items():
            if other_ax is ax:
                continue
            if _area(bb, ob) > 1.0:
                n_label_in_axes += 1
                problems.append(
                    f"LABEL-IN-OTHER-AXES: {_label(ax, t)} enters "
                    f"axes[{other_ax.get_position().x0:.3f}, "
                    f"{other_ax.get_position().y0:.3f}] "
                    f"title={other_ax.get_title()!r}")

    # 8. explicit c-ylabel vs a check
    n_c_a = 0
    if ax_c is not None and ax_a is not None:
        ylab = ax_c.yaxis.label
        if ylab.get_text().strip() and ylab.get_visible():
            yb = _text_bbox(ylab, renderer)
            ab = axes_bbs[ax_a]
            if _area(yb, ab) > 1.0:
                n_c_a += 1
                problems.append(
                    "C-YLABEL-IN-A: c ylabel overlaps a axes "
                    f"({yb.x0:.0f},{yb.y0:.0f},{yb.x1:.0f},{yb.y1:.0f}) vs "
                    f"({ab.x0:.0f},{ab.y0:.0f},{ab.x1:.0f},{ab.y1:.0f})")
            for t in ax_a.texts:
                if not t.get_text().strip() or not t.get_visible():
                    continue
                tb = _text_bbox(t, renderer)
                if _area(yb, tb) > 1.0:
                    n_c_a += 1
                    problems.append(
                        f"C-YLABEL-VS-A-TEXT: {t.get_text()!r}")
            for artist in list(ax_a.patches) + list(ax_a.collections):
                try:
                    pb = artist.get_window_extent(renderer)
                except Exception:
                    continue
                if _area(yb, pb) > 1.0:
                    n_c_a += 1
                    problems.append(
                        "C-YLABEL-VS-A-ARTIST: "
                        f"{type(artist).__name__}")

    summary = {
        "n_axes": len(fig.axes),
        "n_letters": len(letters),
        "n_texts_checked": len(all_text),
        "outside_axes": n_out_axes,
        "outside_figure": n_out_fig,
        "text_overlap": n_overlap,
        "letter_outside_figure": n_letter_out_fig,
        "letter_in_axes": n_letter_in_axes,
        "letter_text_overlap": n_letter_text,
        "letter_pair_overlap": n_letter_pair,
        "label_in_other_axes": n_label_in_axes,
        "c_ylabel_vs_a": n_c_a,
    }
    return summary, problems


def write_qa_md(summary, problems, png_size, figsize):
    """Replace the QA-LAYOUT block in QA.md with the latest check."""
    lines = [
        QA_BEGIN,
        "## Layout self-check (generated by the script)",
        "",
        f"- Canvas `figsize={figsize}`; PNG output "
        f"`{png_size[0]} x {png_size[1]} px` @ 300 dpi "
        f"({png_size[0] / 300:.2f} x {png_size[1] / 300:.2f} in, "
        "`bbox_inches=\"tight\"`)",
        f"- Checked: {summary['n_axes']} axes, "
        f"{summary['n_texts_checked']} text objects (titles, axis labels, "
        f"ticks) and {summary['n_letters']} panel letters",
        "",
        "| Check | Out-of-bounds/overlap count |",
        "| --- | --- |",
        f"| Data text outside its axes | {summary['outside_axes']} |",
        f"| Any text outside the figure | {summary['outside_figure']} |",
        f"| Pairwise text overlap | {summary['text_overlap']} |",
        f"| Panel letter outside the figure | {summary['letter_outside_figure']} |",
        f"| Panel letter inside an axes | {summary['letter_in_axes']} |",
        f"| Panel letter overlapping other text | {summary['letter_text_overlap']} |",
        f"| Pairwise panel-letter overlap | {summary['letter_pair_overlap']} |",
        f"| Axis label/title entering other axes | {summary['label_in_other_axes']} |",
        f"| Panel c y-label intersecting panel a | {summary['c_ylabel_vs_a']} |",
        "",
    ]
    if problems:
        lines += ["Detected issues:", ""]
        lines += [f"- `{p}`" for p in problems]
    else:
        lines.append("All checks are zero: no obvious out-of-bounds or overlap.")
    lines += ["", QA_END]

    qa_path = OUT / "QA.md"
    text = qa_path.read_text() if qa_path.exists() else "# QA\n"
    block = "\n".join(lines)
    if QA_BEGIN in text and QA_END in text:
        pre = text.split(QA_BEGIN)[0].rstrip()
        post = text.split(QA_END, 1)[1].lstrip()
        text = pre + "\n\n" + block + "\n\n" + post
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    qa_path.write_text(text)
    return qa_path


# ---------------------------------------------------------------------------
# a: vertical fit / amortised-network schematic
# ---------------------------------------------------------------------------
def box(ax, x, y, w, h, fc):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.4,rounding_size=2.0",
        fc=fc, ec="#777777", lw=0.7, zorder=1))


def down_arrow(ax, y0, y1, x=50.0):
    ax.add_patch(FancyArrowPatch(
        (x, y0), (x, y1), arrowstyle="-|>", mutation_scale=9,
        lw=1.0, color="#555555", shrinkA=0, shrinkB=0, zorder=2))


def badge(ax, x, y, n, color="#1f4e79"):
    ax.add_patch(Circle((x, y), 3.1, fc="white", ec=color, lw=0.9,
                        zorder=4))
    ax.text(x, y - 0.1, str(n), ha="center", va="center", fontsize=7.6,
            fontweight="bold", color=color, zorder=5)


def mlp(ax, x0, y0, x1, y1, layers=(3, 4, 2), node=20):
    xs = np.linspace(x0, x1, len(layers))
    pts = []
    for x, k in zip(xs, layers):
        ys = np.linspace(y0, y1, k) if k > 1 else \
            np.array([(y0 + y1) / 2])
        pts.append([(x, y) for y in ys])
    for a, b in zip(pts[:-1], pts[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#9A9A9A",
                        lw=0.3, zorder=2)
    for layer in pts:
        for x, y in layer:
            ax.scatter([x], [y], s=node, facecolors="white",
                       edgecolors="#333333", lw=0.65, zorder=3)
    return pts


def compact_readouts(ax, y0=12.5, x=8, dy=8.5):
    rows = [
        ("denoised", r"$\mu = r\,b$", "bars", "#1f4e79"),
        ("velocity",
         r"$v=(u_s-n_e)/\sqrt{\mathrm{Var}(\mathrm{new})+1}$", "arrow",
         "#238B8B"),
        ("transitions", r"$E=M/f$", "graph", "#6A51A3"),
    ]
    for i, (name, formula, icon, col) in enumerate(rows):
        y = y0 + (2 - i) * dy
        ix = x + 2.7
        if icon == "bars":
            for j, h in enumerate((2.4, 4.2, 3.2, 5.0)):
                ax.add_patch(Rectangle((ix - 1.7 + j * 1.05, y - 2.5),
                                       0.65, h, fc="#9ECAE1", ec="none",
                                       zorder=3))
        elif icon == "arrow":
            ax.add_patch(FancyArrowPatch(
                (ix - 1.8, y - 1.6), (ix + 1.8, y + 1.8),
                arrowstyle="-|>", mutation_scale=8, lw=1.2, color=col,
                zorder=3))
        else:
            ax.scatter([ix - 1.6, ix, ix + 1.6],
                       [y - 1.3, y + 1.5, y - 1.3],
                       s=9, c=col, edgecolors="none", zorder=3)
            ax.plot([ix - 1.6, ix], [y - 1.3, y + 1.5], color=col,
                    lw=0.7)
            ax.plot([ix, ix + 1.6], [y + 1.5, y - 1.3], color=col,
                    lw=0.7)
        ax.text(x + 7.2, y, name, ha="left", va="center",
                fontsize=6.4, fontweight="bold", color=col)
        ax.text(x + 27.0, y, formula, ha="left", va="center",
                fontsize=5.8, color="#333333")


def panel_a(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 140)
    ax.axis("off")

    # --- block 1: local kNN neighbourhood --------------------------------
    box(ax, 4, 96, 92, 39, BOX_BLUE)
    badge(ax, 10, 129, 1)
    ax.text(15, 129, "Neighbourhood", fontsize=7.4, fontweight="bold",
            va="center", color="#1f4e79")
    rng = np.random.default_rng(7)
    ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    rad = 10 * (0.72 + 0.28 * rng.random(8))
    ax.scatter(30 + rad * np.cos(ang), 111 + rad * np.sin(ang),
               s=18, c="#9ecae1", edgecolors="none", zorder=3)
    ax.scatter([30], [111], s=42, c="#d62728", edgecolors="none",
               zorder=4)
    ax.add_patch(Circle((30, 111), 11.5, fill=False, ls=(0, (2, 2)),
                        lw=0.7, ec="#777777", zorder=1))
    ax.text(51, 113, r"cell $i$ + kNN", fontsize=6.2, va="center")
    ax.text(51, 106, "local counts", fontsize=5.8, va="center",
            style="italic", color="#555555")

    down_arrow(ax, 95, 90)

    # --- block 2: shared amortised network + NB2D fit --------------------
    box(ax, 4, 52, 92, 37, BOX_GREEN)
    badge(ax, 10, 83, 2)
    ax.text(15, 83, "Shared network", fontsize=7.4, fontweight="bold",
            va="center", color="#1f4e79")
    pts = mlp(ax, 18, 58, 47, 74, layers=(3, 4, 2), node=20)
    for (x, y), label in zip(pts[-1][::-1], (r"$r$", r"$b$")):
        ax.text(x + 1.6, y, label, ha="left", va="center",
                fontsize=6.2, fontweight="bold")
    ax.text(57, 70, "NB2D", fontsize=7.0, fontweight="bold",
            color="#1f4e79")
    ax.text(57, 63, r"$\mu=r\,b$", fontsize=7.0, va="center")

    down_arrow(ax, 51, 46)

    # --- block 3: compact deterministic readouts -------------------------
    box(ax, 4, 4, 92, 41, BOX_GREY)
    badge(ax, 10, 39, 3)
    ax.text(15, 39, "Readouts", fontsize=7.4, fontweight="bold",
            va="center", color="#1f4e79")
    compact_readouts(ax, y0=12.5, x=8, dy=8.5)


# ---------------------------------------------------------------------------
# b: three independent UMAPs
# ---------------------------------------------------------------------------
def panel_umap(ax, percell, xcol, ycol, title, sizes, first=False):
    for cl in CLUSTERS:
        d = percell[percell["cluster8"] == cl]
        ax.scatter(d[xcol], d[ycol], s=1.15, c=CLUSTER_COLORS[cl],
                   linewidths=0, alpha=0.78, rasterized=True)
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=3)
    ax.set_xlabel("UMAP_1", fontsize=7.0, labelpad=1)
    ax.set_ylabel("UMAP_2", fontsize=7.0, labelpad=1)
    # Fewer ticks: the three UMAPs are narrower than in the 16-in version
    # and the default locator makes the x tick labels touch.
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(labelsize=5.4, length=2, pad=1)
    style_axes(ax, grid=True)
    ax.set_box_aspect(1.0)

    if first:
        n = dict(zip(sizes["cluster8"], sizes["n"]))
        handles = [
            Line2D([0], [0], marker="o", linestyle="", markersize=4.2,
                   markerfacecolor=CLUSTER_COLORS[cl],
                   markeredgecolor="none", label=f"{cl} (n={int(n[cl])})")
            for cl in CLUSTERS
        ]
        leg = ax.legend(handles=handles, loc="upper right", fontsize=5.0,
                        frameon=True, framealpha=0.82, borderpad=0.25,
                        handletextpad=0.2, labelspacing=0.18,
                        borderaxespad=0.25)
        leg.get_frame().set_linewidth(0.35)
        leg.get_frame().set_edgecolor("#bbbbbb")


# ---------------------------------------------------------------------------
# c: kNN retention
# ---------------------------------------------------------------------------
def panel_knn(ax, knn):
    base = knn[knn["feature"] == "baseline"].sort_values("shuffle_frac")
    ax.plot(base["shuffle_frac"], base["retention_mean"], color="#555555",
            lw=1.15, marker="o", ms=3.4, zorder=3,
            label="gene-scrambling baseline")

    real = knn[knn["kind"] == "real"].copy()
    real = real.sort_values("effective_f").reset_index(drop=True)
    # The three effective f values are nearly identical; separate the drawn
    # stems slightly while keeping the true f in the label.
    drawn = []
    xd_prev = -1.0
    for _, row in real.iterrows():
        name = row["feature"]
        col = QCOL[name]
        f_true = float(row["effective_f"])
        xd = max(f_true, xd_prev + 0.018)
        xd_prev = xd
        y = float(row["retention_mean"])
        ax.vlines(xd, 0.0, y, color=col, lw=1.35, zorder=4)
        ax.plot([xd], [y], marker="o", ms=4.6, color=col, zorder=5)
        drawn.append((name, col, f_true, y, xd))

    x_label = max(d[4] for d in drawn) + 0.025
    for rank, idx in enumerate(sorted(range(len(drawn)),
                                      key=lambda j: drawn[j][3])):
        name, col, f_true, y, xd = drawn[idx]
        label = f"{name} {y:.2f} (f={f_true:.2f})"
        ax.annotate(
            label, xy=(xd, y), xytext=(x_label, 0.34 + 0.115 * rank),
            color=col, fontsize=7.0, ha="left", va="bottom",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.45,
                            shrinkA=0, shrinkB=2))

    ax.set_xlim(0.6, 1.05)
    ax.set_ylim(0.0, 0.75)
    ax.set_xticks(np.arange(0.6, 1.01, 0.1))
    ax.set_yticks(np.arange(0.0, 0.76, 0.25))
    ax.set_xlabel("fraction of genes with permuted cell labels (f)",
                  fontsize=8.0)
    # Two short lines keep the rotated label inside the two-column gutter
    # between a and c; a single line would reach into panel a.
    ax.set_ylabel("kNN@30\nretention", fontsize=7.4, labelpad=2.0,
                  linespacing=0.95)
    ax.set_title("Network structure vs gene-scrambling baseline",
                 fontsize=9.5, fontweight="bold", pad=4)
    ax.tick_params(labelsize=6.8, length=2.5)
    style_axes(ax, grid=True)


# ---------------------------------------------------------------------------
# d / e: mean and variance consistency
# ---------------------------------------------------------------------------
def panel_scatter(ax, x, y, xlabel, ylabel, title, log_axes=False,
                  through_origin=False, min_value=0.01):
    d = pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, float)})
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    d = d[(d["x"] > min_value) & (d["y"] > min_value)]
    if log_axes:
        xv = np.log10(d["x"].values)
        yv = np.log10(d["y"].values)
    else:
        xv = d["x"].values
        yv = d["y"].values

    if through_origin:
        slope = float(np.sum(xv * yv) / np.sum(xv ** 2))
        intercept = 0.0
    else:
        slope, intercept = np.polyfit(xv, yv, 1)
    r = float(stats.pearsonr(xv, yv)[0])

    ax.scatter(xv, yv, s=1.2, c="#666666", alpha=0.22, linewidths=0,
               rasterized=True)
    lo = float(np.percentile(np.r_[xv, yv], 0.1))
    hi = float(np.percentile(np.r_[xv, yv], 99.9))
    xx = np.array([lo, hi])
    ax.plot(xx, xx, color="#d62728", lw=0.8, ls="--", zorder=3)
    ax.plot(xx, intercept + slope * xx, color="#4c78a8", lw=0.9, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    if log_axes:
        # Fewer, shorter tick labels: the narrow panels cannot fit the
        # default log locator without the labels touching.
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.set_xlabel(xlabel, fontsize=7.2, labelpad=1)
    ax.set_ylabel(ylabel, fontsize=7.2, labelpad=1)
    ax.set_title(title, fontsize=9.0, fontweight="bold", pad=3)
    ax.tick_params(labelsize=5.7 if log_axes else 6.2, length=2, pad=1)
    # The lowest x tick and lowest y tick sit in the same corner; left-align
    # the x label so the two numbers do not collide.
    xt = ax.get_xticks()
    yt = ax.get_yticks()
    if log_axes and len(xt) and len(yt) and abs(xt[0] - yt[0]) < 0.6:
        ax.get_xticklabels()[0].set_horizontalalignment("left")
    ax.text(0.04, 0.96, f"slope={slope:.3f}\nR={r:.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.4,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none",
                      alpha=0.88))
    ax.set_box_aspect(1.0)
    style_axes(ax)


# ---------------------------------------------------------------------------
# f: real vs strict-null background |r|
# ---------------------------------------------------------------------------
def panel_null(ax, d, ds, limit, first=False):
    ax.plot([0, limit], [0, limit], ls=(0, (2, 2)), color="#888888",
            lw=0.8)
    ax.fill_between([0, limit], [0, limit], [limit, limit],
                    color="#d62728", alpha=0.035, lw=0)
    sub = d[d.dataset == ds]
    for _, r in sub.iterrows():
        m = r.method
        ax.scatter(r["null"], r["real"],
                   s=78 if m == "BurstKin" else 38,
                   color=METHOD_COLORS[m],
                   edgecolor="black" if m == "BurstKin" else "white",
                   linewidth=0.9 if m == "BurstKin" else 0.4,
                   zorder=4 if m == "BurstKin" else 3)
    if first:
        rb = sub[sub.method == "BurstKin"].iloc[0]
        ax.plot([rb["null"], rb["null"]], [rb["null"], rb["real"]],
                color=METHOD_COLORS["BurstKin"], lw=1.0, ls=":", zorder=2)
        ax.text(rb["null"] + 0.012, (rb["null"] + rb["real"]) / 2, "Δ",
                color=METHOD_COLORS["BurstKin"], fontsize=8.2, ha="left",
                va="center")
    for m in (["BurstKin", "MAGIC", "DCA", "SAVER"] if first
              else ["BurstKin"]):
        r = sub[sub.method == m].iloc[0]
        dx, dy = 0.014, 0.016
        if m == "SAVER":
            dx, dy = 0.012, -0.030
        if m == "DCA":
            dx, dy = 0.022, -0.050
        if m == "MAGIC":
            dx, dy = 0.014, 0.020
        ax.text(r["null"] + dx, r["real"] + dy,
                "BurstKin" if m == "BurstKin" else m,
                fontsize=7.4 if m == "BurstKin" else 6.8,
                color=METHOD_COLORS[m] if m == "BurstKin" else "#333333",
                fontweight="bold" if m == "BurstKin" else "normal",
                zorder=5)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0, 0.2, 0.4])
    ax.set_yticks([0, 0.2, 0.4])
    ax.tick_params(labelsize=7.4, length=2.5, pad=2)
    ax.set_title(DSLAB[ds], fontsize=9.6, pad=5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
        ax.spines[s].set_linewidth(0.6)
    if first:
        ax.text(0.385, 0.405, "real = null", rotation=45, fontsize=6.4,
                color="#777777", ha="center", va="center")
        # Two short lines: in the narrower panel a single-line label reaches
        # into the rotated "real = null" annotation.
        ax.text(0.035, 0.430, "recovery >\nartifact", fontsize=6.3,
                color="#b2182b", ha="left", va="center",
                linespacing=0.95)
        ax.set_ylabel("real background |r|\n(recovery)", fontsize=9.0)
    else:
        ax.set_yticklabels([])


# ---------------------------------------------------------------------------
# g: net recovery
# ---------------------------------------------------------------------------
def panel_recovery(ax, d, wins, xlim):
    means = d.groupby("method")["gap"].mean().reindex(ORDER_B)
    y = np.arange(len(ORDER_B))
    colors = [METHOD_COLORS["BurstKin"] if m == "BurstKin" else "#d9d9d9"
              for m in ORDER_B]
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
    ax.set_yticklabels([METHOD_DISPLAY[m] for m in ORDER_B])
    for tick, m in zip(ax.get_yticklabels(), ORDER_B):
        if m == "BurstKin":
            tick.set_color(METHOD_COLORS["BurstKin"])
            tick.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.set_xlabel("net recovery (real − strict null |r|)", fontsize=9.0)
    ax.tick_params(axis="x", labelsize=7.6, length=2.5)
    ax.tick_params(axis="y", labelsize=8.2, length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.set_title(f"BurstKin highest in {wins}/{d.dataset.nunique()}",
                 fontsize=9.8, pad=7, loc="left")


# ---------------------------------------------------------------------------
# h: representative gene pairs
# ---------------------------------------------------------------------------
ROW_TITLES = ["real pair · Cisd2–Gsr", "null pair · Rer1–Trappc4"]


def panel_pairs(fig, gs, gp):
    axes = []
    for i, pair in enumerate(GENE_PAIRS):
        g1, g2 = pair["gene1"], pair["gene2"]
        for j, m in enumerate(GP_METHODS):
            ax = fig.add_subplot(gs[i, j])
            axes.append(ax)
            sub = gp[(gp.gene1 == g1) & (gp.gene2 == g2) &
                     (gp.method == m)]
            r = np.corrcoef(sub.x, sub.y)[0, 1]
            ax.scatter(sub.x, sub.y, s=1.2, color="#777777", alpha=0.25,
                       linewidth=0, rasterized=True)
            b, a = np.polyfit(sub.x, sub.y, 1)
            xpad = 0.06 * (sub.x.max() - sub.x.min() + 1e-9)
            ypad = 0.06 * (sub.y.max() - sub.y.min() + 1e-9)
            xlim = (sub.x.min() - xpad, sub.x.max() + xpad)
            ylim = (sub.y.min() - ypad, sub.y.max() + ypad)
            xx = np.linspace(xlim[0], xlim[1], 50)
            ax.plot(xx, a + b * xx, color=METHOD_COLORS[m], lw=1.0)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(METHOD_DISPLAY[m], fontsize=8.6,
                             color=METHOD_COLORS[m],
                             fontweight="bold" if m == "BurstKin" else "normal",
                             pad=3)
            ax.text(0.05, 0.94, f"r = {r:+.2f}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=7.6,
                    color=METHOD_COLORS[m] if m == "BurstKin" else "#333333",
                    fontweight="bold" if m == "BurstKin" else "normal")
            if m == "BurstKin":
                ax.set_facecolor("#fff4f4")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color("#bbbbbb")
                ax.spines[s].set_linewidth(0.5)
            if j == 0:
                # Short row title above the row instead of a long ylabel:
                # the label lives entirely inside the h block and cannot
                # reach into panel g.
                art = ax.annotate(
                    ROW_TITLES[i], xy=(0.0, 1.0), xycoords="axes fraction",
                    xytext=(0.0, 17.0), textcoords="offset points",
                    fontsize=8.0, ha="left", va="bottom",
                    annotation_clip=False,
                )
                art._burstkin_margin_text = True
    return axes


# ---------------------------------------------------------------------------
# h: held-out variance-calibration error across model families
# ---------------------------------------------------------------------------
VCAL_DATASETS = [("nasc", "NASC-seq2"), ("e14", "E14")]
VCAL_MODELS = ["nb2d", "bp3r", "poisson", "gaussian"]
VCAL_LABEL = {"nb2d": "NB2D", "bp3r": "BP3R",
              "poisson": "Poisson", "gaussian": "Gaussian"}
VCAL_COLOR = {"nb2d": "#d62728", "bp3r": "#7f0000",
              "poisson": "#2ca02c", "gaussian": "#7f7f7f"}


def _parse_pm(text):
    mean, sd = [float(x) for x in str(text).split("+/-")]
    return mean, sd


def panel_model_variance(ax, d):
    # Source table column: variance_calibration_error.
    m = d[d["metric"] == "variance_calibration_error"].set_index("dataset")
    x = np.arange(len(VCAL_DATASETS))
    width = 0.18
    for k, model in enumerate(VCAL_MODELS):
        means, errs = [], []
        for ds, _ in VCAL_DATASETS:
            mean, sd = _parse_pm(m.loc[ds, model])
            means.append(mean)
            errs.append(sd)
        ax.bar(x + (k - (len(VCAL_MODELS) - 1) / 2) * width,
               means, width, yerr=errs, color=VCAL_COLOR[model],
               edgecolor="none", zorder=2,
               error_kw=dict(elinewidth=0.7, capsize=1.8,
                             capthick=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in VCAL_DATASETS], fontsize=8.2)
    ax.set_ylabel("Variance-calibration error (lower is better)", fontsize=8.2)
    ax.set_ylim(0, 0.86)
    ax.tick_params(axis="y", labelsize=7.4, length=2.5)
    ax.tick_params(axis="x", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=VCAL_COLOR[m])
               for m in VCAL_MODELS]
    ax.legend(handles, [VCAL_LABEL[m] for m in VCAL_MODELS],
              loc="upper left", ncol=2, fontsize=7.2, frameon=False,
              handlelength=1.0, columnspacing=1.0, borderaxespad=0.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")


# ---------------------------------------------------------------------------
def main():
    percell, knn, moments, sizes, purity, summary, pairs = load()
    model_variance = pd.read_csv(MODEL_TABLE)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.linewidth": 0.55,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    # ---- derived numbers (no analysis, only aggregation of tables) ------
    wins = 0
    for ds in DATASETS:
        sub = summary[summary.dataset == ds]
        if sub.sort_values("gap", ascending=False).iloc[0]["method"] == \
                "BurstKin":
            wins += 1
    gmin, gmax = float(summary["gap"].min()), float(summary["gap"].max())
    xlim = (-0.23, 0.33)
    nl = min(xlim[0], np.floor(gmin * 50) / 50)
    nr = max(xlim[1], np.ceil(gmax * 50) / 50)
    xlim = (nl, nr)
    maxv = float(max(summary["real"].max(), summary["null"].max()))
    limit = A_LIMIT
    if maxv > A_LIMIT - 0.005:
        limit = float(np.ceil(maxv * 20) / 20)

    # Cross-check the recomputed ranges against the Fig3 metadata when the
    # metadata file is available.
    meta_path = T3 / "figure_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        assert abs(meta["panel_a_limit"] - limit) < 1e-9, meta
        assert tuple(meta["panel_b_xlim"]) == xlim, meta
        assert meta["burstkin_wins"] == wins, meta

    fig = plt.figure(figsize=(13.6, 14.2))
    gs = fig.add_gridspec(
        5, 24,
        height_ratios=[1.20, 0.95, 1.18, 0.95, 1.55],
        hspace=0.58, wspace=0.35,
        left=0.045, right=0.985, top=0.968, bottom=0.050,
    )

    # a -------------------------------------------------------------------
    # Seven columns only; columns 7-8 stay empty as a fixed gutter so that
    # c's y label and tick labels have room to the left of b/c.
    ax_a = fig.add_subplot(gs[0:2, 0:7])
    panel_a(ax_a)
    fig_panel_letter(ax_a, "a", 0.015,
                     ax_a.get_position().y1 - 0.006)

    # b -------------------------------------------------------------------
    sub_b = gs[0, 9:24].subgridspec(1, 3, wspace=0.35)
    ax_br = fig.add_subplot(sub_b[0, 0])
    ax_bb = fig.add_subplot(sub_b[0, 1])
    ax_bs = fig.add_subplot(sub_b[0, 2])
    panel_umap(ax_br, percell, "umap_r_1", "umap_r_2", "r", sizes,
               first=True)
    panel_umap(ax_bb, percell, "umap_b_1", "umap_b_2", "b", sizes)
    panel_umap(ax_bs, percell, "umap_res_1", "umap_res_2", "Resampled",
               sizes)
    for ax, name in ((ax_br, "r"), (ax_bb, "b"), (ax_bs, "resampled")):
        q = purity[purity["feature"] == name]
        val = float(q["mean_knn_purity"].iloc[0])
        ax.text(0.97, 0.03, f"purity {val:.2f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=5.2, color="#555555")
    fig_panel_letter(ax_br, "b", ax_br.get_position().x0 - 0.045,
                     ax_br.get_position().y1 - 0.006)

    # c -------------------------------------------------------------------
    # The two-column gutter (7:9) leaves room for c's y label and ticks;
    # the default letter offset therefore no longer reaches into a.
    ax_c = fig.add_subplot(gs[1, 9:24])
    panel_knn(ax_c, knn)
    fig_panel_letter(ax_c, "c", ax_c.get_position().x0 - 0.045,
                     ax_c.get_position().y1 + 0.006)

    # d / e ---------------------------------------------------------------
    # One uniform four-panel row: fitted mean, fitted variance, resampled
    # mean, resampled variance.  All four share the same width and wspace.
    sub_de = gs[2, 0:24].subgridspec(1, 4, wspace=0.35)
    ax_d1 = fig.add_subplot(sub_de[0, 0])
    ax_d2 = fig.add_subplot(sub_de[0, 1])
    ax_e1 = fig.add_subplot(sub_de[0, 2])
    ax_e2 = fig.add_subplot(sub_de[0, 3])
    panel_scatter(ax_d1, moments["fit_mean"], moments["obs_mean"],
                  "Fitted mean", "Observed mean", "Mean",
                  through_origin=True)
    panel_scatter(ax_d2, moments["fit_var"], moments["obs_var"],
                  "Fitted variance (log10)", "Observed variance (log10)",
                  "Variance", log_axes=True)
    panel_scatter(ax_e1, moments["res_mean"], moments["obs_mean"],
                  "Resampled mean", "Observed mean", "Mean",
                  through_origin=True)
    panel_scatter(ax_e2, moments["res_var"], moments["obs_var"],
                  "Resampled variance (log10)",
                  "Observed variance (log10)", "Variance", log_axes=True)
    fig_panel_letter(ax_d1, "d", 0.015,
                     ax_d1.get_position().y1 + 0.006)
    fig_panel_letter(ax_e1, "e", ax_e1.get_position().x0 - 0.045,
                     ax_e1.get_position().y1 + 0.006)

    # f -------------------------------------------------------------------
    sub_f = gs[3, 0:24].subgridspec(1, len(DATASETS), wspace=0.35)
    axes_f = []
    for j, ds in enumerate(DATASETS):
        ax = fig.add_subplot(sub_f[0, j])
        axes_f.append(ax)
        panel_null(ax, summary, ds, limit, first=(j == 0))
        if j == 2:
            ax.set_xlabel("strict-null background |r| (manufactured)",
                          fontsize=7.6, labelpad=3)
    fig_panel_letter(axes_f[0], "f", 0.015,
                     axes_f[0].get_position().y1 + 0.006)

    # g -------------------------------------------------------------------
    # Columns 9-10 (9:11) stay empty as a fixed gutter between g and h.
    ax_g = fig.add_subplot(gs[4, 0:9])
    panel_recovery(ax_g, summary, wins, xlim)
    fig_panel_letter(ax_g, "g", 0.015,
                     ax_g.get_position().y1 + 0.006)

    # h -------------------------------------------------------------------
    # Held-out variance calibration across model families.  The
    # representative-pair plot is retained in panel_pairs() for the SI.
    ax_h = fig.add_subplot(gs[4, 11:24])
    panel_model_variance(ax_h, model_variance)
    fig_panel_letter(ax_h, "h", ax_h.get_position().x0 - 0.045,
                     ax_h.get_position().y1 + 0.006)

    # ---- save -----------------------------------------------------------
    png = FIGDIR / "Fig2_merged.png"
    pdf = FIGDIR / "Fig2_merged.pdf"
    tmp_png = Path("/tmp") / "Fig2_merged_render.png"
    fig.savefig(tmp_png, dpi=300, facecolor="white", edgecolor="white",
                transparent=False, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(pdf, facecolor="white", edgecolor="white", transparent=False,
                bbox_inches="tight", pad_inches=0.05)
    size = export_rgb(tmp_png, png, dpi=300)

    # ---- programmatic layout QA -----------------------------------------
    qa_summary, problems = layout_qa(fig, ax_c=ax_c, ax_a=ax_a)
    qa_path = None
    if (OUT / "QA.md").exists():
        qa_path = write_qa_md(qa_summary, problems, size,
                              fig.get_size_inches())
    print("layout QA:", qa_summary)
    if problems:
        where = qa_path if qa_path is not None else "the console"
        print(f"layout QA: {len(problems)} problem(s) – see {where}")
        for p in problems:
            print("  -", p)
    else:
        print("layout QA: no overflow / overlap detected")
    plt.close(fig)
    print(f"saved {png} ({size[0]}x{size[1]} px, 300 dpi RGB)")
    print(f"saved {pdf}")
    print(f"panel f axis limit = {limit:.2f}; panel g xlim = {xlim}")


if __name__ == "__main__":
    main()
